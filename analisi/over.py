"""Over 1,5 / 2,5: Dixon-Coles semplificato, penalita' e calibrazione sullo storico.

Uso:  python -I analisi/over.py        (dati in dati_fd/, fonte football-data.co.uk)
"""
import json
import sys
import urllib.request
from pathlib import Path
from datetime import timedelta
from math import exp, factorial
import numpy as np
import pandas as pd

# ---------------- PARAMETRI ----------------
SOGLIA_O15 = 0.81
SOGLIA_O25 = 0.56
SOGLIA_XG = 2.7
FINESTRA_RECENTE = 10
PESO_XG = 0.5  # quota xG nel mix gol/xG, dove gli xG esistono

DATI = Path(__file__).resolve().parent.parent / "dati_fd"
LEGHE = {"I1": "Serie A", "E0": "Premier League", "SP1": "Liga",
         "D1": "Bundesliga", "F1": "Ligue 1", "N1": "Eredivisie"}
STAGIONI = ["2324", "2425", "2526", "2627"]


def scarica():
    """Stagione in corso e calendario sempre; le stagioni chiuse solo se mancano."""
    DATI.mkdir(exist_ok=True)
    base = "https://www.football-data.co.uk"
    voci = [(f"{base}/mmz4281/{s}/{l}.csv", f"{l}_{s}.csv", s == STAGIONI[-1])
            for s in STAGIONI for l in LEGHE]
    voci.append((f"{base}/fixtures.csv", "fixtures.csv", True))
    for url, nome, sempre in voci:
        file = DATI / nome
        if file.exists() and not sempre:
            continue
        with urllib.request.urlopen(url, timeout=60) as risposta:
            corpo = risposta.read()
        # se la risposta non e' un CSV ci si ferma: resta online la pagina precedente
        if not corpo.removeprefix(b"\xef\xbb\xbf").startswith(b"Div,"):
            raise SystemExit(f"{url}: la risposta non e' un CSV")
        file.write_bytes(corpo)


def carica(lega):
    parti = []
    for s in STAGIONI:
        f = pd.read_csv(DATI / f"{lega}_{s}.csv", encoding="utf-8-sig")
        f = f.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        g = pd.DataFrame({
            "data": pd.to_datetime(f.Date, dayfirst=True, format="mixed"),
            "h": f.HomeTeam, "a": f.AwayTeam,
            "hg": f.FTHG.astype(int), "ag": f.FTAG.astype(int), "stag": s})
        for col, gol, nome in (("HxG", "hg", "yh"), ("AxG", "ag", "ya")):
            xg = pd.to_numeric(f[col], errors="coerce") if col in f else pd.Series(np.nan, index=f.index)
            g[nome] = np.where(xg.notna(), (1 - PESO_XG) * g[gol] + PESO_XG * xg, g[gol])
        parti.append(g)
    return pd.concat(parti).sort_values("data", kind="stable").reset_index(drop=True)


def stima(storia, squadre_stagione, precedenti, quando, emivita, k):
    """Forze di attacco/difesa con decadimento temporale, corrette per l'avversario."""
    nomi = sorted(set(storia.h) | set(storia.a) | set(squadre_stagione))
    idx = {n: i for i, n in enumerate(nomi)}
    n = len(nomi)
    hi = storia.h.map(idx).to_numpy()
    ai = storia.a.map(idx).to_numpy()
    w = 0.5 ** ((quando - storia.data).dt.days.to_numpy() / emivita)
    yh, ya = storia.yh.to_numpy(), storia.ya.to_numpy()
    # le neopromosse partono sotto la media
    nuova = np.array([x in squadre_stagione and x not in precedenti for x in nomi])
    pa = np.where(nuova, 0.85, 1.0)
    pd_ = np.where(nuova, 1.15, 1.0)
    att, dif = pa.copy(), pd_.copy()
    attive = np.array([idx[x] for x in squadre_stagione])
    mu_c = (w @ yh) / w.sum()
    mu_t = (w @ ya) / w.sum()
    fatti = np.bincount(hi, w * yh, n) + np.bincount(ai, w * ya, n)
    subiti = np.bincount(hi, w * ya, n) + np.bincount(ai, w * yh, n)
    m = (mu_c + mu_t) / 2
    for _ in range(25):
        e_att = np.bincount(hi, w * mu_c * dif[ai], n) + np.bincount(ai, w * mu_t * dif[hi], n)
        att = (fatti + k * m * pa) / (e_att + k * m)
        e_dif = np.bincount(hi, w * mu_t * att[ai], n) + np.bincount(ai, w * mu_c * att[hi], n)
        dif = (subiti + k * m * pd_) / (e_dif + k * m)
        att /= att[attive].mean()
        dif /= dif[attive].mean()
        mu_c = (w @ yh) / (w @ (att[hi] * dif[ai]))
        mu_t = (w @ ya) / (w @ (att[ai] * dif[hi]))
    return idx, att, dif, mu_c, mu_t


def quota_01(storia, squadra):
    u = storia[(storia.h == squadra) | (storia.a == squadra)].tail(FINESTRA_RECENTE)
    if len(u) < FINESTRA_RECENTE:
        return None
    return float(((u.hg + u.ag) <= 1).mean())


def prevedi(df, partite, quando, stagione, emivita, k):
    storia = df[(df.data < quando) & (df.data >= quando - timedelta(days=900))]
    squadre = set(df[df.stag == stagione].h) | set(df[df.stag == stagione].a)
    prima = df[df.stag == STAGIONI[STAGIONI.index(stagione) - 1]]
    idx, att, dif, mu_c, mu_t = stima(storia, squadre, set(prima.h), quando, emivita, k)
    anno = storia[storia.data >= quando - timedelta(days=365)]
    lega_01 = float(((anno.hg + anno.ag) <= 1).mean())
    lega_pari = float(((anno.hg == anno.ag) & (anno.hg <= 1)).mean())
    out = []
    for p in partite:
        h, a = idx[p["h"]], idx[p["a"]]
        qh, qa = quota_01(storia, p["h"]), quota_01(storia, p["a"])
        out.append(dict(
            p, lh=mu_c * att[h] * dif[a], la=mu_t * att[a] * dif[h],
            qh=qh, qa=qa,
            f_recente=None if qh is None or qa is None else max(0.0, (qh + qa) / 2 - lega_01),
            f_attacco=max(0.0, 1 - min(att[h], att[a])),
            f_pari=lega_pari))
    return out


def matrice(lh, la, rho):
    ph = np.array([exp(-lh) * lh ** i / factorial(i) for i in range(7)])
    pa = np.array([exp(-la) * la ** i / factorial(i) for i in range(7)])
    m = np.outer(ph, pa)
    m[0, 0] *= 1 - lh * la * rho
    m[0, 1] *= 1 + lh * rho
    m[1, 0] *= 1 + la * rho
    m[1, 1] *= 1 - rho
    return m


def p_over(lh, la, rho):
    m = matrice(lh, la, rho)
    u15 = m[0, 0] + m[1, 0] + m[0, 1]
    u25 = u15 + m[1, 1] + m[2, 0] + m[0, 2]
    return 1 - u15, 1 - u25


def cammina(dati, stagioni, emivita, k):
    """Previsioni walk-forward: ogni settimana si usa solo il passato."""
    righe = []
    for lega, df in dati.items():
        for s in stagioni:
            d = df[df.stag == s]
            settimana = d.data.dt.to_period("W-MON")
            for per, blocco in d.groupby(settimana):
                partite = blocco[["h", "a", "hg", "ag", "stag"]].to_dict("records")
                for r in prevedi(df, partite, per.start_time, s, emivita, k):
                    r["lega"] = lega
                    righe.append(r)
    return pd.DataFrame(righe)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(x):
    return 1 / (1 + np.exp(-x))


def logistica(X, y):
    b = np.zeros(X.shape[1])
    for _ in range(60):
        p = sig(X @ b)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-8 * np.eye(len(b))
        b += np.linalg.solve(H, X.T @ (y - p))
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def logloss(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main():
    if "--scarica" in sys.argv:
        scarica()
    dati ={l: carica(l) for l in LEGHE}
    training = ["2425", "2526"]

    # 1) emivita e restringimento: verosimiglianza di Poisson sui gol veri
    prove = []
    for emivita in (180, 365, 540):
        for k in (3, 6, 10):
            r = cammina(dati, training, emivita, k)
            ll = float((r.hg * np.log(r.lh) - r.lh + r.ag * np.log(r.la) - r.la).mean())
            prove.append((ll, emivita, k, r))
            print(f"emivita={emivita} k={k} loglik={ll:.5f}")
    _, emivita, k, tr = max(prove, key=lambda t: t[0])
    print(f"SCELTA emivita={emivita} k={k}  partite training={len(tr)}")
    test = cammina(dati, ["2627"], emivita, k)

    # 2) rho di Dixon-Coles
    def ll_rho(rho):
        tot = 0.0
        for r in tr.itertuples():
            if r.hg <= 1 and r.ag <= 1:
                t = {(0, 0): 1 - r.lh * r.la * rho, (0, 1): 1 + r.lh * rho,
                     (1, 0): 1 + r.la * rho, (1, 1): 1 - rho}[(r.hg, r.ag)]
                tot += np.log(max(t, 1e-9))
        return tot
    rho = max(np.linspace(-0.2, 0.1, 61), key=ll_rho)
    print(f"rho={rho:.3f}")

    for d in (tr, test):
        pr = [p_over(a, b, rho) for a, b in zip(d.lh, d.la)]
        d["p15"] = [x[0] for x in pr]
        d["p25"] = [x[1] for x in pr]
        d["y15"] = ((d.hg + d.ag) >= 2).astype(float)
        d["y25"] = ((d.hg + d.ag) >= 3).astype(float)

    tr_ok = tr.dropna(subset=["f_recente"])
    te_ok = test.dropna(subset=["f_recente"])

    # 3) penalita' Over 1,5: si tiene solo se abbassa davvero e migliora fuori campione
    base = lambda d: np.column_stack([np.ones(len(d)), logit(d.p15)])
    b0, _ = logistica(base(tr_ok), tr_ok.y15.to_numpy())
    print("calibrazione base O1.5", b0.round(3),
          "logloss test", round(logloss(sig(base(te_ok) @ b0), te_ok.y15), 5))
    attive = []
    for nome in ("f_recente", "f_attacco", "f_pari"):
        X = np.column_stack([base(tr_ok), -tr_ok[nome]])
        b, se = logistica(X, tr_ok.y15.to_numpy())
        ll = logloss(sig(np.column_stack([base(te_ok), -te_ok[nome]]) @ b), te_ok.y15)
        print(f"penalita {nome}: coef={b[2]:.3f} errore={se[2]:.3f} logloss test={ll:.5f}")
        if b[2] > 2 * se[2] and ll < logloss(sig(base(te_ok) @ b0), te_ok.y15):
            attive.append(nome)
    print("penalita attive:", attive or "nessuna")

    X15 = lambda d: np.column_stack([base(d)] + [-d[n] for n in attive])
    b15, _ = logistica(X15(tr_ok), tr_ok.y15.to_numpy())
    X25 = lambda d: np.column_stack([np.ones(len(d)), logit(d.p25)])
    b25, _ = logistica(X25(tr_ok), tr_ok.y25.to_numpy())
    print("coef finali O1.5", b15.round(3), "O2.5", b25.round(3))

    # 4) controllo calibrazione per fasce, stagione in corso mai usata per tarare
    for nome, X, b, y in (("O1.5", X15, b15, "y15"), ("O2.5", X25, b25, "y25")):
        for titolo, d in (("training 24-26", tr_ok), ("test 26/27", te_ok)):
            p = sig(X(d) @ b)
            fasce = [0, .5, .6, .7, .75, .8, .85, .9, 1.01]
            print(f"--- fasce {nome} {titolo} (n={len(d)})")
            for lo, hi in zip(fasce, fasce[1:]):
                m = (p >= lo) & (p < hi)
                if m.sum():
                    print(f"  {lo:.2f}-{hi:.2f}: n={int(m.sum())} previsto={p[m].mean():.3f} reale={d[y][m].mean():.3f}")

    # 5) partite in programma non ancora iniziate (orari del file: Regno Unito)
    fx = pd.read_csv(DATI / "fixtures.csv", encoding="utf-8-sig")
    fx = fx[fx.Div.isin(LEGHE)].copy()
    # ora italiana anche quando lo script gira su un server in UTC
    fx["inizio"] = (pd.to_datetime(fx.Date + " " + fx.Time, dayfirst=True)
                    .dt.tz_localize("Europe/London").dt.tz_convert("Europe/Rome"))
    adesso = pd.Timestamp.now(tz="Europe/Rome")
    print(f"gia iniziate/giocate: {(fx.inizio <= adesso).sum()}  da giocare: {(fx.inizio > adesso).sum()}")
    ris = []
    for lega, g in fx[fx.inizio > adesso].groupby("Div"):
        partite = [{"h": r.HomeTeam, "a": r.AwayTeam, "inizio": r.inizio, "lega": lega} for r in g.itertuples()]
        ris += prevedi(dati[lega], partite, pd.Timestamp(adesso.date()), "2627", emivita, k)
    tutte = []
    for r in ris:
        if r["f_recente"] is None:
            print("ESCLUSA", r["h"], r["a"], "mancano le ultime", FINESTRA_RECENTE)
            continue
        d = pd.DataFrame([r])
        d["p15"], d["p25"] = p_over(r["lh"], r["la"], rho)
        tutte.append((float(sig(X15(d) @ b15)[0]), float(sig(X25(d) @ b25)[0]), r))
    print("--- tutte le partite da giocare (O1.5, O2.5, xG)")
    for p15, p25, r in sorted(tutte, key=lambda t: -t[0]):
        xg = r["lh"] + r["la"]
        ok = p15 >= SOGLIA_O15 and p25 >= SOGLIA_O25 and xg >= SOGLIA_XG
        print(f"{'OK ' if ok else '   '}{r['inizio']:%d/%m %H:%M} | {r['h']} - {r['a']} | {LEGHE[r['lega']]} | "
              f"{p25 * 100:.1f} | {p15 * 100:.1f} | {xg:.2f} | 0-1 gol ult.10: {r['qh']:.0%}/{r['qa']:.0%}")

    # 6) pagina web autonoma con gli stessi numeri
    p_test = sig(X15(te_ok) @ b15)
    fasce = []
    for nome, lo, hi in (("sotto 75%", 0, .75), ("75-80%", .75, .8), ("80-85%", .8, .85),
                         ("85-90%", .85, .9), ("oltre 90%", .9, 1.01)):
        m = (p_test >= lo) & (p_test < hi)
        if m.sum():
            fasce.append({"fascia": nome, "n": int(m.sum()), "previsto": float(p_test[m].mean()) * 100,
                          "reale": float(te_ok.y15[m].mean()) * 100})
    pagina = {
        "calcolato": f"{adesso:%d/%m/%Y alle %H:%M}",
        "ultimo_risultato": f"{max(d.data.max() for d in dati.values()):%d/%m/%Y}",
        "soglie": {"o15": round(SOGLIA_O15 * 100, 1), "o25": round(SOGLIA_O25 * 100, 1), "xg": SOGLIA_XG},
        "finestra": FINESTRA_RECENTE,
        "penalita": ("Penalità Over 1,5 attiva: " + ", ".join(attive) + ".") if attive else
                    "Penalità Over 1,5 a zero: sullo storico non ha dato un effetto affidabile.",
        "fasce": fasce,
        "partite": [{
            "casa": r["h"], "ospite": r["a"], "lega": LEGHE[r["lega"]],
            "inizio": r["inizio"].isoformat(), "o15": p15 * 100, "o25": p25 * 100,
            "xg": float(r["lh"] + r["la"]), "qh": round(r["qh"] * 100), "qa": round(r["qa"] * 100),
            "ok": bool(p15 >= SOGLIA_O15 and p25 >= SOGLIA_O25 and r["lh"] + r["la"] >= SOGLIA_XG),
        } for p15, p25, r in tutte],
    }
    qui = Path(__file__).resolve().parent
    modello = (qui / "pagina.html").read_text(encoding="utf-8")
    dati_js = json.dumps(pagina, ensure_ascii=False).replace("<", "\\u003c")
    uscita = qui.parent / "radar_over.html"
    uscita.write_text(modello.replace("/*DATI*/null", dati_js), encoding="utf-8")
    print("pagina scritta:", uscita)


if __name__ == "__main__":
    main()
