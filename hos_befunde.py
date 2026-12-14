"""Befunde aus den eingefrorenen Messreihen (hos_frozen.json): Tabellen und Sätze für App und README, jede Zahl aus den Zeilen gerechnet.

`zusammenfassung(fz)` liefert alles, was die App unter den Experimenten zeigt; `tests/test_claims.py` prüft jede Zahl der README gegen dieselben Funktionen.
Zähleinheit überall: Instanzen (Netze). Texte sagen, was gezählt wurde; die Entscheidungskriterien K1 bis K8 stehen im Kopf von tools/hos_make_tables.py."""

from __future__ import annotations

import numpy as np

import hos_tables as TB
from hos_baum import tree_dp
from hos_evaluation import _tree_dist_from, fmt, pct
from hos_instanzen import apsp, b_dominiert, gen
from hos_tables import KS, aufschlag, ersparnis, exakt_je_n, gleich, pool_je_n, regler_k_mittel


def _pm(m: float, se: float, d: int = 1, prozent: bool = True) -> str:
    """„Mittel ± Standardfehler“ mit Dezimalkomma; Prozent mit einer Stelle."""
    if prozent:
        return f"{fmt(100 * m, d)} % ± {fmt(100 * se, d)}" if se == se else f"{fmt(100 * m, d)} %"
    return f"{fmt(m, d)} ± {fmt(se, d)}" if se == se else fmt(m, d)


# ------------------------------------------------------------------ Mehrweg gegen Baum (K1)
def mehrweg_gegen_baum(rows: list) -> dict:
    """In wie vielen Instanzen kostet der beste Entwurf mit festen Anteilen (Mehrweg) weniger als der Baum? Zähleinheit: Instanzen der Tabelle."""
    n = len(rows)
    billiger = [r for r in rows if r["M"] < r["T"] * (1 - 1e-6)]
    gleich_n = sum(1 for r in rows if gleich(r["M"], r["T"], 1e-6))
    return dict(N=n, billiger=len(billiger), gleich=gleich_n, groesste_ersparnis=max((ersparnis(r["M"], r["T"]) for r in rows), default=0.0))


# ------------------------------------------------------------------ Gegenlage (K3)
def gegenlage(rows: list) -> dict:
    """Für alle Instanzen der b-Familie ein_grosser: Baum = Σ b_i · Abstand(v, i)? Kürzeste-Wege-Baum? Stern? Rechnet die Netze aus dem Zufalls-Seed neu."""
    sub = [r for r in rows if r["bfam"] == "ein_grosser"]
    gl = sp = stern = stern_voll = stern_zufall = n_zufall = n_voll = 0
    for r in sub:
        inst = gen(r["n"], r["graph"], "ein_grosser", r["seed"])
        kosten, kanten, _ = tree_dp(inst)
        v = b_dominiert(inst)
        D = apsp(inst.n, inst.edges, inst.c)
        schranke = float(sum(int(inst.b[i]) * D[v, i] for i in range(inst.n) if i != v))
        gl += bool(abs(kosten - schranke) <= 1e-9 * max(1.0, schranke))
        td = _tree_dist_from(inst, kanten, v)
        sp += bool(np.all(np.abs(td - D[v]) <= 1e-9 * np.maximum(1.0, D[v])))
        ist_stern = all(v in inst.edges[k] for k in kanten)
        stern += ist_stern
        if r["graph"] == "voll":
            n_voll += 1
            stern_voll += ist_stern
        else:
            n_zufall += 1
            stern_zufall += ist_stern
    return dict(n=len(sub), gleich=gl, sp=sp, stern=stern, stern_voll=stern_voll, n_voll=n_voll, stern_zufall=stern_zufall, n_zufall=n_zufall)


# ------------------------------------------------------------------ Schwelle (K4)
def schwelle_je_bv(rows: list) -> list:
    out = []
    for bv in sorted({r["bv"] for r in rows}):
        sub = [r for r in rows if r["bv"] == bv]
        billiger = [r for r in sub if not gleich(r["EX"], r["T"], 1e-9) and r["EX"] < r["T"]]
        auf = [aufschlag(r["T"], r["EX"]) for r in billiger]
        out.append(dict(bv=bv, rest=4, N=len(sub), billiger=len(billiger), auf=float(np.mean(auf)) if auf else 0.0, auf_max=max(auf) if auf else 0.0))
    return out


# ------------------------------------------------------------------ Preis über n (K5)
def preis_zellen(rows: list) -> dict:
    """Zellenmittel (n, Graph, b-Familie) -> (S1, S2)."""
    z = {}
    for r in rows:
        z.setdefault((r["n"], r["graph"], r["bfam"]), []).append((r["P1"], r["P2"]))
    return {k: (float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v])), len(v)) for k, v in z.items()}


def preis_verteilung(rows: list) -> dict:
    """In wie vielen Zellen unterscheiden sich die Zellenmittel von S1 und S2 um mehr als 0,05? Größter Unterschied."""
    z = preis_zellen(rows)
    diffs = [abs(a - b) for a, b, _ in z.values()]
    return dict(zellen=len(z), ueber=sum(1 for d in diffs if d > 0.05), groesst=max(diffs), kleinste_s1=min(a for a, _, _ in z.values()), groesste_s1=max(a for a, _, _ in z.values()))


def preis_waechst(rows: list, n0: int = 5, n1: int = 9, feld: int = 0) -> dict:
    """Steigt der Preis (feld 0 = S1, 1 = S2) von n0 auf n1 in jeder der sechs Zellen (Graph × b-Familie) um mehr als 0,02?"""
    z = preis_zellen(rows)
    steigt, diffs = 0, []
    for g in TB.GFAM:
        for bf in TB.BFAM:
            d = z[(n1, g, bf)][feld] - z[(n0, g, bf)][feld]
            diffs.append(d)
            steigt += d > 0.02
    return dict(steigt=steigt, zellen=len(diffs), kleinste=min(diffs), groesste=max(diffs), positiv=sum(1 for d in diffs if d > 0))


def zickzack(rows: list, feld: int) -> list:
    """Preis über n bei b = 1, vollständiger Graph: Zellenmittel je n (feld 0 = S1, feld 1 = S2)."""
    z = preis_zellen(rows)
    return [(n, z[(n, "voll", "einheit")][feld]) for n in sorted({k[0] for k in z})]


# ------------------------------------------------------------------ Ring (K7)
def ring_beobachtung(rows: list) -> dict:
    gerade = [r["n"] for r in rows if r["n"] % 2 == 0]
    ungerade = [r["n"] for r in rows if r["n"] % 2 == 1]
    gl = {r["n"]: gleich(r["FREI"], r["T"], 1e-9) for r in rows}
    return dict(gerade_gleich=all(gl[n] for n in gerade), ungerade_billiger=all(not gl[n] for n in ungerade), gerade=gerade, ungerade=ungerade)


# ------------------------------------------------------------------ Voreinstellung (K8)
def preset_seed_zaehlung(rows: list) -> dict:
    out = {}
    for bf in ("gemischt", "einheit", "ein_grosser"):
        sub = [r for r in rows if r["bfam"] == bf]
        if sub:
            out[bf] = dict(N=len(sub), billiger=sum(1 for r in sub if not gleich(r["EX"], r["T"], 1e-9) and r["EX"] < r["T"]), gleich=sum(1 for r in sub if gleich(r["EX"], r["T"], 1e-9)))
    return out


# ------------------------------------------------------------------ Zusammenfassung für die App
def zusammenfassung(fz: dict) -> dict:
    Z: dict = {}
    # --- Regler K
    rk = fz["regler_k"]
    zeile = []
    for K in KS:
        zu = []
        for feld in ("deck_ecken", "deck_ziehung", "ratio"):
            teile = []
            for g in TB.GFAM:
                m, _ = regler_k_mittel([r for r in rk if r["szen"] == "S1"], g, "szenarien", K, feld)
                teile.append(pct(m))
            zu.append(" / ".join(teile))
        zeile.append([K, len({r["seed"] for r in rk if r["szen"] == "S1" and r["graph"] == "voll"})] + zu)
    Z["regler_tabelle"] = zeile
    mz = []
    for K in KS:
        teile_r, teile_d = [], []
        for g in TB.GFAM:
            teile_r.append(pct(regler_k_mittel([r for r in rk if r["szen"] == "S1"], g, "mittelmatrix", K, "ratio")[0]))
            teile_d.append(pct(regler_k_mittel([r for r in rk if r["szen"] == "S1"], g, "mittelmatrix", K, "deck_ecken")[0]))
        mz.append([K, " / ".join(teile_r), " / ".join(teile_d)])
    Z["mittel_tabelle"] = mz
    Z["regler_text"] = regler_text(rk)
    # --- Leiter
    ex, le = fz["exakt"], fz["leiter"]
    et = []
    for n in sorted({r["n"] for r in ex}):
        e = exakt_je_n(ex, n)
        et.append([n, e["N"], _pm(e["sav"], e["sav_se"]), _pm(e["auf"], e["auf_se"]), pct(e["sav_max"]), f"{e['billiger']} von {e['N']}"])
    Z["exakt_tabelle"] = et
    Z["exakt_text"] = "Exakt: alle Ecken der Hose-Menge wurden aufgenommen. Zähleinheit: Netze; ± Standardfehler des Mittels über die Netze. Ersparnis = 1 − frei ÷ Baum, Aufschlag = Baum ÷ frei − 1."
    pt = []
    for n in sorted({r["n"] for r in le}):
        a, b = pool_je_n(le, n), pool_je_n(le, n, ohne_gross=True)
        pt.append([n, f"{a['N']} / {b['N']}", f"{pct(a['sav'])} / {pct(b['sav'])}", pct(a["sav_max"])])
    Z["pool_tabelle"] = pt
    mw = mehrweg_gegen_baum(le)
    Z["mehrweg_text"] = (f"**Mehrweg gegen Baum:** In {mw['billiger']} von {mw['N']} gemessenen Netzen (n = 6 bis 8, alle drei b-Familien) kostete der beste Entwurf mit festen Anteilen weniger als der Baum; "
                         f"in {mw['gleich']} von {mw['N']} kostete er gleich. Das ist eine Zählung an diesen Netzen, kein Beweis; ob die Literatur zum Hose-Modell für feste Anteile Gegenbeispiele nennt, ist hier nicht geprüft (am Original zu prüfen).")
    Z["gegenlage"] = gegenlage(le)
    st = schwelle_je_bv(fz["schwelle"])
    Z["schwelle_tabelle"] = [[s["bv"], s["rest"], s["N"], f"{s['billiger']} von {s['N']}", pct(s["auf"]) if s["billiger"] else "–"] for s in st]
    # --- Preis
    pn = fz["preis_n"]
    pv, pw, pw2 = preis_verteilung(pn), preis_waechst(pn), preis_waechst(pn, feld=1)
    zc = preis_zellen(pn)
    sp = {"P1": (min(v[0] for v in zc.values()), max(v[0] for v in zc.values()), len(zc)), "P2": (min(v[1] for v in zc.values()), max(v[1] for v in zc.values()), len(zc))}
    Z["preis_text"] = (f"In {pv['ueber']} von {pv['zellen']} Zellen (n × Graph × b-Familie) unterscheiden sich die Zellenmittel von S1 und S2 um mehr als 0,05 (größter Unterschied {fmt(pv['groesst'])}). "
                       f"Von n = 5 auf n = 9 ändert sich der Preis bei S1 um {fmt(pw['kleinste'], 3)} bis {fmt(pw['groesste'])} (mehr als 0,02 in {pw['steigt']} von {pw['zellen']} Zellen), "
                       f"bei S2 um {fmt(pw2['kleinste'], 3)} bis {fmt(pw2['groesste'])} (mehr als 0,02 in {pw2['steigt']} von {pw2['zellen']}). "
                       f"Bei S2 steigt er in {'allen' if pw2['positiv'] == pw2['zellen'] else str(pw2['positiv']) + ' von'} {pw2['zellen']} Zellen, bei S1 ist der Verlauf nicht einheitlich: "
                       f"in {pw['zellen'] - pw['steigt']} Zellen (b = 1) bleibt er nahezu flach. "
                       "Eine Zahl für den Preis ohne die Verteilung ist deshalb keine Aussage.")
    Z["preis_tabelle"] = [[C_, fmt(sp[k][0]), fmt(sp[k][1]), sp[k][2]] for k, C_ in (("P1", "S1 sättigend"), ("P2", "S2 skaliert"))]
    Z["zickzack_s1"], Z["zickzack_s2"] = zickzack(pn, 0), zickzack(pn, 1)
    # --- Ring
    rb = ring_beobachtung(fz["ring"])
    Z["ring_text"] = ("Beobachtung an den Ringen n = 3 bis 8, kein Satz: " + (
        "bei geradem n kosten Baum und freie Wegwahl gleich, bei ungeradem n ist die freie Wegwahl billiger." if rb["gerade_gleich"] and rb["ungerade_billiger"]
        else "das Muster „gerades n gleich, ungerades n billiger“ gilt an diesen Ringen nicht durchgehend.") + _ring_untergrenze(fz["ring"]))
    return Z


def regler_text(rk: list) -> str:
    """Text zur Messreihe Regler K (n = 6, gemischt, 25 Netze je Graph) aus den Zeilen."""
    def m(g, var, K, feld, szen="S1"):
        return regler_k_mittel([r for r in rk if r["szen"] == szen], g, var, K, feld)[0]
    teile = []
    for g, name in (("voll", "vollständiger Graph"), ("zufall", "Zufallsnetz")):
        teile.append(f"{name}: K = 4 deckt {pct(m(g, 'szenarien', 4, 'deck_ecken'))} der frischen Ecken (K = 16: {pct(m(g, 'szenarien', 16, 'deck_ecken'))}) bei Kosten von {pct(m(g, 'szenarien', 4, 'ratio'))} "
                     f"(K = 16: {pct(m(g, 'szenarien', 16, 'ratio'))}) des Baums; die Mittelmatrix kostet {pct(m(g, 'mittelmatrix', 16, 'ratio'))} und deckt {pct(m(g, 'mittelmatrix', 16, 'deck_ecken'))}.")
    return "**Zähleinheit: Netze, je 25 je Graph, Mittel.** " + " ".join(teile)


def _ring_untergrenze(rows: list) -> str:
    """Satz zu den Ringen, deren freier Wert nur eine Untergrenze ist (n = 8): gleich dem Baum heißt dann auch der exakte Wert gleich dem Baum."""
    teile = []
    for r in rows:
        if not r["exakt"]:
            if gleich(r["FREI"], r["T"], 1e-9):
                teile.append(f" Für n = {r['n']} ist der freie Wert nur eine Untergrenze (Pool + Schnittbedingungen); sie ist gleich dem Baum, also ist auch der exakte Wert gleich dem Baum.")
            else:
                teile.append(f" Für n = {r['n']} ist der freie Wert nur eine Untergrenze (Pool + Schnittbedingungen): höchstens {pct(ersparnis(r['FREI'], r['T']))} Ersparnis.")
    return "".join(teile)
