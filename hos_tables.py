"""Messzeilen und Auswertung der eingefrorenen Tabellen (hos_frozen.json).

`messe_*` rechnet genau eine Zeile (eine Instanz) mit den Modulen der Demo und SplitMix64; `tools/hos_make_tables.py` ruft sie für alle Zellen auf und schreibt die
Zeilen in hos_frozen.json, `tests/test_claims.py` rechnet Stichproben neu und prüft jede Zahl der README gegen die Auswertungen unten. Entscheidungskriterien der
Messläufe stehen im Kopf von tools/hos_make_tables.py (vor dem Lauf festgelegt). Zähleinheit überall: Instanzen (Netze); ± Standardfehler des Mittels."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import hos_constants as C
from hos_baum import tree_dp
from hos_instanzen import Instanz, gen, pair_dist, ring_instanz
from hos_lp import cut_lp, cut_rows, deckung, design_for_matrices, free_exact, free_pool, splittable_lp
from hos_matrizen import preis_der_unsicherheit, ziehe
from hos_rng import SplitMix64

FROZEN_PATH = Path(__file__).resolve().parent / "hos_frozen.json"
GFAM = ("voll", "zufall")
BFAM = ("einheit", "gemischt", "ein_grosser")
KS = (1, 2, 4, 8, 16)


def lade_frozen() -> dict:
    with open(FROZEN_PATH, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ Zellen (welche Instanzen gemessen werden)
def zellen_leiter():
    """(n, Graph, b-Familie, Instanzen je Zelle): n = 6, 7 je Zelle 40; n = 8 nur `gemischt`, 25."""
    z = [(n, g, bf, 40) for n in (6, 7) for g in GFAM for bf in BFAM]
    z += [(8, g, "gemischt", 25) for g in GFAM]
    return z


def zellen_exakt():
    """n = 5 und 6 je Zelle 20, n = 7 je Zelle 4."""
    return [(n, g, bf, N) for n, N in ((5, 20), (6, 20), (7, 4)) for g in GFAM for bf in BFAM]


def zellen_preis_n():
    """n = 5 bis 10, je Zelle 20 Instanzen (n = 9: 12, n = 10: 8)."""
    return [(n, g, bf, 20 if n <= 8 else (12 if n == 9 else 8)) for n in (5, 6, 7, 8, 9, 10) for g in GFAM for bf in BFAM]


def instanz_seed(tabelle: str, zelle: int, k: int) -> int:
    return C.SEED_MESS[tabelle] + 1000 * zelle + k


def zeilen_plan(tabelle: str):
    """Liste (Zelle, k, n, Graph, b-Familie, Seed) aller Instanzen einer Tabelle."""
    zellen = {"leiter": zellen_leiter, "exakt": zellen_exakt, "preis_n": zellen_preis_n}[tabelle]()
    out = []
    for ci, (n, g, bf, N) in enumerate(zellen):
        for k in range(N):
            out.append((ci, k, n, g, bf, instanz_seed(tabelle, ci, k)))
    return out


# ------------------------------------------------------------------ Messzeilen
def _preise(inst: Instanz, T: float, seed: int, anzahl: dict) -> dict:
    rm = SplitMix64(seed + C.OFFSET_MATRIZEN)
    dpc = pair_dist(inst)
    out = {}
    for v in ("S1", "S2", "S3"):
        if anzahl.get(v, 0) > 0:
            out[v] = preis_der_unsicherheit(inst, T, ziehe(inst, v, anzahl[v], rm), dpc)["preis"]
    return out


def messe_leiter(n, g, bf, seed) -> dict:
    """Baum, Mehrweg, Schnitt-LP, freier Entwurf (Pool = Untergrenze) und der Preis der Unsicherheit je Verteilung."""
    inst = gen(n, g, bf, seed)
    T = tree_dp(inst)[0]
    M = splittable_lp(inst)[0]
    cuts = cut_rows(inst)
    CL = cut_lp(inst, cuts)[0]
    fr = free_pool(inst, SplitMix64(seed + C.OFFSET_POOL), cuts)
    p = _preise(inst, T, seed, C.PREIS_ANZAHL)
    return dict(n=n, graph=g, bfam=bf, seed=seed, T=T, M=M, CL=CL, POOL=fr["cost"], P1=p["S1"], P2=p["S2"], P3=p["S3"])


def messe_exakt(n, g, bf, seed) -> dict:
    """Wie messe_leiter, dazu der exakte freie Entwurf (alle Ecken der Hose-Menge)."""
    inst = gen(n, g, bf, seed)
    T = tree_dp(inst)[0]
    M = splittable_lp(inst)[0]
    CL = cut_lp(inst)[0]
    ex = free_exact(inst, seed + C.OFFSET_POOL)
    assert ex["exakt"]
    return dict(n=n, graph=g, bfam=bf, seed=seed, T=T, M=M, CL=CL, POOL=ex["pool_cost"], EX=ex["cost"], ecken=ex["ecken"], sek=ex["sekunden"])


def messe_preis_n(n, g, bf, seed) -> dict:
    inst = gen(n, g, bf, seed)
    T = tree_dp(inst)[0]
    p = _preise(inst, T, seed, {"S1": C.PREIS_ANZAHL["S1"], "S2": C.PREIS_ANZAHL["S2"]})
    return dict(n=n, graph=g, bfam=bf, seed=seed, T=T, P1=p["S1"], P2=p["S2"])


def messe_regler_k(g: str, seed: int, szen: str = "S1", ks=KS) -> list:
    """Regler K bei n = 6, b gemischt: Entwurf für K gezogene Szenarien aus `szen`, Deckung gegen 40 frische Ecken (S3) und 40 frische Ziehungen aus `szen`.

    Je K drei Varianten: szenarien, mit_schnitten, mittelmatrix (Entwurf für den Mittelwert der K Szenarien). Rückgabe: eine Zeile je (K, Variante)."""
    inst = gen(6, g, "gemischt", seed)
    T = tree_dp(inst)[0]
    cuts = cut_rows(inst)
    rs = SplitMix64(seed + C.OFFSET_SZENARIEN)
    rt = SplitMix64(seed + C.OFFSET_TEST)
    scen = ziehe(inst, szen, max(ks), rs)
    test_v = ziehe(inst, "S3", C.N_TEST, rt)
    test_z = ziehe(inst, szen, C.N_TEST, rt)
    rows = []
    for K in ks:
        for var in ("szenarien", "mit_schnitten", "mittelmatrix"):
            if var == "mittelmatrix":
                mats, cu = [scen[:K].mean(axis=0)], None
            else:
                mats, cu = list(scen[:K]), (cuts if var == "mit_schnitten" else None)
            cost, u = design_for_matrices(inst, mats, cu)
            dv, lv = deckung(inst, u, test_v)
            dz, lz = deckung(inst, u, test_z)
            rows.append(dict(graph=g, seed=seed, szen=szen, K=K, variante=var, kosten=cost, T=T, deck_ecken=dv, deck_ziehung=dz, lam_ecken=lv, lam_ziehung=lz))
    return rows


def messe_ring(n: int) -> dict:
    inst = ring_instanz(n)
    T = tree_dp(inst)[0]
    CL = cut_lp(inst)[0]
    if n <= C.N_EXACT_FROZEN:
        ex = free_exact(inst, 31 + n)
        assert ex["exakt"]
        return dict(n=n, T=T, CL=CL, FREI=ex["cost"], exakt=True, ecken=ex["ecken"])
    fr = free_pool(inst, SplitMix64(31 + n), cut_rows(inst))
    return dict(n=n, T=T, CL=CL, FREI=fr["cost"], exakt=False, ecken=0)


def messe_schwelle(g: str, seed: int, bv: int) -> dict:
    """n = 5, b = (b_v, 1, 1, 1, 1): Baum und exakter freier Entwurf am selben Netz (Gegenlage, Schwelle b_v = Summe der übrigen = 4)."""
    inst = gen(5, g, "einheit", seed).mit_b([bv, 1, 1, 1, 1])
    T = tree_dp(inst)[0]
    ex = free_exact(inst, seed + C.OFFSET_POOL)
    return dict(graph=g, seed=seed, bv=bv, T=T, EX=ex["cost"])


def messe_preset_seed(seed: int, bf: str) -> dict:
    """Voreinstellungstest: n = 6, vollständig, b-Familie bf, UI-Zufalls-Seed seed: Baum gegen exakten freien Entwurf."""
    inst = gen(6, "voll", bf, seed)
    T = tree_dp(inst)[0]
    ex = free_exact(inst, seed + C.OFFSET_POOL)
    assert ex["exakt"]
    return dict(seed=seed, bfam=bf, T=T, EX=ex["cost"])


# ------------------------------------------------------------------ Auswertungen (reine Funktionen auf den Zeilen)
def mean_se(a):
    a = np.asarray(a, float)
    if len(a) == 0:
        return float("nan"), float("nan")
    if len(a) == 1:
        return float(a[0]), float("nan")
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(len(a)))


def ersparnis(neu: float, alt: float) -> float:
    """Linie-Regel: Ersparnis = 1 − Neu ÷ Alt (hier Alt = Baum, Neu = freier Entwurf)."""
    return 1.0 - neu / alt


def aufschlag(alt: float, neu: float) -> float:
    """Linie-Regel: Aufschlag = Alt ÷ Neu − 1 (hier Alt = Baum, Neu = freier Entwurf)."""
    return alt / neu - 1.0


def gleich(a: float, b: float, tol: float = 1e-7) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def exakt_je_n(rows: list, n: int) -> dict:
    """Baum gegen exakten freien Entwurf für ein n: Mittel ± SE der Ersparnis und des Aufschlags, größte Werte, Zahl der Netze mit freier < Baum."""
    sub = [r for r in rows if r["n"] == n]
    sav = np.array([ersparnis(r["EX"], r["T"]) for r in sub])
    auf = np.array([aufschlag(r["T"], r["EX"]) for r in sub])
    ms, ses = mean_se(sav)
    ma, sea = mean_se(auf)
    return dict(n=n, N=len(sub), sav=ms, sav_se=ses, auf=ma, auf_se=sea, sav_max=float(sav.max()), auf_max=float(auf.max()),
                billiger=int(sum(1 for r in sub if not gleich(r["EX"], r["T"], 1e-7) and r["EX"] < r["T"])))


def pool_je_n(rows: list, n: int, ohne_gross: bool = False) -> dict:
    """Obergrenze der Ersparnis 1 − Pool ÷ Baum je n (der Pool ist nur eine Untergrenze der Kosten)."""
    sub = [r for r in rows if r["n"] == n and not (ohne_gross and r["bfam"] == "ein_grosser")]
    sav = np.array([ersparnis(r["POOL"], r["T"]) for r in sub])
    m, se = mean_se(sav)
    return dict(n=n, N=len(sub), sav=m, sav_se=se, sav_max=float(sav.max()))


def preis_spannen(rows: list, nmin: int = 6, nmax: int = 8) -> dict:
    """Kleinster und größter Zellenmittelwert des Preises je Verteilung (Zellen = n × Graph × b-Familie)."""
    out = {}
    for v in ("P1", "P2", "P3"):
        zm = {}
        for r in rows:
            if nmin <= r["n"] <= nmax:
                zm.setdefault((r["n"], r["graph"], r["bfam"]), []).append(r[v])
        mm = [float(np.mean(x)) for x in zm.values()]
        out[v] = (min(mm), max(mm), len(zm))
    return out


def regler_k_mittel(rows: list, graph: str, variante: str, K: int, feld: str) -> tuple:
    """Mittel ± SE eines Feldes (deck_ecken, deck_ziehung, kosten/T) über die Instanzen."""
    sub = [r for r in rows if r["graph"] == graph and r["variante"] == variante and r["K"] == K]
    if feld == "ratio":
        vals = [r["kosten"] / r["T"] for r in sub]
    else:
        vals = [r[feld] for r in sub]
    return mean_se(vals)
