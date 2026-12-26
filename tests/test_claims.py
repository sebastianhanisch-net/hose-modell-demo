"""Jede Zahl des README, neu gerechnet (DEMO-PLAYBOOK §4/§11a): aus den eingefrorenen Messzeilen (hos_frozen.json, Erzeuger tools/hos_make_tables.py) über dieselben Auswertungsfunktionen
wie die App, oder live. Jeder Test prüft die Zahl UND dass ihr Wortlaut im README steht. Plattformabhängige Werte (Lineare Programme) nur als Band; die Messzeilen selbst sind Daten."""

import re
from pathlib import Path

import numpy as np
import pytest

import hos_befunde as BF
import hos_constants as C
import hos_tables as TB
from hos_baum import extreme_matrix, seiten, tree_dp, trenn_matrix
from hos_evaluation import fmt, pct
from hos_instanzen import gen
from hos_lp import free_exact
from hos_matrizen import hose_ok, ziehe
from hos_rng import SplitMix64

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
FZ = TB.lade_frozen()
LE, EX, RK = FZ["leiter"], FZ["exakt"], FZ["regler_k"]


def im_readme(*texte):
    for t in texte:
        assert t in README, f"nicht im README: {t!r}"


def pm(m, se):
    return f"{fmt(100 * m)} % ± {fmt(100 * se)} %"


def km(g, var, K, feld, szen="S1"):
    return TB.regler_k_mittel([r for r in RK if r["szen"] == szen], g, var, K, feld)[0]


# ------------------------------------------------------------------ Gegenprobe (live)
def test_gegenprobe_keine_verletzung_bei_3600_matrizen_und_66_kanten_ohne_spielraum():
    verletzt = gezogen = kanten_gesamt = kanten_erreicht = 0
    for n in (6, 7):
        for k in range(6):
            inst = gen(n, "voll" if k % 2 == 0 else "zufall", ("einheit", "gemischt", "ein_grosser")[k % 3], C.SEED_MESS["gegenprobe"] + 10 * n + k)
            _, kanten, u = tree_dp(inst)
            side = seiten(inst, kanten)
            S = trenn_matrix(inst, kanten, side)
            caps = np.array([u[e] for e in kanten])
            rng = SplitMix64(C.SEED_MESS["gegenprobe"] + 77 * n + k + C.OFFSET_MATRIZEN)
            for dist in ("S1", "S2", "S3"):
                D = ziehe(inst, dist, 100, rng)
                gezogen += len(D)
                assert all(hose_ok(inst, d) for d in D)
                verletzt += int(np.sum(((D @ S.T) > caps + 1e-9).any(axis=1)))
            for row, e in enumerate(kanten):
                kanten_gesamt += 1
                M = extreme_matrix(inst, side[e])
                kanten_erreicht += abs(float(S[row] @ M) - caps[row]) <= 1e-9 and hose_ok(inst, M)
    assert gezogen == 3600 and verletzt == 0 and kanten_gesamt == 66 and kanten_erreicht == 66
    im_readme("0 Verletzungen bei 3 600 gezogenen Matrizen", "bei 66 von 66 Baumkanten")


# ------------------------------------------------------------------ Mehrweg
def test_mehrweg_nie_billiger_als_der_baum():
    a, b = BF.mehrweg_gegen_baum(LE), BF.mehrweg_gegen_baum(EX)
    assert (a["N"], a["billiger"], b["N"], b["billiger"]) == (530, 0, 264, 0)
    im_readme("in 0 von 530 Netzen (n = 6 bis 8) und 0 von 264 Netzen (n = 5 bis 7)", "in 794 von 794 Netzen")


# ------------------------------------------------------------------ freie Wegwahl exakt
@pytest.mark.parametrize("n, text", [
    (5, "n = 5: 2,2 ± 0,3 % (2,4 ± 0,4 %), billiger in 47 von 120 Netzen, größte 13,5 % (15,7 %)"),
    (6, "n = 6: 1,3 ± 0,3 % (1,4 ± 0,3 %), 39 von 120, größte 14,6 % (17,0 %)"),
    (7, "n = 7: 2,1 ± 0,5 % (2,2 ± 0,6 %), 15 von 24, größte 8,3 % (9,1 %)"),
])
def test_freie_wegwahl_exakt_je_n(n, text):
    e = TB.exakt_je_n(EX, n)
    d = lambda x: fmt(100 * x, 1)           # noqa: E731
    erzeugt = f"n = {n}: {d(e['sav'])} ± {d(e['sav_se'])} % ({d(e['auf'])} ± {d(e['auf_se'])} %), "
    erzeugt += f"billiger in {e['billiger']} von {e['N']} Netzen, größte {d(e['sav_max'])} % ({d(e['auf_max'])} %)" if n == 5 else f"{e['billiger']} von {e['N']}, größte {d(e['sav_max'])} % ({d(e['auf_max'])} %)"
    assert erzeugt == text
    im_readme(text)


def test_freie_wegwahl_ohne_ein_grosser_und_voreinstellung():
    ohne = {n: TB.exakt_je_n([r for r in EX if r["bfam"] != "ein_grosser"], n) for n in (5, 6, 7)}
    assert [(ohne[n]["N"], fmt(100 * ohne[n]["sav"], 1)) for n in (5, 6, 7)] == [(80, "3,3"), (80, "1,9"), (16, "3,2")]
    im_readme("3,3 % (n = 5, 80 Netze), 1,9 % (n = 6, 80), 3,2 % (n = 7, 16)")
    sub = [r for r in EX if (r["n"], r["graph"], r["bfam"]) == (6, "voll", "gemischt")]
    assert len(sub) == 20 and pct(np.mean([r["EX"] / r["T"] for r in sub])) == "96,8 %" and pct(np.mean([r["T"] / r["EX"] - 1 for r in sub])) == "3,5 %"
    assert sum(1 for r in sub if r["EX"] < r["T"] * (1 - 1e-9)) == 16
    im_readme("im Mittel 96,8 % des Baums (Aufschlag 3,5 %), billiger in 16 von 20 Netzen")


def test_freie_wegwahl_ordnung_in_allen_264_netzen():
    assert all(r["CL"] <= r["EX"] * (1 + 1e-7) and r["EX"] <= r["M"] * (1 + 1e-7) and r["M"] <= r["T"] * (1 + 1e-7) and r["POOL"] <= r["EX"] * (1 + 1e-7) for r in EX)


def test_freie_wegwahl_zeilen_live_nachgerechnet_als_band():
    for r in [r for r in EX if r["n"] == 5][::40]:
        ex = free_exact(gen(5, r["graph"], r["bfam"], r["seed"]), r["seed"] + C.OFFSET_POOL)
        assert ex["exakt"] and ex["cost"] == pytest.approx(r["EX"], rel=1e-6) and ex["ecken"] == r["ecken"]


# ------------------------------------------------------------------ Pool, Schnitt-LP
def test_pool_gegen_exakt_und_obergrenzen():
    poolex = [(r["POOL"], r["EX"]) for r in EX if r["n"] in (6, 7)]
    assert len(poolex) == 144 and sum(1 for p, e in poolex if abs(p - e) <= 1e-7 * e) == 141
    assert fmt(100 * max((e - p) / e for p, e in poolex), 2) == "0,17"
    im_readme("gleich in 141 von 144 Netzen (n = 6, 7), größte relative Lücke 0,17 %")
    p = {n: TB.pool_je_n(LE, n) for n in (6, 7, 8)}
    q = {n: TB.pool_je_n(LE, n, True) for n in (6, 7)}
    assert [(p[n]["N"], fmt(100 * p[n]["sav"], 1), fmt(100 * p[n]["sav_max"], 1)) for n in (6, 7, 8)] == [(240, "1,0", "15,9"), (240, "1,3", "13,1"), (50, "1,7", "7,8")]
    assert [(q[n]["N"], fmt(100 * q[n]["sav"], 1)) for n in (6, 7)] == [(160, "1,4"), (160, "2,0")]
    im_readme("n = 6: 1,0 % (240 Netze), n = 7: 1,3 % (240), n = 8: 1,7 % (50, nur gemischt)", "n = 6: 1,4 %, n = 7: 2,0 %", "größte 15,9 %, 13,1 %, 7,8 %")


def test_pool_schnitt_lp_gleich_exakt_zaehlung():
    z = {n: (sum(1 for r in EX if r["n"] == n and abs(r["CL"] - r["EX"]) <= 1e-7 * r["EX"]), sum(1 for r in EX if r["n"] == n)) for n in (5, 6, 7)}
    assert z == {5: (101, 120), 6: (108, 120), 7: (16, 24)}
    im_readme("gleich in 101 von 120 (n = 5), 108 von 120 (n = 6), 16 von 24 (n = 7)")


# ------------------------------------------------------------------ Gegenlage, Schwelle
def test_gegenlage_satz_und_messung():
    g = BF.gegenlage(LE)
    assert (g["n"], g["gleich"], g["sp"], g["stern"], g["stern_voll"], g["n_voll"], g["stern_zufall"], g["n_zufall"]) == (160, 160, 160, 82, 80, 80, 2, 80)
    assert [(sum(1 for r in EX if r["n"] == n and r["bfam"] == "ein_grosser" and r["EX"] < r["T"] * (1 - 1e-9)), sum(1 for r in EX if r["n"] == n and r["bfam"] == "ein_grosser")) for n in (5, 6, 7)] == [(0, 40), (0, 40), (0, 8)]
    im_readme("Baum = Σ in 160 von 160 Netzen", "Kürzeste-Wege-Baum um v in 160 von 160", "Stern um v in 82 (alle 80 vollständigen, 2 von 80 im Zufallsnetz)", "in 0 von 88 exakt gerechneten")


def test_schwelle_b_v():
    s = {x["bv"]: x for x in BF.schwelle_je_bv(FZ["schwelle"])}
    assert [(s[b]["billiger"], s[b]["N"]) for b in (3, 4, 5)] == [(8, 24), (0, 24), (0, 24)]
    assert pct(s[3]["auf"]) == "5,2 %" and pct(s[3]["auf_max"]) == "10,0 %"
    im_readme("b_v = 3: Baum teurer in 8 von 24 Netzen (Aufschlag in diesen im Mittel 5,2 %, größter 10,0 %); b_v = 4 und 5: in 0 von 24 und 0 von 24")
    # 95-%-Bereich (Wilson) für 8 von 24, wie im README genannt: etwa 18 bis 53 %
    n, k, z = 24, 8, 1.96
    mitte = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    halb = z * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert (round(100 * (mitte - halb)), round(100 * (mitte + halb))) == (18, 53)
    im_readme("(95-%-Bereich etwa 18 bis 53 %)")


# ------------------------------------------------------------------ Preis
def test_preis_haengt_an_der_verteilung():
    zellen = {}
    for r in LE:
        zellen.setdefault((r["n"], r["graph"], r["bfam"]), []).append(r)
    spannen = {}
    for v in ("P1", "P2", "P3"):
        m = {k: float(np.mean([r[v] for r in x])) for k, x in zellen.items()}
        spannen[v] = (fmt(min(m.values())), fmt(max(m.values())))
    assert spannen == {"P1": ("1,26", "1,56"), "P2": ("1,05", "1,34"), "P3": ("1,26", "1,44")}
    gross = {v: [float(np.mean([r[v] for r in x])) for k, x in zellen.items() if k[2] == "ein_grosser"] for v in ("P1", "P2")}
    assert (fmt(min(gross["P1"])), fmt(max(gross["P1"])), fmt(min(gross["P2"])), fmt(max(gross["P2"]))) == ("1,42", "1,46", "1,05", "1,06")
    pv = BF.preis_verteilung(FZ["preis_n"])
    assert (pv["ueber"], pv["zellen"]) == (30, 36)
    im_readme("S1 1,26 bis 1,56, S2 1,05 bis 1,34, S3 1,26 bis 1,44", "in 30 von 36 Zellen", "S1 1,42 bis 1,46 gegen S2 1,05 bis 1,06")


def test_preis_ueber_n_s2_steigt_in_allen_zellen_s1_nicht_einheitlich():
    w1, w2 = BF.preis_waechst(FZ["preis_n"]), BF.preis_waechst(FZ["preis_n"], feld=1)
    assert (w1["steigt"], w1["zellen"], w2["steigt"]) == (4, 6, 4)            # Zählung „um mehr als 0,02“
    assert (w1["positiv"], w2["positiv"]) == (6, 6)                          # S2 steigt in allen 6 Zellen; S1 auch im Mittel, aber zwei Zellen nur um 0,009 und 0,015
    z = BF.preis_zellen(FZ["preis_n"])
    d = lambda feld, g, bf: z[(9, g, bf)][feld] - z[(5, g, bf)][feld]        # noqa: E731
    s1_flach = sorted((g, bf) for g in TB.GFAM for bf in TB.BFAM if d(0, g, bf) <= 0.02)
    assert s1_flach == [("voll", "einheit"), ("zufall", "einheit")]            # die beiden Zellen mit b = 1
    assert [fmt(d(0, g, "einheit"), 3) for g in ("voll", "zufall")] == ["0,009", "0,015"]
    s2 = {(g, bf): d(1, g, bf) for g in TB.GFAM for bf in TB.BFAM}
    assert sorted(k for k, v in s2.items() if v <= 0.02) == [("voll", "ein_grosser"), ("zufall", "ein_grosser")]
    assert [fmt(s2[("voll", "ein_grosser")], 3), fmt(s2[("zufall", "ein_grosser")], 3)] == ["0,013", "0,013"]
    gross = sorted(v for k, v in s2.items() if v > 0.02)
    assert (fmt(gross[0]), fmt(gross[-1])) == ("0,13", "0,18")
    # die beiden S1-Zellen mit b = 1 liegen innerhalb des Standardfehlers der Differenz (ungepaart)
    for g in TB.GFAM:
        a = [r["P1"] for r in FZ["preis_n"] if (r["n"], r["graph"], r["bfam"]) == (5, g, "einheit")]
        b = [r["P1"] for r in FZ["preis_n"] if (r["n"], r["graph"], r["bfam"]) == (9, g, "einheit")]
        assert abs(np.mean(b) - np.mean(a)) < (np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)) ** 0.5
    z1 = [fmt(x) for _, x in BF.zickzack(FZ["preis_n"], 0)]
    z2 = BF.zickzack(FZ["preis_n"], 1)
    assert z1 == ["1,58", "1,29", "1,58", "1,38", "1,59", "1,42"] and (fmt(z2[0][1]), fmt(z2[-1][1])) == ("1,26", "1,42")
    assert all(z2[i][1] < z2[i + 1][1] for i in range(len(z2) - 1))
    im_readme("S2: von n = 5 auf 9 steigt er in allen 6 Zellen (Graph × b-Familie), um 0,13 bis 0,18 in 4 Zellen und nur um 0,013 bei „ein großer Standort“",
              "S1: kein einheitlicher Verlauf; er steigt in 4 von 6 Zellen um mehr als 0,02, in den beiden Zellen mit b = 1 bleibt er flach (+0,009 und +0,015, im Rahmen des Standardfehlers)",
              "S1 1,58 / 1,29 / 1,58 / 1,38 / 1,59 / 1,42 für n = 5 bis 10 (gerade n niedrig), S2 1,26 bis 1,42 steigend")
    text = BF.zusammenfassung(FZ)["preis_text"]
    assert "Bei S2 steigt er in allen 6 Zellen" in text and "bei S1 ist der Verlauf nicht einheitlich" in text and "in 2 Zellen (b = 1) bleibt er nahezu flach" in text
    assert "0,009 bis 0,19" in text and "0,013 bis 0,18" in text and "ein einheitlicher Verlauf in n ist das nicht" not in text


# ------------------------------------------------------------------ Regler K
def test_regler_k_deckung_und_kosten():
    assert len({r["seed"] for r in RK if r["szen"] == "S1" and r["graph"] == "voll"}) == 25
    ks = (1, 2, 4, 8, 16)

    def reihe(g, feld, var="szenarien", szen="S1"):
        return " / ".join(fmt(100 * km(g, var, K, feld, szen), 1) for K in ks)

    assert reihe("voll", "deck_ecken") == "2,0 / 24,0 / 53,5 / 87,1 / 98,5" and reihe("zufall", "deck_ecken") == "9,7 / 44,8 / 79,8 / 94,4 / 98,7"
    assert reihe("voll", "ratio") == "71,0 / 84,0 / 94,0 / 96,5 / 97,9" and reihe("zufall", "ratio") == "73,0 / 86,3 / 94,8 / 97,4 / 98,2"
    im_readme("vollständiger Graph 2,0 / 24,0 / 53,5 / 87,1 / 98,5 %, Zufallsnetz 9,7 / 44,8 / 79,8 / 94,4 / 98,7 %", "vollständig 71,0 / 84,0 / 94,0 / 96,5 / 97,9 %, Zufallsnetz 73,0 / 86,3 / 94,8 / 97,4 / 98,2 %")
    assert all(km("voll", "szenarien", ks[i], "deck_ecken") < km("voll", "szenarien", ks[i + 1], "deck_ecken") for i in range(4))     # monoton in K


def test_regler_k_vergleichsmarke_exakt_fuer_dieselben_netze():
    """Der exakte freie Entwurf ÷ Baum der 25 Netze je Graph (98,1 % und 98,5 %; einmal an allen 50 Netzen gerechnet, nicht eingefroren, rund 2 Minuten):
    hier live an je drei Netzen: die Kosten des Entwurfs mit Schnittbedingungen liegen nicht über dem exakten Wert; Wortlaut und Bereich im README."""
    for g in ("voll", "zufall"):
        seeds = sorted({r["seed"] for r in RK if r["szen"] == "S1" and r["graph"] == g})[:3]
        for sd in seeds:
            inst = gen(6, g, "gemischt", sd)
            ex = free_exact(inst, sd + C.OFFSET_POOL)
            zeile = [r for r in RK if r["szen"] == "S1" and r["graph"] == g and r["seed"] == sd and r["K"] == 4 and r["variante"] == "mit_schnitten"][0]
            assert ex["exakt"] and zeile["kosten"] <= ex["cost"] * (1 + 1e-6) and ex["cost"] <= zeile["T"] * (1 + 1e-9)
    im_readme("für dieselben 25 Netze je Graph bei 98,1 % (vollständig) bzw. 98,5 % (Zufallsnetz) des Baums", "der Wert 96,8 % der Tabelle oben gehört zu 20 anderen Netzen")
    # die Szenarien-Entwürfe für K = 16 (97,9 % / 98,2 %) liegen im Mittel unter dieser Marke, K = 8 ebenfalls
    assert all(km(g, "szenarien", K, "ratio") < m for g, m in (("voll", 0.9808), ("zufall", 0.9845)) for K in (8, 16))


def test_regler_k_pruefen_an_der_eigenen_verteilung():
    diff = {(g, K): 100 * (km(g, "szenarien", K, "deck_ziehung") - km(g, "szenarien", K, "deck_ecken")) for g in ("voll", "zufall") for K in (1, 2, 4, 8, 16)}
    assert fmt(max(diff.values()), 1) == "8,2" and max(diff, key=diff.get) == ("voll", 4)
    s2 = lambda g, K, f: fmt(100 * km(g, "szenarien", K, f, "S2"), 1)      # noqa: E731
    assert (s2("voll", 4, "deck_ecken"), s2("zufall", 4, "deck_ecken"), s2("voll", 4, "deck_ziehung"), s2("zufall", 4, "deck_ziehung")) == ("0,0", "1,0", "5,9", "22,2")
    assert (s2("voll", 16, "deck_ecken"), s2("zufall", 16, "deck_ecken"), s2("voll", 16, "deck_ziehung"), s2("zufall", 16, "deck_ziehung")) == ("0,1", "5,6", "52,7", "71,7")
    im_readme("höchstens 8,2 Prozentpunkte (K = 4, vollständig)", "K = 4 Ecken 0,0 % / 1,0 % gegen Ziehungen 5,9 % / 22,2 %", "K = 16 Ecken 0,1 % / 5,6 % gegen Ziehungen 52,7 % / 71,7 %",
              "deckt der Entwurf 0,1 % (vollständiger Graph) bzw. 5,6 % (Zufallsnetz) der frischen Ecken, aber 52,7 % bzw. 71,7 %")


def test_regler_k_mittelmatrix_und_schnitte():
    mm = lambda g, f: fmt(100 * km(g, "mittelmatrix", 16, f), 1)         # noqa: E731
    assert (mm("voll", "ratio"), mm("zufall", "ratio"), mm("voll", "deck_ecken"), mm("zufall", "deck_ecken")) == ("72,0", "75,3", "0,0", "0,1")
    hoechst = max(km(g, "mittelmatrix", K, "deck_ecken") for g in ("voll", "zufall") for K in (2, 4, 8))
    assert fmt(100 * hoechst, 1) == "5,1"
    sch = {(g, K): (km(g, "mit_schnitten", K, "ratio"), km(g, "mit_schnitten", K, "deck_ecken")) for g in ("voll", "zufall") for K in (1, 2, 4, 8, 16)}
    assert all(sch[(g, K)] == pytest.approx(sch[(g, 1)]) for (g, K) in sch)                   # für jedes K gleich
    assert [fmt(100 * sch[(g, 4)][0], 1) for g in ("voll", "zufall")] == ["97,9", "98,4"] and [fmt(100 * sch[(g, 4)][1], 1) for g in ("voll", "zufall")] == ["98,5", "99,9"]
    im_readme("K = 16: Kosten 72,0 % / 75,3 % des Baums, Deckung der Ecken 0,0 % / 0,1 %; K = 2 bis 8 höchstens 5,1 %", "Kosten 97,9 % / 98,4 % des Baums, Deckung der Ecken 98,5 % / 99,9 %")


def test_regler_k_zeile_live_nachgerechnet_als_band():
    r0 = [r for r in RK if r["szen"] == "S1" and r["K"] == 4 and r["variante"] == "szenarien"][0]
    neu = [r for r in TB.messe_regler_k(r0["graph"], r0["seed"], "S1", ks=(4,)) if r["variante"] == "szenarien"][0]
    assert neu["kosten"] == pytest.approx(r0["kosten"], rel=1e-6) and neu["deck_ecken"] == pytest.approx(r0["deck_ecken"], abs=0.026)


# ------------------------------------------------------------------ Ring
def test_ring_baum_durch_frei():
    rows = FZ["ring"]
    assert [fmt(r["T"] / r["FREI"], 3) for r in rows] == ["1,333", "1,000", "1,200", "1,000", "1,143", "1,000"]
    assert [r["exakt"] for r in rows] == [True] * 5 + [False]
    assert BF.ring_beobachtung(rows)["gerade_gleich"] and BF.ring_beobachtung(rows)["ungerade_billiger"]
    im_readme("n = 3: 1,333; 4: 1,000; 5: 1,200; 6: 1,000; 7: 1,143; 8: 1,000 (bei n = 8 ist der freie Wert nur eine Untergrenze; sie ist gleich dem Baum, und weil Untergrenze ≤ frei ≤ Baum gilt, ist der exakte freie Wert dort gleich dem Baum)")


# ------------------------------------------------------------------ Voreinstellung
def test_voreinstellung_seeds_und_default_seed():
    z = BF.preset_seed_zaehlung(FZ["preset_seeds"])
    assert (z["gemischt"]["billiger"], z["gemischt"]["gleich"], z["gemischt"]["N"]) == (76, 24, 100) and (z["ein_grosser"]["gleich"], z["ein_grosser"]["N"]) == (100, 100)
    r7 = [r for r in FZ["preset_seeds"] if r["bfam"] == "gemischt" and r["seed"] == C.DEFAULT_SEED][0]
    assert r7["EX"] < r7["T"] * (1 - 1e-9)                      # der Voreinstellungs-Zufalls-Seed gehört zu den 76
    assert [r["seed"] for r in FZ["preset_seeds"] if r["bfam"] == "gemischt"] == list(range(1, 101))
    im_readme("gemischt: freie Wegwahl billiger in 76 von 100 Seeds, gleich in 24", "Baum = frei in 100 von 100 (Satz)")


def test_voreinstellung_live_zahlen_der_app_beim_standard_zufalls_seed():
    from hos_evaluation import Settings, analyse_leiter
    a = analyse_leiter(Settings())
    assert (fmt(a.T, 1), fmt(a.FREI, 1)) == ("318,3", "303,8") and a.frei_exakt
    assert pct(1 - a.FREI / a.T) == "4,6 %" and pct(a.T / a.FREI - 1) == "4,8 %"


# ------------------------------------------------------------------ Zeiten (nur Bericht)
def test_zeiten_stehen_im_readme_und_haengen_an_keinem_test():
    z6 = [r["sek"] for r in EX if r["n"] == 6]
    z7 = [r["sek"] for r in EX if r["n"] == 7]
    assert (fmt(np.median(z6), 1), fmt(max(z6), 1), fmt(np.median(z7), 1), fmt(max(z7), 1)) == ("1,1", "7,8", "5,2", "59,8")
    assert round(100 * np.mean([x < 3 for x in z6])) == 87 and len(z6) == 120
    im_readme("bei n = 6 Median 1,1 s, in 87 % der 120 Netze unter 3 s, größter Wert 7,8 s; bei n = 7 Median 5,2 s, größter 59,8 s")
    app = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert "bei n = 6 meist unter 3 Sekunden (in den Messreihen bei 87 % der Netze), selten bis 8" in app


def test_ersparnis_zahlen_der_readme_bleiben_gemessen():
    """Die Zahlen, die früher der handgemachte Expander „In einfachen Worten“ nannte (1,3 bis 2,2 % im Mittel, bis 14,6 % im Einzelfall), stehen in der README und sind gemessen."""
    sav = {n: TB.exakt_je_n(EX, n) for n in (5, 6, 7)}
    mitten = [100 * sav[n]["sav"] for n in (5, 6, 7)]
    assert (fmt(min(mitten), 1), fmt(max(mitten), 1)) == ("1,3", "2,2")
    assert fmt(100 * max(sav[n]["sav_max"] for n in (5, 6, 7)), 1) == "14,6"
    im_readme("n = 5: 2,2 ± 0,3 %", "n = 6: 1,3 ± 0,3 %", "größte 14,6 %")


def test_einfache_worte_kommen_aus_der_spezifikation_und_nicht_von_hand():
    """Der Expander „In einfachen Worten“ steht zwischen den Markierungen des Werkzeugs `set_demo_explainer.py`; die Texte der App kennen keinen eigenen mehr."""
    wurzel = Path(__file__).resolve().parent.parent
    app = (wurzel / "app.py").read_text(encoding="utf-8")
    assert "# erklaerseite:einfach:start" in app and "# erklaerseite:einfach:end" in app and app.count('st.expander("💬 In einfachen Worten")') == 1
    assert "# erklaerseite:lesehilfe:start" in app
    import hos_texte as X
    assert not hasattr(X, "EINFACHE_WORTE") and not hasattr(X, "MATHE_LESEHILFE")


def test_verteilung_heisst_nur_die_zufallsregel_ein_einzelnes_muster_heisst_matrix():
    """„Verteilung“ ist in Demo und README die Ziehregel S1 bis S3; ein einzelnes Verkehrsmuster heißt Verkehrsmatrix (oder Matrix)."""
    import hos_texte as X
    wurzel = Path(__file__).resolve().parent.parent
    app = (wurzel / "app.py").read_text(encoding="utf-8")
    app = re.sub(r"# erklaerseite:[a-z]+:start.*?# erklaerseite:[a-z]+:end", "", app, flags=re.S)       # die erzeugten Blöcke gehören der Spezifikation der Erklärseite, nicht dieser Demo
    texte = X.EINLEITUNG + X.SO_FUNKTIONIERT + X.GRENZEN + "".join(b + f for b, f in X.MATHE_BLOECKE) + X.MATHE_WEITERE + app + README
    for falsch in ("für jede Verteilung", "je Verteilung wechseln", "jede mögliche Verteilung", "bekannte Verteilung", "eine einzelne Verteilung", "für eine Verteilung", "jeder Verteilung"):
        assert falsch not in texte, falsch
    assert "Das Netz soll **jede** mögliche Verkehrsmatrix aufnehmen" in X.EINLEITUNG


def test_symbole_und_basisfall_stehen_im_expander_und_pi_ist_nichtnegativ():
    import hos_texte as X
    for symbol in ("$F(S,r)$", "$H(T,r)$", "$\\delta(S)$", "$g^{p}_e$", "$\\pi^{e}_v$", "$\\mathrm{dist}_p$", "Basisfall: $F(\\{r\\},r)=0$"):
        assert symbol in X.MATHE_WEITERE, symbol
    mehrweg = [b for b, f in X.MATHE_BLOECKE if b.startswith("Mehrweg")][0]
    assert "\\pi^{e}_v \\ge 0$ sind die Dualvariablen" in mehrweg
    assert any("Basisfall $F(\\{r\\},r)=0$" in b for b, f in X.MATHE_BLOECKE)
    im_readme("Ordnung (bewiesen, nicht nur gemessen): Schnitt-LP ≤ frei ≤ Mehrweg ≤ Baum", "Gemessen" if False else "Dass Mehrweg nie unter dem Baum liegt, ist dagegen nur gezählt (794 Netze)")


def test_aufwand_der_teilmengen_programmierung_ist_n_mal_3_hoch_n():
    wurzel = Path(__file__).resolve().parent.parent
    for datei in ("README.md", "app.py", "hos_baum.py"):
        text = (wurzel / datei).read_text(encoding="utf-8")
        assert "O(3^n)" not in text, datei
    assert "Aufwand O(n · 3^n)" in README and "Aufwand O(n · 3^n)" in (wurzel / "app.py").read_text(encoding="utf-8")
    assert "in O(n · 3^n)" in (wurzel / "hos_baum.py").read_text(encoding="utf-8")


def test_literaturaussagen_zu_festen_anteilen():
    # Goyal, Olver und Shepherd 2013: Baum optimal mit einem Weg je Paar (Theorem 1.1), nicht mit festen Anteilen (Abschnitt 3); die Zählung der Demo ist kein Satz
    import hos_texte as X
    for text in (README, X.GRENZEN, BF.zusammenfassung(FZ)["mehrweg_text"]):
        assert "Goyal, Olver" in text and "billiger sind als jeder Baum" in text
        assert "nicht geprüft (am Original" not in text and "Lesestufe" not in text
    assert "Theorem 1.1" in README and "Theorem 1.1" in X.GRENZEN


def test_readme_hat_keine_offenen_marken_und_den_fuss_der_app():
    assert not re.search(r"TO" r"DO|\{\{|\}\}", README)
    app = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    fuss = README.strip().splitlines()[-1]
    assert "Diese Demo ist Teil des Portfolios von" in fuss and fuss.split(". Mehr zu den Demos:")[1] in app
