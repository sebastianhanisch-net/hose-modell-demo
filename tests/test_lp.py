"""Lineare Programme: Handbeispiele D, E, F (von Hand gerechnet), Orakel (zweite Formulierung, Aufzählung der Ecken), Ordnung der Wegwahlen, Zeitgrenze."""

import numpy as np
import pytest

from hos_baum import tree_dp
from hos_instanzen import Instanz, gen, pair_dist, pairs_of
from hos_lp import carries, cut_lp, cut_rows, deckung, design_for_matrices, free_exact, free_pool, neu_kosten, route_lambda, single_cost, splittable_lp
from hos_matrizen import hose_vertices, ziehe
from hos_pruefer import covers_by_paths, hose_vertices_enum
from hos_rng import SplitMix64


def _ecken(inst):
    return [v for v in hose_vertices(inst) if v.sum() > 1e-9]


# ----------------------------------------------------------------------------- Handbeispiel D: Ring C5
def test_ring5_zahlen_von_hand(ring5):
    assert tree_dp(ring5)[0] == pytest.approx(6.0)
    assert cut_lp(ring5)[0] == pytest.approx(5.0)
    assert splittable_lp(ring5)[0] == pytest.approx(6.0)      # Mehrweg = Baum
    ex = free_exact(ring5, 1)
    assert ex["exakt"] and ex["cost"] == pytest.approx(5.0)   # frei 5: Ersparnis 1/6, Aufschlag 20 %
    assert 1 - ex["cost"] / 6.0 == pytest.approx(1 / 6) and 6.0 / ex["cost"] - 1 == pytest.approx(0.2)


def test_ring5_hose_menge_hat_58_ecken_wie_die_aufzaehlung(ring5):
    V = hose_vertices(ring5)
    assert len(V) == 58
    ref = hose_vertices_enum(5, ring5.b)
    assert {tuple(np.round(v, 6)) for v in V} == {tuple(np.round(v, 6)) for v in ref}
    nonzero = [v for v in V if v.sum() > 1e-9]
    assert len(nonzero) == 57
    ganz = [v for v in nonzero if np.allclose(v, np.round(v))]
    assert len(ganz) == 25 and len(nonzero) - len(ganz) == 32          # 10 Einzelpaare + 15 Paar-Paare; 10 Dreiecke, 10 Dreieck + Paar, 12 Fünfzyklen mit Hälften


def test_ring5_pentagramm_beweist_die_untergrenze_und_der_ring_mit_u_eins_nimmt_alle_ecken_auf(ring5):
    P = pairs_of(5)
    pent = np.array([0.5 if (j - i) in (2, 3) else 0.0 for i, j in P])
    assert any(np.allclose(pent, v) for v in hose_vertices(ring5))
    assert single_cost(ring5, pent) == pytest.approx(5.0)
    u = np.ones(5)
    assert all(carries(ring5, u, v) for v in _ecken(ring5))
    for k in range(5):
        u2 = np.ones(5)
        u2[k] = 0.99
        assert not all(carries(ring5, u2, v) for v in _ecken(ring5))      # kein Spielraum: eine Kante um 1 % kürzen verletzt eine Ecke


def test_ring5_baumkapazitaeten_nehmen_alle_ecken_auf(ring5):
    assert ring5.edges == ((0, 1), (0, 4), (1, 2), (2, 3), (3, 4))
    u = np.array([1.0, 0.0, 2.0, 2.0, 1.0])            # Pfad 0-1-2-3-4 mit Lasten 1, 2, 2, 1; die Strecke (0, 4) fehlt
    assert all(carries(ring5, u, v) for v in _ecken(ring5))
    assert neu_kosten(ring5, u) == pytest.approx(6.0)


# ----------------------------------------------------------------------------- Handbeispiel E: Szenarien am Ring C5
def _paar(P, *paare):
    return np.array([1.0 if pq in paare else 0.0 for pq in P])


def test_ring5_szenarien_und_mittelmatrix_von_hand(ring5):
    P = pairs_of(5)
    matching = _paar(P, (0, 2), (1, 3))
    assert single_cost(ring5, matching) == pytest.approx(4.0)
    kosten, _ = design_for_matrices(ring5, [matching])
    assert kosten == pytest.approx(4.0)
    V = _ecken(ring5)
    # Entwurf (Wege 0-1-2 und 1-2-3): Kapazitäten 1, 2, 1 auf den Strecken 01, 12, 23; deckt genau 13 der 57 Ecken
    u_kurz = np.zeros(5)
    u_kurz[ring5.edges.index((0, 1))], u_kurz[ring5.edges.index((1, 2))], u_kurz[ring5.edges.index((2, 3))] = 1.0, 2.0, 1.0
    assert carries(ring5, u_kurz, matching) and sum(carries(ring5, u_kurz, v) for v in V) == 13
    # fünf Drehungen und ihre Mittelmatrix (2/5 auf fünf Paaren), Entwurf u = 0,8 je Ringkante
    rot = [_paar(P, tuple(sorted((r % 5, (r + 2) % 5))), tuple(sorted(((r + 1) % 5, (r + 3) % 5)))) for r in range(5)]
    mittel = np.mean(rot, axis=0)
    assert mittel.sum() == pytest.approx(2.0)
    assert design_for_matrices(ring5, [mittel])[0] == pytest.approx(4.0)
    u08 = np.full(5, 0.8)
    assert carries(ring5, u08, mittel) and sum(carries(ring5, u08, v) for v in V) == 21 and not any(carries(ring5, u08, m) for m in rot)
    kosten5, u5 = design_for_matrices(ring5, rot)
    assert kosten5 == pytest.approx(5.0) and all(carries(ring5, u5, v) for v in V)
    # Preis der Unsicherheit = Baum ÷ Einzelentwurf der Mittelmatrix = Baum ÷ Mittel der Einzelentwürfe über die 57 Ecken
    einzel = [single_cost(ring5, v) for v in V]
    assert max(einzel) == pytest.approx(5.0) and np.mean(einzel) == pytest.approx(2.8947, abs=5e-5)
    assert 6.0 / np.mean(einzel) == pytest.approx(2.0727, abs=5e-5)
    assert single_cost(ring5, np.mean(V, axis=0)) == pytest.approx(np.mean(einzel))


# ----------------------------------------------------------------------------- Handbeispiel F: Gegenlage am K4
def test_k4_gegenlage_b_gleich_summe_der_uebrigen(k4):
    inst = k4([3, 1, 1, 1])
    assert tree_dp(inst)[0] == pytest.approx(9.0)                     # 2 + 3 + 4 = Σ b_i · Abstand(0, i)
    ex = free_exact(inst, 1)
    assert ex["cost"] == pytest.approx(9.0)
    assert splittable_lp(inst)[0] == pytest.approx(9.0)


def test_k4_eins_weniger_bringt_den_effekt_zurueck(k4):
    inst = k4([2, 1, 1, 1])
    assert tree_dp(inst)[0] == pytest.approx(8.0)
    assert splittable_lp(inst)[0] == pytest.approx(8.0)               # Mehrweg = Baum
    assert free_exact(inst, 1)["cost"] == pytest.approx(7.5)


# ----------------------------------------------------------------------------- Orakel
@pytest.mark.parametrize("seed", range(4))
def test_einzelentwurf_formel_gleich_lp(seed):
    inst = gen(5 + seed % 2, ("voll", "zufall")[seed % 2], "gemischt", 40 + seed)
    dp = pair_dist(inst)
    rng = SplitMix64(seed)
    for d in ziehe(inst, "S1", 3, rng):
        assert design_for_matrices(inst, [d])[0] == pytest.approx(single_cost(inst, d, dp), rel=1e-7)


@pytest.mark.parametrize("seed", range(3))
def test_mehrweg_dual_gleich_maximum_ueber_alle_ecken(seed):
    inst = gen(5, ("voll", "zufall")[seed % 2], ("einheit", "gemischt", "ein_grosser")[seed], 60 + seed)
    _, u, G = splittable_lp(inst)
    lasten = hose_vertices(inst) @ G
    mx = lasten.max(axis=0)
    assert np.all(mx <= u + 1e-7)
    for e in range(inst.m):
        if inst.c[e] > 1e-9:
            assert mx[e] == pytest.approx(u[e], abs=1e-6)


@pytest.mark.parametrize("seed", range(4))
def test_ordnung_schnitt_pool_exakt_mehrweg_baum(seed):
    inst = gen(5, ("voll", "zufall")[seed % 2], ("einheit", "gemischt")[seed // 2], 80 + seed)
    T = tree_dp(inst)[0]
    M = splittable_lp(inst)[0]
    CL = cut_lp(inst)[0]
    fr = free_pool(inst, SplitMix64(seed))
    ex = free_exact(inst, seed)
    tol = 1e-6 * T
    assert CL <= fr["cost"] + tol and fr["cost"] <= ex["cost"] + tol and ex["cost"] <= M + tol and M <= T + tol
    assert ex["exakt"]


def test_exakter_wert_nimmt_jede_ecke_auf_und_der_zielwert_stimmt_mit_den_kapazitaeten(ring5):
    inst = gen(5, "voll", "gemischt", 7)
    ex = free_exact(inst, 3)
    assert ex["cost"] == pytest.approx(neu_kosten(inst, ex["u"]))
    assert all(route_lambda(inst, ex["u"], v) >= 1 - 1e-7 for v in _ecken(inst))


@pytest.mark.parametrize("seed", range(3))
def test_wegformulierung_stimmt_mit_dem_streckenfluss_ueberein(seed):
    """Zweite Formulierung (ein Variable je einfachem Weg) gegen den Streckenfluss, auch bei knappen Kapazitäten."""
    inst = gen(5, "voll", "gemischt", 90 + seed)
    rng = SplitMix64(seed)
    d = ziehe(inst, "S3", 1, rng)[0]
    _, u = design_for_matrices(inst, [d])
    for faktor in (1.0, 0.97, 1.05):
        uu = u * faktor
        assert covers_by_paths(inst, uu, d) == carries(inst, uu, d)


def test_deckung_und_kleinstes_lambda():
    inst = gen(5, "voll", "gemischt", 7)
    d = ziehe(inst, "S1", 1, SplitMix64(1))[0]
    _, u = design_for_matrices(inst, [d])
    anteil, lam = deckung(inst, u, [d, d * 0.5])
    assert anteil == 1.0 and lam >= 1.0 - 1e-7
    anteil, lam = deckung(inst, u * 0.5, [d])
    assert anteil == 0.0 and lam == pytest.approx(0.5, abs=1e-6)
    assert deckung(inst, u, []) == (1.0, 5.0)


def test_zeitgrenze_null_gibt_untergrenze_und_keine_exakte_meldung():
    inst = gen(6, "voll", "gemischt", 7)
    ex_frei = free_exact(inst, 1)
    ex_zeit = free_exact(inst, 1, time_limit=0.0)
    assert not ex_zeit["exakt"] and ex_zeit["cost"] <= ex_frei["cost"] + 1e-7


def test_schnittbedingungen_zaehlen_alle_teilmengen_mit_standort_null():
    inst = gen(5, "voll", "einheit", 1)
    assert len(cut_rows(inst)) == 2 ** 4 - 1


def test_zwei_standorte_exakt():
    inst = Instanz(2, [3, 2], [(0, 1)], [7.0])
    ex = free_exact(inst, 1)
    assert ex["exakt"] and ex["cost"] == pytest.approx(14.0)
