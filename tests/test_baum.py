"""Baum-Entwurf: Handbeispiele, Randfälle und Orakel gegen die Definition (Aufzählung aller Bäume, Aufzählung aller ganzzahligen Matrizen, LP-Maximum)."""

import numpy as np
import pytest

from hos_baum import baum_ist_spannbaum, baum_kosten, extreme_matrix, seiten, trenn_matrix, tree_dp
from hos_instanzen import Instanz, gen, pairs_of, ring_instanz
from hos_matrizen import hose_ok, hose_vertex
from hos_pruefer import integer_matrices, tree_enum

FAMILIEN = [(g, bf) for g in ("voll", "zufall") for bf in ("einheit", "gemischt", "ein_grosser")]


# ----------------------------------------------------------------------------- Handbeispiele (von Hand gerechnet)
def test_zwei_standorte_kosten_sind_min_b_mal_laenge():
    """A: zwei Standorte b = (3, 2), Strecke 7: Last min(3, 2) = 2, Kosten 14."""
    inst = Instanz(2, [3, 2], [(0, 1)], [7.0])
    kosten, kanten, u = tree_dp(inst)
    assert kosten == pytest.approx(14.0) and kanten == [0] and u[0] == 2.0


def test_stern_k4_mit_b1_kostet_drei_und_hat_last_eins_je_speiche():
    """B: K4, alle b = 1, Einheitskosten: ein Stern, drei Speichen mit Last 1, Kosten 3 (andere Bäume: Pfad 1 + 2 + 1 = 4)."""
    inst = Instanz(4, [1] * 4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], [1.0] * 6)
    kosten, kanten, u = tree_dp(inst)
    assert kosten == pytest.approx(3.0)
    assert sorted(u[kanten]) == [1.0, 1.0, 1.0]
    assert tree_enum(inst) == pytest.approx(3.0)


def test_ring_c4_baum_ist_pfad_mit_lasten_1_2_1():
    """C: Ring C4, b = 1: Pfad mit Lasten 1, 2, 1, Kosten 4."""
    inst = ring_instanz(4)
    kosten, kanten, u = tree_dp(inst)
    assert kosten == pytest.approx(4.0) and sorted(u[kanten]) == [1.0, 1.0, 2.0]


def test_ring_c5_baum_ist_pfad_mit_lasten_1_2_2_1(ring5):
    """D: Ring C5, b = 1: Pfad (Ring ohne eine Strecke), Lasten 1, 2, 2, 1, Kosten 6; fünf gleich teure Pfade."""
    kosten, kanten, u = tree_dp(ring5)
    assert kosten == pytest.approx(6.0) and sorted(u[kanten]) == [1.0, 1.0, 2.0, 2.0]
    assert baum_ist_spannbaum(ring5, kanten) and baum_kosten(ring5, kanten, u) == pytest.approx(6.0)


# ----------------------------------------------------------------------------- Orakel: DP gegen Aufzählung aller Bäume
@pytest.mark.parametrize("n", [3, 4, 5, 6])
@pytest.mark.parametrize("fam", FAMILIEN)
def test_dp_gleich_aufzaehlung_aller_baeume(n, fam):
    for seed in range(2):
        inst = gen(n, fam[0], fam[1], 11 + seed)
        assert tree_dp(inst)[0] == pytest.approx(tree_enum(inst), rel=1e-9)


def test_dp_gleich_aufzaehlung_bei_sieben_standorten():
    inst = gen(7, "voll", "gemischt", 3)
    assert tree_dp(inst)[0] == pytest.approx(tree_enum(inst), rel=1e-9)


# ----------------------------------------------------------------------------- Orakel: Last der Baumkante gegen Definition
def test_last_einer_baumkante_gegen_aufzaehlung_aller_ganzzahligen_matrizen():
    """Fünf Standorte b = (2, 1, 3, 1, 2), Pfadbaum 0–1–2–3–4: die größte Last je Kante über ALLE zulässigen ganzzahligen Matrizen ist 2, 3, 3, 2 = min(b(A), b(B))."""
    inst = Instanz(5, [2, 1, 3, 1, 2], [(0, 1), (1, 2), (2, 3), (3, 4)], [1.0] * 4)
    matrizen = list(integer_matrices(5, inst.b))
    assert len(matrizen) == 131
    kanten = [0, 1, 2, 3]
    side = seiten(inst, kanten)
    S = trenn_matrix(inst, kanten, side)
    D = np.array(matrizen)
    assert list((D @ S.T).max(axis=0)) == [2.0, 3.0, 3.0, 2.0]
    assert list(tree_dp(inst)[2]) == [2.0, 3.0, 3.0, 2.0]


@pytest.mark.parametrize("fam", FAMILIEN)
def test_last_einer_baumkante_gleich_lp_maximum_ueber_die_hose_menge(fam):
    inst = gen(6, fam[0], fam[1], 5)
    _, kanten, u = tree_dp(inst)
    side = seiten(inst, kanten)
    S = trenn_matrix(inst, kanten, side)
    for row, k in enumerate(kanten):
        d = hose_vertex(inst, S[row])
        assert float(S[row] @ d) == pytest.approx(u[k], abs=1e-7)


def test_extremmatrix_ist_zulaessig_und_erreicht_die_kapazitaet():
    for fam in FAMILIEN:
        inst = gen(7, fam[0], fam[1], 21)
        _, kanten, u = tree_dp(inst)
        side = seiten(inst, kanten)
        S = trenn_matrix(inst, kanten, side)
        for row, k in enumerate(kanten):
            M = extreme_matrix(inst, side[k])
            assert hose_ok(inst, M)
            assert float(S[row] @ M) == pytest.approx(u[k])


def test_seiten_liefern_die_kleinere_seite():
    inst = Instanz(5, [2, 1, 3, 1, 2], [(0, 1), (1, 2), (2, 3), (3, 4)], [1.0] * 4)
    side = seiten(inst, [0, 1, 2, 3])
    assert [sorted(side[k]) for k in range(4)] == [[0], [0, 1], [3, 4], [4]]


# ----------------------------------------------------------------------------- Randfälle
def test_genau_zwei_standorte_und_gleiche_obergrenzen():
    inst = Instanz(2, [4, 4], [(0, 1)], [1.5])
    assert tree_dp(inst)[0] == pytest.approx(6.0)


def test_drei_standorte_zufallsnetz_ist_zusammenhaengend_und_spannbaum():
    for seed in range(20):
        inst = gen(3, "zufall", "gemischt", seed)
        _, kanten, _ = tree_dp(inst)
        assert baum_ist_spannbaum(inst, kanten)


def test_graph_ohne_verbindende_strecken_gibt_fehlermeldung():
    with pytest.raises(ValueError, match="Spannbaum"):
        Instanz(3, [1, 1, 1], [(0, 1)], [1.0])


def test_gleichstand_beim_baum_gibt_denselben_preis():
    """Ring C6: sechs Pfade gleich teuer; welcher gewählt wird, ändert die Kosten nicht."""
    assert tree_dp(ring_instanz(6))[0] == pytest.approx(tree_enum(ring_instanz(6)))


def test_zehn_standorte_rechnen_ohne_fehler():
    inst = gen(10, "zufall", "gemischt", 1)
    kosten, kanten, u = tree_dp(inst)
    assert baum_ist_spannbaum(inst, kanten) and kosten == pytest.approx(baum_kosten(inst, kanten, u))


def test_extremmatrix_mit_grosserer_seite_wird_abgelehnt():
    inst = Instanz(3, [3, 1, 1], [(0, 1), (0, 2), (1, 2)], [1.0] * 3)
    with pytest.raises(ValueError):
        extreme_matrix(inst, {0})


def test_paare_reihenfolge_ist_fest():
    assert pairs_of(4) == ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
