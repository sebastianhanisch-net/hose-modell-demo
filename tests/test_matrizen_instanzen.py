"""Instanzen-Erzeuger (Wiederholbarkeit, Familien), Ziehverteilungen (zulässig, Eigenschaften), Ecken der Hose-Menge und der Preis der Unsicherheit."""

import numpy as np
import pytest

from hos_baum import tree_dp
from hos_instanzen import Instanz, apsp, b_dominiert, connected, gen, pair_dist, pairs_of, ring_instanz
from hos_lp import design_for_matrices, single_cost
from hos_matrizen import hose_ok, hose_vertex, hose_vertices, preis_der_unsicherheit, sample_s1, sample_s2, ziehe
from hos_pruefer import hose_vertices_enum
from hos_rng import SplitMix64

EINGEFROREN_PTS_SEED7 = ((87, 4), (46, 3), (74, 5), (98, 82))      # gen(4, "voll", "gemischt", 7), eingefroren am 2026-12-13
EINGEFROREN_B_SEED7 = [1, 1, 4, 2]


# ----------------------------------------------------------------------------- Instanzen
def test_gleicher_zufalls_seed_gibt_dasselbe_netz_und_anderer_ein_anderes():
    a, b, c = gen(6, "zufall", "gemischt", 5), gen(6, "zufall", "gemischt", 5), gen(6, "zufall", "gemischt", 6)
    assert a.edges == b.edges and list(a.b) == list(b.b) and a.pts == b.pts
    assert a.pts != c.pts


def test_feste_zufallswerte_bitgleich_auf_jeder_plattform():
    """Ganzzahlige Zufallszahlen aus SplitMix64: Punkte und Obergrenzen sind plattformfest (eingefroren am 2026-12-13)."""
    inst = gen(4, "voll", "gemischt", 7)
    assert inst.pts == EINGEFROREN_PTS_SEED7 and list(inst.b) == EINGEFROREN_B_SEED7
    r = SplitMix64(7)
    erwartet_pts = tuple((r.below(100), r.below(100)) for _ in range(4))
    assert inst.pts == erwartet_pts
    assert list(inst.b) == [1 + r.below(5) for _ in range(4)]


@pytest.mark.parametrize("n", [2, 3, 6, 10])
def test_b_familien(n):
    e = gen(n, "voll", "einheit", 1)
    g = gen(n, "voll", "gemischt", 1)
    z = gen(n, "voll", "ein_grosser", 1)
    assert list(e.b) == [1] * n
    assert all(1 <= x <= 5 for x in g.b)
    assert sorted(z.b)[-1] == max(1, n - 1) and sorted(z.b)[:-1] == [1] * (n - 1)


def test_zufallsnetz_ist_immer_zusammenhaengend_und_ring_hat_n_strecken():
    for seed in range(40):
        for n in (3, 5, 8):
            inst = gen(n, "zufall", "einheit", seed)
            assert connected(n, inst.edges)
    r = gen(6, "ring", "einheit", 1)
    assert r.m == 6 and all(c == 1.0 for c in r.c)
    assert ring_instanz(3).m == 3 and ring_instanz(2).m == 1


def test_kosten_sind_die_euklidische_laenge_der_strecke():
    inst = gen(5, "voll", "einheit", 3)
    for (i, j), c in zip(inst.edges, inst.c):
        assert c == pytest.approx(np.hypot(inst.pts[i][0] - inst.pts[j][0], inst.pts[i][1] - inst.pts[j][1]))


def test_unbekannte_familie_und_zu_wenige_standorte_werden_abgelehnt():
    with pytest.raises(ValueError):
        gen(5, "stern", "einheit", 1)
    with pytest.raises(ValueError):
        gen(1, "voll", "einheit", 1)


def test_b_dominiert_findet_den_standort_mit_b_gleich_summe_der_uebrigen():
    assert b_dominiert(gen(6, "voll", "ein_grosser", 4)) is not None
    assert b_dominiert(Instanz(4, [3, 1, 1, 1], [(0, 1), (0, 2), (0, 3)], [1, 1, 1])) == 0
    assert b_dominiert(Instanz(4, [2, 1, 1, 1], [(0, 1), (0, 2), (0, 3)], [1, 1, 1])) is None


def test_kuerzeste_wege_gegen_floyd_warshall_von_hand():
    inst = Instanz(3, [1, 1, 1], [(0, 1), (1, 2), (0, 2)], [1.0, 1.0, 5.0])
    D = apsp(3, inst.edges, inst.c)
    assert D[0, 2] == 2.0 and list(pair_dist(inst)) == [1.0, 2.0, 1.0]


# ----------------------------------------------------------------------------- Ziehverteilungen
@pytest.mark.parametrize("fam", ["einheit", "gemischt", "ein_grosser"])
@pytest.mark.parametrize("verteilung", ["S1", "S2", "S3"])
def test_gezogene_matrizen_sind_hose_zulaessig(fam, verteilung):
    for n in (3, 5, 7):
        inst = gen(n, "voll", fam, 8 + n)
        for d in ziehe(inst, verteilung, 12, SplitMix64(n)):
            assert hose_ok(inst, d)


def test_s1_ist_saettigend_hoechstens_ein_standort_hat_noch_platz():
    for seed in range(30):
        inst = gen(6, "voll", "gemischt", seed)
        d = sample_s1(inst, SplitMix64(seed))
        rest = inst.b - np.array([sum(d[p] for p, (i, j) in enumerate(pairs_of(6)) if v in (i, j)) for v in range(6)])
        assert np.sum(rest > 1e-9) <= 1 and np.all(d == np.round(d))


def test_s2_ist_positiv_und_nahe_an_den_obergrenzen():
    inst = gen(6, "voll", "einheit", 2)
    d = sample_s2(inst, SplitMix64(2))
    assert np.all(d > 0)
    zeile = np.array([sum(d[p] for p, (i, j) in enumerate(pairs_of(6)) if v in (i, j)) for v in range(6)])
    assert zeile.max() == pytest.approx(1.0, abs=1e-6) and zeile.min() > 0.5


def test_s3_ist_eine_ecke_der_hose_menge():
    inst = gen(5, "voll", "einheit", 2)
    ecken = {tuple(np.round(v, 6)) for v in hose_vertices(inst)}
    for d in ziehe(inst, "S3", 10, SplitMix64(4)):
        assert tuple(np.round(d, 6)) in ecken


def test_ziehen_mit_null_matrizen_gibt_leere_tabelle():
    inst = gen(4, "voll", "einheit", 1)
    assert ziehe(inst, "S1", 0, SplitMix64(1)).shape == (0, 6)


def test_gleicher_zufalls_seed_gibt_dieselben_matrizen():
    inst = gen(5, "voll", "gemischt", 3)
    assert np.array_equal(ziehe(inst, "S2", 5, SplitMix64(9)), ziehe(inst, "S2", 5, SplitMix64(9)))


# ----------------------------------------------------------------------------- Ecken
def test_qhull_gegen_aufzaehlung_aller_basisloesungen_bei_fuenf_standorten():
    for fam in ("einheit", "gemischt", "ein_grosser"):
        inst = gen(5, "voll", fam, 12)
        q = {tuple(np.round(v, 6)) for v in hose_vertices(inst)}
        e = {tuple(np.round(v, 6)) for v in hose_vertices_enum(5, inst.b)}
        assert q == e, fam


def test_ecken_bei_zwei_und_drei_standorten_von_hand():
    two = Instanz(2, [3, 2], [(0, 1)], [1.0])
    assert sorted(hose_vertices(two).ravel()) == [0.0, 2.0]
    tri = Instanz(3, [1, 1, 1], [(0, 1), (0, 2), (1, 2)], [1.0] * 3)
    V = {tuple(v) for v in hose_vertices(tri)}
    assert V == {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0.5)}


def test_hose_vertex_maximiert_das_gewicht():
    inst = gen(5, "voll", "gemischt", 2)
    w = np.arange(1.0, 11.0)
    d = hose_vertex(inst, w)
    assert hose_ok(inst, d)
    assert float(w @ d) >= max(float(w @ v) for v in hose_vertices(inst)) - 1e-7


# ----------------------------------------------------------------------------- Preis der Unsicherheit
def test_preis_gleich_baum_durch_einzelentwurf_der_mittelmatrix_und_mittel_der_einzelentwuerfe():
    inst = gen(5, "voll", "gemischt", 14)
    T = tree_dp(inst)[0]
    D = ziehe(inst, "S1", 6, SplitMix64(3))
    r = preis_der_unsicherheit(inst, T, D, pair_dist(inst))
    einzel_lp = [design_for_matrices(inst, [d])[0] for d in D]          # zweiter Rechenweg: je Matrix ein Entwurfs-LP
    assert r["mittel_einzel"] == pytest.approx(np.mean(einzel_lp), rel=1e-7)
    assert r["preis"] == pytest.approx(T / np.mean(einzel_lp), rel=1e-7)
    assert r["kosten_mittelmatrix"] == pytest.approx(single_cost(inst, D.mean(axis=0)))
    assert r["kosten_mittelmatrix"] == pytest.approx(r["mittel_einzel"])
    assert r["teuerster"] >= r["mittel_einzel"]


def test_preis_ist_mindestens_eins_weil_der_baum_jede_matrix_aufnimmt():
    for seed in range(5):
        inst = gen(6, "zufall", "gemischt", 30 + seed)
        T = tree_dp(inst)[0]
        for v in ("S1", "S2", "S3"):
            assert preis_der_unsicherheit(inst, T, ziehe(inst, v, 20, SplitMix64(seed)), pair_dist(inst))["preis"] >= 1 - 1e-9


def test_gegenlage_satz_baum_gleich_summe_b_i_mal_abstand():
    """Satz: ist b_v ≥ Summe der übrigen, kostet der Baum Σ b_i · Abstand(v, i) (untere Schranke: die Matrix d_vi = b_i ist zulässig)."""
    for seed in range(10):
        for g in ("voll", "zufall"):
            inst = gen(7, g, "ein_grosser", 50 + seed)
            v = b_dominiert(inst)
            D = apsp(inst.n, inst.edges, inst.c)
            assert tree_dp(inst)[0] == pytest.approx(sum(int(inst.b[i]) * D[v, i] for i in range(inst.n) if i != v), rel=1e-9)
