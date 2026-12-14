"""Orakel-Test hose-modell-demo / hose_modell (ORACLE-PLAYBOOK): jede Zielgröße der Demo wird mit einem ANDEREN Rechenweg neu bestimmt.

* Baum (Teilmengen-Programmierung)      gegen  Aufzählung aller n^(n−2) Bäume (Prüfer-Folgen) mit der Last min(b(A), b(B)) je Kante,
* Last min(b(A), b(B))                  gegen  Aufzählung aller zulässigen GANZZAHLIGEN Matrizen (Handbeispiel, 131 Matrizen),
* Ecken der Hose-Menge (Qhull)          gegen  Aufzählung aller Basislösungen (hos_pruefer.hose_vertices_enum),
* Aufnahme einer Matrix (Streckenfluss) gegen  Wegformulierung (ein Variable je einfachem Weg, hos_pruefer.covers_by_paths),
* freier Entwurf (alle Ecken)           gegen  Wegformulierung an jeder Ecke und Minimalität (jede Kapazität einzeln gekürzt verletzt eine Ecke),
* Zielwert jedes Entwurfs               gegen  Neuberechnung aus den Kapazitäten (Summe c · u),
* Gegenlage-Satz                         gegen  den LP-Wert (Baum = frei = Σ b_i · Abstand).
Die Handrechnungen (Ring C5: 6 / 6 / 5 / 5 und K4: 9 / 8 / 7,5) stehen in test_lp.py und test_baum.py."""

import numpy as np
import pytest

from hos_baum import tree_dp
from hos_instanzen import apsp, b_dominiert, gen
from hos_lp import carries, free_exact, neu_kosten
from hos_matrizen import hose_vertices
from hos_pruefer import covers_by_paths, hose_vertices_enum, tree_enum


@pytest.mark.parametrize("fam", [("voll", "gemischt"), ("zufall", "einheit"), ("voll", "ein_grosser")])
def test_baum_gegen_aufzaehlung_aller_baeume(fam):
    for seed in range(3):
        inst = gen(6, fam[0], fam[1], 100 + seed)
        assert tree_dp(inst)[0] == pytest.approx(tree_enum(inst), rel=1e-9)


def test_ecken_gegen_aufzaehlung_der_basisloesungen():
    inst = gen(5, "voll", "gemischt", 33)
    assert {tuple(np.round(v, 6)) for v in hose_vertices(inst)} == {tuple(np.round(v, 6)) for v in hose_vertices_enum(5, inst.b)}


@pytest.mark.parametrize("seed", range(3))
def test_freier_entwurf_ist_zulaessig_nach_der_wegformulierung_und_minimal(seed):
    inst = gen(5, ("voll", "zufall", "voll")[seed], ("gemischt", "einheit", "ein_grosser")[seed], 200 + seed)
    ex = free_exact(inst, seed)
    assert ex["exakt"] and ex["cost"] == pytest.approx(neu_kosten(inst, ex["u"]), rel=1e-9)
    ecken = [v for v in hose_vertices(inst) if v.sum() > 1e-9]
    assert all(covers_by_paths(inst, ex["u"], v) for v in ecken)              # alle Ecken aufgenommen, zweite Formulierung
    # Minimalität: Kapazitäten insgesamt um 0,5 % gekürzt: mindestens eine Ecke fließt nicht mehr (wäre das Optimum um mehr als 0,5 % zu hoch, fände sich hier eine Kürzung)
    gekuerzt = ex["u"] * 0.995
    assert not all(carries(inst, gekuerzt, v) for v in ecken)


def test_gegenlage_satz_gegen_lp_wert():
    for seed in range(4):
        inst = gen(6, "voll", "ein_grosser", 300 + seed)
        v = b_dominiert(inst)
        D = apsp(inst.n, inst.edges, inst.c)
        schranke = sum(int(inst.b[i]) * D[v, i] for i in range(inst.n) if i != v)
        assert tree_dp(inst)[0] == pytest.approx(schranke, rel=1e-9)
        assert free_exact(inst, seed)["cost"] == pytest.approx(schranke, rel=1e-7)
