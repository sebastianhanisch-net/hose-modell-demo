"""Randfälle der Auswertung an den Reglergrenzen: kleinstes und größtes n, K = 1, kürzeste Ziehung, Ring an den Grenzen, Netz ohne Wirkung der Wegwahl."""

import pytest

import hos_constants as C
import hos_evaluation as ev


def test_kleinstes_n_alle_experimente_rechnen():
    s = ev.Settings(n=C.N_MIN, graph="voll", bfam="einheit", seed=3, dist1="S3", nmat=C.N_MATRIZEN_MIN)
    b = ev.analyse_baum(s)
    assert b.n_viol == 0 and not b.probleme and len(b.kanten) == 2
    a = ev.analyse_leiter(s)
    assert a.frei_exakt and a.CL <= a.FREI + 1e-9 and a.FREI <= a.T + 1e-9
    z = ev.analyse_szenarien(s)
    assert z is not None and 0 <= z.deck_ecken <= 1
    p = ev.analyse_preis(s)
    assert all(v >= 1 - 1e-9 for v in p.preise.values())


def test_groesstes_n_rechnet_baum_und_preis_aber_keine_lps_live():
    s = ev.Settings(n=C.N_MAX, graph="zufall", bfam="gemischt", seed=5, nmat=C.N_MATRIZEN_MIN)
    b = ev.analyse_baum(s)
    assert b.n_viol == 0 and not b.probleme and len(b.kanten) == C.N_MAX - 1
    a = ev.analyse_leiter(s)
    assert a.FREI is None and a.M is None and "nicht live" in a.grund
    assert ev.analyse_szenarien(s) is None
    p = ev.analyse_preis(s)
    assert set(p.preise) == set(C.VERTEILUNGEN) and all(v >= 1 - 1e-9 for v in p.preise.values())


def test_n_gleich_sieben_gibt_untergrenze_und_keine_exakt_meldung():
    s = ev.Settings(n=7, graph="voll", bfam="gemischt", seed=2)
    a = ev.analyse_leiter(s)
    assert not a.frei_exakt and a.CL <= a.FREI + 1e-9 and a.FREI <= a.T + 1e-9
    kind, text = ev.verdict_leiter(a.T, a.M, a.CL, a.FREI, a.frei_exakt)
    assert "mindestens" in text or "auch gleich dem Baum" in text


def test_k_gleich_eins_und_k_maximal():
    for k in (C.K_MIN, C.K_MAX):
        for var in C.VARIANTEN:
            z = ev.analyse_szenarien(ev.Settings(n=5, seed=4, k=k, variante=var))
            assert 0.0 <= z.deck_ecken <= 1.0 and 0.0 <= z.deck_ziehung <= 1.0 and z.ratio > 0
            kind, text = ev.verdict_szenarien(k, var, z.ratio, z.deck_ecken, z.deck_ziehung, z.lam_ecken, z.n_test, None)
            assert kind in ("success", "warning") and text


def test_mit_schnitten_kostet_mindestens_so_viel_wie_ohne():
    a = ev.analyse_szenarien(ev.Settings(n=6, seed=9, k=4, variante="szenarien"))
    b = ev.analyse_szenarien(ev.Settings(n=6, seed=9, k=4, variante="mit_schnitten"))
    assert b.kosten >= a.kosten - 1e-9                      # mehr Bedingungen können den Entwurf nur verteuern


def test_s3_wird_auf_500_matrizen_begrenzt():
    b = ev.analyse_baum(ev.Settings(n=5, seed=1, dist1="S3", nmat=C.N_MATRIZEN_MAX))
    assert b.nmat == 500
    assert ev.analyse_baum(ev.Settings(n=5, seed=1, dist1="S1", nmat=C.N_MATRIZEN_MAX)).nmat == C.N_MATRIZEN_MAX


@pytest.mark.parametrize("n", range(C.RING_MIN, C.RING_MAX + 1))
def test_ring_an_den_reglergrenzen(n):
    r = ev.analyse_ring(n)
    assert r.CL <= r.FREI + 1e-9 <= r.M + 2e-9 and r.M <= r.T + 1e-9
    assert (r.pentagramm is not None) == (n == 5)


def test_baum_gleich_frei_ohne_wirkung_zeigt_keine_ersparnis():
    s = ev.Settings(n=6, graph="voll", bfam="ein_grosser", seed=11)
    a = ev.analyse_leiter(s)
    kind, text = ev.verdict_leiter(a.T, a.M, a.CL, a.FREI, a.frei_exakt)
    assert kind == "success" and "Baum = frei" in text


def test_gleicher_zufalls_seed_gibt_gleiche_analyse():
    s = ev.Settings(n=5, seed=77, nmat=100)
    a, b = ev.analyse_baum(s), ev.analyse_baum(s)
    assert a.kosten == b.kosten and list(a.max_last) == list(b.max_last)
    assert ev.analyse_preis(s).preise == ev.analyse_preis(s).preise


def test_alle_b_familien_und_graphen_haben_ein_label():
    assert set(C.GRAPH_LABEL) == set(C.GRAPHEN) and set(C.BFAM_LABEL) == set(C.BFAMILIEN)
    assert set(C.VERT_LABEL) == set(C.VERTEILUNGEN) == set(C.VERT_KURZ) and set(C.VARIANTE_LABEL) == set(C.VARIANTEN)
