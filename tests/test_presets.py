"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, und jedes Preset zeigt, was sein Name und seine Hilfe sagen (an der Rechnung)."""

import pytest

import hos_constants as C
import hos_evaluation as ev
import hos_presets as P
from hos_baum import tree_dp
from hos_instanzen import b_dominiert
from hos_lp import free_exact


def _settings(name):
    return ev.Settings(**C.PRESETS[name])


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_control_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.options is not None:
                assert preset[key] in spec.options, (name, key)
            else:
                assert spec.lo <= preset[key] <= spec.hi, (name, key)
        assert preset["seed"] <= C.SEED_UI_MAX      # Oberflächen-Zufalls-Seeds bleiben unter 9000 (Rollen der Zufalls-Seeds)


def test_default_preset_equals_the_default_settings():
    assert _settings(next(iter(C.PRESETS))) == ev.Settings()


def test_setting_specs_cover_every_preset_key_and_every_control_default():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    for state_key, spec in P.SETTING_SPECS.items():
        if spec.options is not None:
            assert spec.default in spec.options
        else:
            assert spec.lo <= spec.default <= spec.hi


def test_preset_seed_ranges_do_not_collide_with_the_measuring_seeds():
    assert C.SEED_UI_MAX < C.SEED_ABSTIMM <= min(C.SEED_MESS.values())
    assert all(p["seed"] <= C.SEED_UI_MAX for p in C.PRESETS.values())


# ------------------------------------------------------------------ jedes Preset zeigt, was sein Name sagt
def test_preset_zufaellige_standorte_zeigt_freie_wegwahl_billiger_als_baum():
    s = _settings("Zufällige Standorte (Voreinstellung)")
    inst = ev.instanz_von(s.n, s.graph, s.bfam, s.seed)
    ex = free_exact(inst, s.seed + C.OFFSET_POOL)              # ohne Zeitgrenze: kein Test hängt an der Wanduhr
    assert ex["exakt"] and ex["cost"] < tree_dp(inst)[0] * (1 - 1e-4)   # die Hilfe sagt: freie Wegwahl billiger (der Zufalls-Seed ist dafür gesucht, README: Suche)


def test_preset_ring_c5_zeigt_die_handwerte():
    s = _settings("Ring C5 (Handbeispiel)")
    a = ev.analyse_leiter(s)
    assert (s.n, s.graph, s.bfam) == (5, "ring", "einheit")
    assert a.T == pytest.approx(6.0) and a.FREI == pytest.approx(5.0) and a.frei_exakt


def test_preset_ein_grosser_standort_zeigt_baum_gleich_frei():
    s = _settings("Ein großer Standort")
    a = ev.analyse_leiter(s)
    assert a.frei_exakt and a.FREI == pytest.approx(a.T, rel=1e-7)
    b = ev.analyse_baum(s)
    assert b_dominiert(b.inst) is not None and b.gleich_schranke


def test_preset_falle_mittelmatrix_ist_billig_und_deckt_wenig():
    s = _settings("Falle: Mittelmatrix (K = 16)")
    a = ev.analyse_szenarien(s)
    assert s.variante == "mittelmatrix" and s.k == 16
    assert a.ratio < 0.8                                      # billig (Anteil der Baumkosten)
    assert a.deck_ecken <= 0.1                                # deckt fast keine frische Ecke (Hilfetext: „fast keine“)


def test_alle_vier_presets_haben_unterschiedliche_einstellungen():
    assert len({tuple(sorted(p.items())) for p in C.PRESETS.values()}) == len(C.PRESETS)


def test_baum_im_preset_ist_der_baum_der_dp():
    for name in C.PRESETS:
        s = _settings(name)
        b = ev.analyse_baum(s)
        assert b.kosten == pytest.approx(tree_dp(b.inst)[0]) and not b.probleme
