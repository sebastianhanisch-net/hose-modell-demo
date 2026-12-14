"""Permalink (Begrenzen), Voreinstellungen und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler stehen hier in SETTING_SPECS (auch die in den Reitern der Hauptfläche): Eine Änderung irgendeines Reglers hebt die Markierung der Voreinstellung auf,
und `apply_preset` setzt jeden Regler."""

import random
from dataclasses import dataclass

import streamlit as st

import hos_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


SETTING_SPECS = {
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "graph_select": SettingSpec("g", str, C.DEFAULT_GRAPH, options=C.GRAPHEN),
    "bfam_select": SettingSpec("b", str, C.DEFAULT_BFAM, options=C.BFAMILIEN),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "dist1_select": SettingSpec("d1", str, "S1", options=C.VERTEILUNGEN),
    "nmat_slider": SettingSpec("nm", int, C.DEFAULT_N_MATRIZEN, C.N_MATRIZEN_MIN, C.N_MATRIZEN_MAX),
    "cut_slider": SettingSpec("cut", int, C.DEFAULT_CUT, C.CUT_MIN, C.CUT_MAX),
    "k_slider": SettingSpec("k", int, C.DEFAULT_K, C.K_MIN, C.K_MAX),
    "variante_select": SettingSpec("var", str, "szenarien", options=C.VARIANTEN),
    "dist2_select": SettingSpec("d2", str, "S1", options=C.VERTEILUNGEN),
    "ring_slider": SettingSpec("ring", int, C.DEFAULT_RING, C.RING_MIN, C.RING_MAX),
}
PRESET_KEYS = {"n": "n_slider", "graph": "graph_select", "bfam": "bfam_select", "seed": "seed_input", "dist1": "dist1_select", "nmat": "nmat_slider",
               "cut": "cut_slider", "k": "k_slider", "variante": "variante_select", "dist2": "dist2_select", "ring": "ring_slider"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt (Auswahlfelder nur mit gültigem Wert)."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.options is not None:
                if value not in spec.options:
                    continue
            else:
                if spec.lo is not None:
                    value = max(spec.lo, value)
                if spec.hi is not None:
                    value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`).
    Sonst bliebe der alte Reglerwert stehen, und Markierung und angezeigter Fall stimmten nicht überein."""
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name].get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_UI_MAX)
