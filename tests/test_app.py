"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_default_shows_result_key_questions_and_five_experiment_tabs_without_error_boxes():
    at = _fresh_app()
    assert not at.error, [e.value for e in at.error]
    assert len(at.tabs) == 5
    assert [m.label for m in at.metric][:2] == ["Baum (ein Weg je Paar)", "Freie Wegwahl (exakt)"]
    assert any("Ersparnis = 1 − frei ÷ Baum" in m.label for m in at.metric)


def test_each_preset_runs_without_error_boxes():
    import hos_constants as C

    for name in C.PRESETS:
        at = _fresh_app()
        at.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
        assert not at.exception, (name, [str(e) for e in at.exception])
        assert not at.error, (name, [e.value for e in at.error])


def test_selectboxes_every_option_does_not_raise():
    import hos_presets as P

    for key, spec in P.SETTING_SPECS.items():
        for option in spec.options or ():
            at = _fresh_app()
            at.selectbox(key=key).set_value(option).run(timeout=TIMEOUT)
            assert not at.exception, (key, option, [str(e) for e in at.exception])
            assert not at.error, (key, option, [e.value for e in at.error])


def test_formeln_je_display_gleichung_ein_eigener_dollar_block_und_klammern_stimmen():
    import hos_texte as X

    at = _fresh_app()
    bloecke = [m.value for m in at.markdown if m.value.startswith("$$\n")]
    assert len(bloecke) == len(X.MATHE_BLOECKE) >= 8
    for b in bloecke:
        assert b.count("$$") == 2 and b.count("{") == b.count("}") and b.count(r"\left") == b.count(r"\right")
    titel = [e.label for e in at.expander]
    assert "💬 In einfachen Worten" in titel and "📐 Mathematische Formulierung" in titel
    assert not any("[app.py](app.py)" in m.value for m in at.markdown)
