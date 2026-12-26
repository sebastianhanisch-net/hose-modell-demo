"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier, jeder Zweig, auch Ränder und der Fall ohne Wirkung."""

import pytest

import hos_evaluation as ev


# ------------------------------------------------------------------ Format
def test_zahlen_mit_dezimalkomma():
    assert ev.fmt(1.2345) == "1,23" and ev.fmt(7.0, 1) == "7,0" and ev.fmt(-0.5, 1) == "-0,5"
    assert ev.pct(0.1667) == "16,7 %" and ev.pct(0.0, 1) == "0,0 %" and ev.pct(1.0) == "100,0 %"


# ------------------------------------------------------------------ Gegenprobe
def test_gegenprobe_ohne_verletzung_ist_erfolg_und_nennt_die_zaehler():
    kind, text = ev.verdict_gegenprobe(400, 0, 3, 5)
    assert kind == "success" and "Von 400 gezogenen Matrizen verletzte keine" in text and "bei 3 von 5 Baumkanten" in text
    assert "nie ausgereizt" in text


def test_gegenprobe_alle_kanten_erreicht_hat_keinen_zusatz():
    kind, text = ev.verdict_gegenprobe(400, 0, 5, 5)
    assert kind == "success" and "nie ausgereizt" not in text


def test_gegenprobe_mit_verletzung_ist_fehler():
    kind, text = ev.verdict_gegenprobe(100, 1, 5, 5)
    assert kind == "error" and "1 von 100" in text


# ------------------------------------------------------------------ Kürzen
def test_kuerzen_nennt_faktor_und_zaehler():
    kind, text = ev.verdict_kuerzen(10, 5, 5, 1 / 0.9)
    assert kind == "info" and "um 10 %" in text and "111,1 %" in text and "5 von 5 Baumkanten" in text


def test_kuerzen_ohne_kanten():
    assert ev.verdict_kuerzen(10, 0, 0, 1.0)[0] == "info"


# ------------------------------------------------------------------ Satz zur Gegenlage
def test_satz_ohne_dominanten_standort():
    kind, text = ev.verdict_satz(None, 0, 0, None, 10.0, None, None, None)
    assert kind == "info" and "greift hier nicht" in text


def test_satz_mit_stern():
    kind, text = ev.verdict_satz(0, 5, 5, 20.0, 20.0, True, True, True)
    assert kind == "success" and "Standort 1 darf 5 aufnehmen, alle übrigen zusammen 5" in text and "20,00" in text and "und sogar ein Stern" in text
    assert "kein Kürzeste-Wege-Baum" not in text


def test_satz_kuerzeste_wege_baum_ohne_stern_im_zufallsnetz():
    kind, text = ev.verdict_satz(2, 4, 4, 30.0, 30.0, True, True, False)
    assert kind == "success" and ", aber kein Stern" in text and "Standort 3" in text


def test_satz_abweichung_ist_fehler():
    kind, text = ev.verdict_satz(0, 5, 5, 20.0, 21.0, False, True, True)
    assert kind == "error" and "21,00" in text and "20,00" in text


# ------------------------------------------------------------------ Leiter
def test_leiter_exakt_baum_gleich_frei():
    kind, text = ev.verdict_leiter(10.0, 10.0, 10.0, 10.0, True)
    assert kind == "success" and "spart die freie Wegwahl nichts gegenüber dem Baum (Baum = frei)" in text and "Ersparnis" not in text


def test_leiter_exakt_frei_billiger_nennt_ersparnis_und_aufschlag_mit_bezug():
    kind, text = ev.verdict_leiter(6.0, 6.0, 5.0, 5.0, True)
    assert kind == "info" and "Ersparnis = 1 − frei ÷ Baum = 16,7 %" in text and "um 20,0 % teurer (Aufschlag = Baum ÷ frei − 1)" in text


def test_leiter_untergrenze_nennt_hoechstens_und_nicht_exakt():
    kind, text = ev.verdict_leiter(6.0, 6.0, 5.0, 5.0, False)
    assert kind == "info" and "mindestens 5,00" in text and "höchstens 16,7 %" in text and "höchstens 20,0 %" in text and "nicht exakt" in text


def test_leiter_untergrenze_gleich_baum_schliesst_exakt_gleich():
    kind, text = ev.verdict_leiter(10.0, 10.0, 10.0, 10.0, False)
    assert "auch gleich dem Baum" in text and "Ersparnis" not in text


def test_leiter_mehrweg_billiger_als_baum_ist_warnung_und_keine_eigene_messung():
    kind, text = ev.verdict_leiter(10.0, 9.0, 8.0, 8.5, True)
    assert kind == "warning" and "Auffällig" in text and "Gegenbeispiel zur Zählung dieser Demo" in text and "Goyal, Olver und Shepherd 2013" in text and "Lesestufe" not in text


def test_leiter_mehrweg_zwischen_baum_und_frei():
    kind, text = ev.verdict_leiter(10.0, 9.99, 8.0, 8.0, True)
    assert kind == "warning"       # unterhalb der Toleranz 1e-6 relativ zählt als billiger
    kind, text = ev.verdict_leiter(10.0, 10.0 - 1e-9, 8.0, 8.0, True)
    assert "Mehrweg" in text and "kosten gleich" in text


# ------------------------------------------------------------------ Szenarien
def test_szenarien_alle_ecken_gedeckt_ist_erfolg_mit_vorbehalt():
    kind, text = ev.verdict_szenarien(16, "szenarien", 0.97, 1.0, 1.0, 1.02, 40, None)
    assert kind == "success" and "alle 40 frischen Hose-Ecken" in text and "beweist nicht" in text and "97,0 % des Baums" in text
    assert "kein Gewinn" not in text


def test_szenarien_wenig_deckung_billiger_ist_kein_gewinn():
    kind, text = ev.verdict_szenarien(4, "szenarien", 0.80, 0.50, 0.50, 0.40, 40, None)
    assert kind == "warning" and "nur 50,0 % der 40" in text and "λ = 0,40" in text and "kein Gewinn, sondern fehlende Deckung" in text


def test_szenarien_unter_dem_exakten_wert_wird_gesagt():
    kind, text = ev.verdict_szenarien(4, "szenarien", 0.80, 0.50, 0.50, 0.40, 40, 0.93)
    assert "unter dem Wert des exakten freien Entwurfs (93,0 % des Baums)" in text
    kind, text = ev.verdict_szenarien(4, "szenarien", 0.95, 0.50, 0.50, 0.40, 40, 0.93)
    assert "unter dem Wert des exakten" not in text


def _eigene(deck_ecken, deck_ziehung):
    return ev.verdict_szenarien(4, "szenarien", 0.9, deck_ecken, deck_ziehung, 0.4, 40, None)[1]


def test_szenarien_pruefen_an_eigener_verteilung_drei_stufen_nach_oben():
    text = _eigene(0.5, 0.54)
    assert "ändert hier nur um 4,0 Prozentpunkte" in text and "schönt" not in text
    text = _eigene(0.5, 0.65)
    assert "15,0 Prozentpunkte mehr" in text and "schönt hier etwas" in text and "nur um" not in text and "deutlich" not in text
    text = _eigene(0.5, 0.75)
    assert "25,0 Prozentpunkte mehr" in text and "schönt hier deutlich" in text


def test_szenarien_pruefen_an_eigener_verteilung_negativer_unterschied_ist_strenger():
    # Messzeile aus hos_frozen.json (regler_k): K = 1, zufall, gemischt, n = 6, Zufalls-Seed 400108: Ecken 0,275, Ziehungen 0,075
    kind, text = ev.verdict_szenarien(1, "szenarien", 0.891, 0.275, 0.075, 0.1, 40, None)
    assert "waren es 7,5 %" in text and "20,0 Prozentpunkte weniger" in text and "war hier deutlich strenger als die an den Ecken" in text
    assert "mehr" not in text and "schönt hier deutlich" not in text and "-20" not in text and "sie schönt hier nicht" in text
    text = _eigene(0.5, 0.35)
    assert "15,0 Prozentpunkte weniger" in text and "war hier etwas strenger" in text and "nur um" not in text and "-15" not in text
    text = _eigene(0.5, 0.46)
    assert "ändert hier nur um 4,0 Prozentpunkte" in text and "weniger" not in text and "-4" not in text


def test_szenarien_pruefen_an_eigener_verteilung_raender_gehoeren_zur_staerkeren_stufe():
    assert "nur um" in _eigene(0.5, 0.54) and "nur um" not in _eigene(0.5, 0.55)         # 0,05
    assert "nur um" not in _eigene(0.55, 0.5) and "etwas strenger" in _eigene(0.55, 0.5)
    assert "etwas" in _eigene(0.5, 0.69) and "deutlich" not in _eigene(0.5, 0.69)
    assert "schönt hier deutlich" in _eigene(0.5, 0.7) and "deutlich strenger" in _eigene(0.7, 0.5)        # 0,2
    assert "etwas strenger" in _eigene(0.69, 0.5)
    text = _eigene(0.5, 0.5)
    assert "ändert hier nur um 0,0 Prozentpunkte" in text and "schönt hier" not in text and "strenger" not in text
    text = _eigene(0.25, 0.2)         # 0,25 − 0,2 = 0,04999…: Gleitkomma-Rand, gehört trotzdem zu „etwas strenger“
    assert "etwas strenger" in text


def test_szenarien_namen_der_varianten():
    for var, teil in (("szenarien", "gezogene Szenarien"), ("mit_schnitten", "plus Schnittbedingungen"), ("mittelmatrix", "Mittelmatrix von 5 Szenarien")):
        assert teil in ev.verdict_szenarien(5, var, 1.0, 1.0, 1.0, 1.0, 40, None)[1]


def test_szenarien_kosten_ueber_baum_ohne_gewinnsatz():
    _, text = ev.verdict_szenarien(5, "mit_schnitten", 1.02, 0.9, 0.9, 0.8, 40, None)
    assert "kein Gewinn" not in text


# ------------------------------------------------------------------ Preis
def test_preis_haengt_an_verteilung_ab_spanne_ueber_0_05():
    kind, text = ev.verdict_preis({"S1": 1.30, "S2": 1.50, "S3": 1.40}, 100.0)
    assert kind == "warning" and "S1 1,30, S2 1,50, S3 1,40" in text and "Spanne 0,20" in text and "keine Aussage" in text


def test_preis_gleich_in_dieser_einstellung_sagt_nicht_allgemein():
    kind, text = ev.verdict_preis({"S1": 1.30, "S2": 1.31, "S3": 1.33}, 100.0)
    assert kind == "info" and "höchstens 0,03" in text and "nicht allgemein" in text


def test_preis_rand_bei_0_05():
    assert ev.verdict_preis({"S1": 1.30, "S2": 1.349, "S3": 1.30}, 1.0)[0] == "info"
    assert ev.verdict_preis({"S1": 1.30, "S2": 1.351, "S3": 1.30}, 1.0)[0] == "warning"


# ------------------------------------------------------------------ Ring
def test_ring_gleich_und_ersparnis():
    kind, text = ev.verdict_ring(4, 4.0, 4.0)
    assert kind == "info" and "kosten gleich (4,0)" in text and "kein Satz" in text
    kind, text = ev.verdict_ring(5, 6.0, 5.0)
    assert kind == "success" and "16,7 %" in text and "20,0 %" in text and "Baum 6,0, freie Wegwahl 5,0" in text and "kein Satz" in text


# ------------------------------------------------------------------ Validierung des Baums
def test_validiere_baum_findet_falsche_kapazitaet_und_kosten(ring5):
    import numpy as np

    from hos_baum import tree_dp
    kosten, kanten, u = tree_dp(ring5)
    assert ev.validiere_baum(ring5, kanten, u, kosten) == []
    u2 = u.copy()
    u2[kanten[0]] += 1.0
    assert ev.validiere_baum(ring5, kanten, u2, kosten)
    assert ev.validiere_baum(ring5, kanten, u, kosten + 1.0)
    assert ev.validiere_baum(ring5, [kanten[0]], u, kosten)               # zu wenige Kanten: kein Spannbaum
    assert isinstance(u, np.ndarray)


@pytest.mark.parametrize("n", [3, 6])
def test_settings_standard_ist_gueltig(n):
    s = ev.Settings(n=n)
    assert s.graph in ("voll", "zufall", "ring") and s.k >= 1
