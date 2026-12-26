# Unbekannter Verkehr: das Hose-Modell – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-hose-modell-demo.streamlit.app/)**

Fall-Demo für die Website „Sebastian Hanisch – Operations Research und Machine Learning“ (`demos.html`). Ein Netz aus n erfundenen Standorten soll Verkehr aufnehmen, von dem man nur je Standort eine **Obergrenze** kennt
(**Hose-Modell**, englisch hose model; Standortzahl bis 10 für Baum und Preis, exakt gerechnet live bis 6 (in den eingefrorenen Messreihen bis 7), Untergrenzen bis 8). Fünf Experimente: ein **Baum** als Entwurf und seine Gegenprobe, der Entwurf für gezogene **Szenarien** statt der ganzen Menge,
die **Wegwahl-Leiter** (Baum, feste aufgeteilte Anteile, freie Wegwahl), der **Preis der Unsicherheit** und ein Ring als Lehrfall. Repo: `github.com/sebastianhanisch-net/hose-modell-demo`.

## Warum dieses Problem

Wer ein Netz baut, kennt den Verkehr zwischen den Standorten nicht. Oft kennt man nur, wie viel jeder Standort höchstens sendet und empfängt. Die Kernfrage: **Reicht dafür ein einfacher Baum, und was spart eine Wegwahl, die je Verkehrsmatrix wechseln darf?**
Gemessen wird an erfundenen Netzen; nichts davon stammt aus einer konkreten Arbeit.

## Befunde und Korrekturen

Alle Zahlen dieses Abschnitts sind in dieser Demo neu gemessen (eigene Module, eigener Zufallsgenerator SplitMix64, Zufalls-Seeds ab 100 000). Sie weichen von den Erwartungen der Vorplanung teils ab; das steht hier, nicht in der Tabelle versteckt.

* **Die freie Wegwahl spart bei n = 5 mehr als erwartet, bei n = 6 so viel wie erwartet; über alle drei Familien von Obergrenzen gemittelt bleibt es wenig.** Erwartet waren 0,9 bis 1,8 % Ersparnis; gemessen (exakt, alle Ecken der Hose-Menge) sind es bei n = 5 2,2 % (über der Erwartung) und bei n = 6 1,3 % (innerhalb). Der größte Einzelwert bei n = 6 liegt bei 14,6 % statt bei 7,8 %. Die Aussage „im Mittel klein“ hält über alle drei Familien gemittelt (unter 2,5 %); ohne die Familie „ein großer Standort“ (dort ist die Ersparnis nach dem Satz unten 0) sind es 1,9 bis 3,3 %, und die Einzelfälle streuen stark (bis 14,6 %).
* **Die Schwelle b_v = 3 (n = 5, übrige Obergrenzen 1) bringt den Effekt nur teilweise zurück:** der Baum ist in 8 von 24 Netzen teurer als die freie Wegwahl, nicht in der Hälfte oder mehr. Mit 24 Netzen ist die Zahl nur grob bestimmt (95-%-Bereich etwa 18 bis 53 %). Die Vorplanung hatte 16 von 24 übernommen (andere Netze derselben Art); das ist hier nicht bestätigt.
* **Die Vermutung „Prüfen an der eigenen Verteilung schönt nicht“ ist nur für S1-Szenarien gemessen (Unterschied im Mittel höchstens 8,2 Prozentpunkte, also „schönt kaum“); für S2-Szenarien (K = 4 und 16) ist sie widerlegt, für S3-Szenarien nicht gemessen.** Bei Szenarien aus S2 und K = 16 deckt der Entwurf 0,1 % (vollständiger Graph) bzw. 5,6 % (Zufallsnetz) der frischen Ecken, aber 52,7 % bzw. 71,7 % frischer Ziehungen aus derselben Verteilung. Wer an der eigenen Verteilung prüft, sieht dort ein viel besseres Ergebnis als an den Ecken. Die „Ecken“ sind je 40 Ecken zu Zufallsgewichten (Verteilung S3), keine gleichverteilte Stichprobe aller Ecken.
* **Mehrweg gegen Baum:** in 794 von 794 Netzen kostet der beste Entwurf mit festen Anteilen gleich viel wie der Baum (Vorplanung: 530 von 530, andere Netze). Das ist eine Zählung; wir haben in diesen Netzen kein Gegenbeispiel gefunden. Allgemein gilt die Gleichheit nicht: Goyal, Olver und Shepherd (2013, Abschnitt 3) geben Netze an, in denen feste Anteile billiger sind als jeder Baum.
* **Weitere Verschiebungen:** Stern im Zufallsnetz bei Gegenlage in 2 statt 1 von 80; Deckung bei K = 4 53,5 % und 79,8 % (Vorplanung 58 bis 72 %), bei K = 16 98,5 % und 98,7 % (95,5 bis 99,6 %); die Mittelmatrix wurde zusätzlich für K = 2, 4, 8 gemessen; Rechenzeiten des exakten freien Entwurfs bei n = 6 bis 7,8 s (Vorplanung 3,6 s), die Zeitgrenze der App ist deshalb 10 s (Vorplanung 20 s, Auftrag: höchstens 10 s je Klick).

## Modell

* **Hose-Menge:** je Standort v eine Obergrenze b_v (ganzzahlig). Zulässig ist jede **symmetrische** Matrix d_ij = d_ji ≥ 0, in der für jeden Standort die Summe seiner Verkehre höchstens b_v beträgt.
* **Entwurf:** Kapazitäten u_e ≥ 0 auf den möglichen Strecken, Kosten c_e je Einheit (hier die Länge der Strecke), der Entwurf muss **jede** zulässige Matrix aufnehmen.
* **Baum:** ein Spannbaum im vorhandenen Graphen; Kante e bekommt min(b(A), b(B)) (A, B die beiden Seiten nach Entfernen von e). Der billigste Baum kommt aus einer Teilmengen-Programmierung (Aufwand O(n · 3^n)).
* **Wegwahl:** *fest* (ein Weg je Paar, Baum) oder mit festen aufgeteilten Anteilen (*Mehrweg*), oder *frei* (der Weg wechselt je Matrix). Ordnung (bewiesen, nicht nur gemessen): Schnitt-LP ≤ frei ≤ Mehrweg ≤ Baum, denn jeder Baum ist ein Mehrweg-Entwurf, jeder Mehrweg-Entwurf nimmt jede zulässige Matrix auf, ist also auch frei zulässig, und die Schnittbedingung gilt für jeden Entwurf (Schnitt-LP: nur die Schnittbedingungen, eine Untergrenze jedes Entwurfs). Zusätzlich gemessen: die Ordnung gilt in allen 264 Netzen mit exaktem freiem Entwurf (`test_freie_wegwahl_ordnung_in_allen_264_netzen`). Dass Mehrweg nie unter dem Baum liegt, ist dagegen nur gezählt (794 Netze).
* **Preis der Unsicherheit** = Baum ÷ Mittel der Einzelentwürfe (je Matrix ein Entwurf nur für sie, Kosten Σ d · Abstand; Abstand = kürzester Weg zwischen den beiden Standorten, gemessen in den Kosten je Einheit); gleich Baum ÷ Entwurf für die Mittelmatrix, weil die Kosten linear in d sind.
* **Bezugsgrößen** (immer mit Namen): Ersparnis = 1 − frei ÷ Baum, Aufschlag = Baum ÷ frei − 1; Alt ist der Baum, Neu der freie Entwurf.
* Formeln, Lesehilfe und Symbole (auch π, F, H, g, δ, der Basisfall F({r}, r) = 0 und π ≥ 0 beim Mehrweg): Expander „📐 Mathematische Formulierung“ in der App.

## Methodik

| Größe | Verfahren | Kontrolle durch einen anderen Rechenweg |
|---|---|---|
| billigster Baum | Teilmengen-Programmierung | Aufzählung aller Bäume (Prüfer-Folgen), n ≤ 7 |
| Last einer Baumkante | min(b(A), b(B)) | LP-Maximum über die Hose-Menge; Aufzählung aller 131 ganzzahligen Matrizen eines Fünf-Standorte-Beispiels |
| Ecken der Hose-Menge | Qhull (scipy), n ≤ 6 live | Aufzählung aller Basislösungen (n = 5) |
| Aufnehmen einer Matrix | Streckenfluss, Lineares Programm (HiGHS über scipy) | Wegformulierung (eine Variable je einfachem Weg) |
| freie Wegwahl | exakt: Entwurf für einige Ecken, alle Ecken prüfen, verletzte Ecken hinzunehmen; sonst Pool aus gezogenen Matrizen plus Schnittbedingungen (Untergrenze) | Wegformulierung an jeder Ecke; Kürzen der Kapazitäten verletzt eine Ecke |
| Mehrweg | Lineares Programm mit Einheitsfluss je Paar, innere Maximierung dualisiert | Maximum der Last über alle Ecken (n = 5) |
| Zielwerte | Summe aus Kosten mal Kapazität, aus den Kapazitäten neu berechnet | – |

Zufall: SplitMix64 (`hos_rng.py`, Kopie der Vorlage mit Kopier-Test); Zufalls-Seeds 0 bis 8 999 für Oberfläche und Voreinstellungen, 9 000 bis 99 999 zum Abstimmen, ab 100 000 für die eingefrorenen Messreihen (Ausnahme: der Voreinstellungstest benutzt die Oberflächen-Seeds 1 bis 100).
Die Messreihen stehen in `hos_frozen.json` und werden von `tools/hos_make_tables.py` erzeugt (`--check` rechnet Stichproben neu und vergleicht). Entscheidungskriterien der Messläufe stehen im Kopf dieses Skripts; die Messung mit S2-Szenarien kam später hinzu und ist von diesen Kriterien nicht erfasst.

## Befunde (gemessen, keine Behauptungen)

Zähleinheit: Netze (Instanzen); ± Standardfehler des Mittels. Die „Test“-Spalte nennt die Funktion in `tests/test_claims.py` (oder die Datei), die die Zahl aus den Messzeilen oder live neu rechnet.

| Frage | Befund | Test |
|---|---|---|
| Ist die Last einer Baumkante genau min(b(A), b(B))? | Ja: Baum aus der Teilmengen-Programmierung = Aufzählung aller Bäume; Last = LP-Maximum; Aufzählung aller 131 ganzzahligen Matrizen eines Beispiels (b = 2, 1, 3, 1, 2): Lasten 2, 3, 3, 2 | `test_baum.py` |
| Verletzt eine gezogene zulässige Matrix den Baum? | 0 Verletzungen bei 3 600 gezogenen Matrizen (n = 6 und 7, 12 Netze); bei 66 von 66 Baumkanten erreicht die Extremmatrix die Kapazität genau (keine Kante hat Spielraum) | `test_gegenprobe_...` |
| Kostet der beste Entwurf mit festen Anteilen (Mehrweg) weniger als der Baum? | Nein, in 0 von 530 Netzen (n = 6 bis 8) und 0 von 264 Netzen (n = 5 bis 7) | `test_mehrweg_...` |
| Was spart freie Wegwahl (exakt) gegen den Baum? Ersparnis; Aufschlag in Klammern | n = 5: 2,2 ± 0,3 % (2,4 ± 0,4 %), billiger in 47 von 120 Netzen, größte 13,5 % (15,7 %); n = 6: 1,3 ± 0,3 % (1,4 ± 0,3 %), 39 von 120, größte 14,6 % (17,0 %); n = 7: 2,1 ± 0,5 % (2,2 ± 0,6 %), 15 von 24, größte 8,3 % (9,1 %). Ohne die Familie „ein großer Standort“ (Effekt 0): 3,3 % (n = 5, 80 Netze), 1,9 % (n = 6, 80), 3,2 % (n = 7, 16) | `test_freie_wegwahl_...` |
| Voreinstellung n = 6, vollständig, gemischt | exakter freier Entwurf im Mittel 96,8 % des Baums (Aufschlag 3,5 %), billiger in 16 von 20 Netzen | `test_freie_wegwahl_...` |
| Wie weit liegt der Pool (nur Untergrenze der Kosten) vom exakten Wert? | gleich in 141 von 144 Netzen (n = 6, 7), größte relative Lücke 0,17 % | `test_pool_...` |
| Obergrenze der Ersparnis mit dem Pool (alle Netze) | n = 6: 1,0 % (240 Netze), n = 7: 1,3 % (240), n = 8: 1,7 % (50, nur gemischt); ohne „ein großer Standort“ n = 6: 1,4 %, n = 7: 2,0 %; größte 15,9 %, 13,1 %, 7,8 %. Obergrenze je Netz; die Mittelwerte stammen aus einer anderen Stichprobe (Tabelle `leiter`) als die exakten und sind mit diesen nur im Rahmen der Standardfehler vergleichbar | `test_pool_...` |
| Schnitt-LP gegen exakt | gleich in 101 von 120 (n = 5), 108 von 120 (n = 6), 16 von 24 (n = 7) | `test_pool_...` |
| **Satz (bewiesen):** gilt b_v ≥ Summe der übrigen b_i, kostet der Baum Σ b_i · Abstand(v, i), und kein Entwurf ist billiger | gemessen: Baum = Σ in 160 von 160 Netzen, Kürzeste-Wege-Baum um v in 160 von 160, Stern um v in 82 (alle 80 vollständigen, 2 von 80 im Zufallsnetz); freie Wegwahl billiger in 0 von 88 exakt gerechneten | `test_gegenlage_...` |
| Schwelle (n = 5, b = (b_v, 1, 1, 1, 1)) | b_v = 3: Baum teurer in 8 von 24 Netzen (Aufschlag in diesen im Mittel 5,2 %, größter 10,0 %); b_v = 4 und 5: in 0 von 24 und 0 von 24 | `test_schwelle_...` |
| Hängt der Preis der Unsicherheit an der Verteilung? | Ja: Zellenmittel (n = 6 bis 8) S1 1,26 bis 1,56, S2 1,05 bis 1,34, S3 1,26 bis 1,44; in 30 von 36 Zellen (n = 5 bis 10) unterscheiden sich S1 und S2 um mehr als 0,05; „ein großer Standort“: S1 1,42 bis 1,46 gegen S2 1,05 bis 1,06 | `test_preis_...` |
| Wächst der Preis mit n? | S2: von n = 5 auf 9 steigt er in allen 6 Zellen (Graph × b-Familie), um 0,13 bis 0,18 in 4 Zellen und nur um 0,013 bei „ein großer Standort“. S1: kein einheitlicher Verlauf; er steigt in 4 von 6 Zellen um mehr als 0,02, in den beiden Zellen mit b = 1 bleibt er flach (+0,009 und +0,015, im Rahmen des Standardfehlers). Bei b = 1, vollständiger Graph: S1 1,58 / 1,29 / 1,58 / 1,38 / 1,59 / 1,42 für n = 5 bis 10 (gerade n niedrig), S2 1,26 bis 1,42 steigend | `test_preis_...` |
| Regler K (n = 6, gemischt, 25 Netze je Graph, Szenarien aus S1): Deckung frischer Ecken für K = 1, 2, 4, 8, 16 | vollständiger Graph 2,0 / 24,0 / 53,5 / 87,1 / 98,5 %, Zufallsnetz 9,7 / 44,8 / 79,8 / 94,4 / 98,7 % | `test_regler_k_...` |
| Kosten des Szenarien-Entwurfs ÷ Baum für K = 1, 2, 4, 8, 16 | vollständig 71,0 / 84,0 / 94,0 / 96,5 / 97,9 %, Zufallsnetz 73,0 / 86,3 / 94,8 / 97,4 / 98,2 %; der exakte freie Entwurf liegt für dieselben 25 Netze je Graph bei 98,1 % (vollständig) bzw. 98,5 % (Zufallsnetz) des Baums (nachgerechnet mit `free_exact` an diesen Netzen, nicht in `hos_frozen.json`; der Wert 96,8 % der Tabelle oben gehört zu 20 anderen Netzen und ist hier nicht die Vergleichsmarke); ein Entwurf darunter nimmt nicht alle Matrizen auf | `test_regler_k_...` |
| Schönt das Prüfen an der eigenen Verteilung? | S1-Szenarien: Unterschied Ziehungen − Ecken im Mittel höchstens 8,2 Prozentpunkte (K = 4, vollständig). S2-Szenarien: K = 4 Ecken 0,0 % / 1,0 % gegen Ziehungen 5,9 % / 22,2 %; K = 16 Ecken 0,1 % / 5,6 % gegen Ziehungen 52,7 % / 71,7 % | `test_regler_k_...` |
| Falle Mittelmatrix (Entwurf für den Durchschnitt der Szenarien) | K = 16: Kosten 72,0 % / 75,3 % des Baums, Deckung der Ecken 0,0 % / 0,1 %; K = 2 bis 8 höchstens 5,1 % | `test_regler_k_...` |
| Szenarien plus Schnittbedingungen | Kosten 97,9 % / 98,4 % des Baums, Deckung der Ecken 98,5 % / 99,9 %, für jedes K gleich (die Schnittbedingungen bestimmen den Entwurf); also auch damit nicht alles gedeckt | `test_regler_k_...` |
| Ring C_n, alle b = 1, Kosten 1 (Baum ÷ frei) | n = 3: 1,333; 4: 1,000; 5: 1,200; 6: 1,000; 7: 1,143; 8: 1,000 (bei n = 8 ist der freie Wert nur eine Untergrenze; sie ist gleich dem Baum, und weil Untergrenze ≤ frei ≤ Baum gilt, ist der exakte freie Wert dort gleich dem Baum). Beobachtung an sechs Ringen, **kein Satz** | `test_ring_...` |
| Voreinstellungstest (Zufalls-Seeds 1 bis 100, n = 6, vollständig) | gemischt: freie Wegwahl billiger in 76 von 100 Seeds, gleich in 24; „ein großer Standort“: Baum = frei in 100 von 100 (Satz). Der Voreinstellungs-Zufalls-Seed 7 ist unter den 76 ausgewählt, damit die Voreinstellung den Effekt zeigt | `test_voreinstellung_...` |

Zeiten (Messung auf dem Entwicklungsrechner, kein Test darf daran hängen): exakter freier Entwurf bei n = 6 Median 1,1 s, in 87 % der 120 Netze unter 3 s, größter Wert 7,8 s; bei n = 7 Median 5,2 s, größter 59,8 s (deshalb n = 7 nur eingefroren).

## Ehrliche Grenzen

* **Symmetrischer Verkehr**, lineare Kosten, erfundene Netze (Orte auf einem Raster, Kosten = Länge), zwei Graphfamilien in den Messreihen (vollständig, Zufallsnetz: Strecken mit Wahrscheinlichkeit ½, die Ziehung wird wiederholt, bis das Netz zusammenhängt; dazu der Ring als Lehrfall), drei Familien von Obergrenzen. Andere Kosten oder andere Netze sind nicht gemessen.
* Mit **einem Weg je Paar** ist unter den billigsten Entwürfen immer ein Baum (Goyal, Olver, Shepherd 2013, Theorem 1.1). Mit **festen aufgeteilten Anteilen** war der beste Entwurf in den 794 gemessenen Netzen nie billiger als der Baum; das ist eine Zählung, allgemein gilt die Gleichheit nicht (dort Abschnitt 3).
* Die freie Wegwahl ist ab n = 7 in der App (und ab n = 8 in den Messreihen) nur eine **Untergrenze der Kosten**; „Ersparnis“ ist dann eine Obergrenze. Ein „Pool“ aus gezogenen Matrizen traf in 141 von 144 Netzen den exakten Wert.
* Der Preis der Unsicherheit hängt an der gezogenen Verteilung und an der Familie; es gibt keine Zahl für „den“ Preis und keine Aussage für n > 10. Die Zickzack-Form bei b = 1 ist beobachtet, ihre Ursache ist nicht gemessen.
* Die Falle der Mittelmatrix ist für K = 2 bis 16 an n = 6, gemischt gemessen; die Aussage „Prüfen an der eigenen Verteilung schönt“ gilt bei S2-Szenarien schon bei K = 4 (im Zufallsnetz Ecken 1,0 % gegen Ziehungen 22,2 %) und stärker bei K = 16, bei S1-Szenarien nur kaum (im Mittel höchstens 8,2 Prozentpunkte). S3-Szenarien und S2 mit K = 1, 2, 8 sind nicht gemessen.
* Der Ring-Befund (gerades n gleich, ungerades n billiger) steht an sechs Ringen (n = 3 bis 8), ist kein Satz.
* Nicht geprüft: Verhalten und Rechenzeit auf der Streamlit Cloud (der exakte Entwurf bricht nach 10 s mit „Untergrenze“ ab), Python 3.14 unter Linux und auf der Streamlit Cloud (lokal unter Windows mit Python 3.14 sind die Tests grün; die Linux-CI läuft mit Python 3.12) und Linux-Qhull bei 15 Dimensionen (die Tests prüfen Zahlen als Bänder), die Bedienung mit echter Maus im Browser (geprüft mit dem Testwerkzeug von Streamlit).
* Literatur:
  * Duffield, N. G., Goyal, P., Greenberg, A., Mishra, P., Ramakrishnan, K. K. und van der Merwe, J. E. (1999): [A Flexible Model for Resource Management in Virtual Private Networks](https://conferences2.sigcomm.org/sigcomm/1999/papers/session3-2.pdf), SIGCOMM (das Hose-Modell als Dienstmodell für virtuelle private Netze).
  * Goyal, N., Olver, N. und Shepherd, F. B. (2013): [The VPN Conjecture Is True](https://ir.cwi.nl/pub/26959), Journal of the ACM 60(3) (Theorem 1.1: ein Weg je Paar; Abschnitt 3: feste Anteile). Von dort übernommen, die Originale sind nicht selbst gelesen: Gupta u. a. 2001 und Fingerhut u. a. 1997 (Lücke höchstens 2), Hurkens u. a. 2007 (Ringe und Netze bis vier Knoten).

  Neuheit wird hier nicht behauptet.
* Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; geprüft wurde automatisiert und in Stichproben.

## Verifikation

252 Tests, alle lokal unter Windows grün (Test-venv, Python 3.14); die Linux-CI läuft mit Python 3.12.

- **Kern:** Baum gegen Aufzählung aller Bäume (n ≤ 7, drei Familien); Last gegen LP-Maximum und gegen die Aufzählung ganzzahliger Matrizen; Ecken gegen die Aufzählung aller Basislösungen; Wegformulierung gegen Streckenfluss; Entwurfswerte aus den Kapazitäten neu berechnet; Handbeispiele: Ring C5 (Baum 6, Mehrweg 6, frei 5, 58 Ecken, 13 von 57 bzw. 21 von 57 gedeckte Ecken bei Szenarien-Entwurf und Mittelmatrix, Mittel der Einzelentwürfe 2,8947, Baum ÷ Mittel 2,0727), K4 (Gegenlage Baum = frei = 9; eine Einheit weniger: Baum 8, frei 7,5), zwei Standorte (Kosten 14) und Ring C4 (Baum = frei = 4).
- **Randfälle:** n = 2 und n = 3, alle Obergrenzen 1, ein großer Standort, Graph ohne verbindende Strecken (Fehlermeldung), Gleichstand beim Baum, K = 1 und K = 16, n = 10 ohne Lineare Programme, Zeitgrenze 0.
- **Verdikte:** jede Art und jeder Rand mit von Hand gesetzten Zahlen (`tests/test_verdicts.py`), auch der Fall ohne Wirkung.
- **Zahlen:** `tests/test_claims.py` rechnet jede Zahl der Befunde-Tabelle und des Abschnitts „Befunde und Korrekturen“ aus den eingefrorenen Messzeilen neu (oder live) und prüft, dass sie hier steht (nicht erfasst: die Vorplanungswerte, Aufwandsangaben, Handbeispiele, die in `test_lp.py` und `test_baum.py` stehen, und die Zahlen in Dateistruktur und Verifikation); `tools/hos_make_tables.py --check` rechnet Stichproben der Messreihen neu.
- **Presets:** vollständig, Werte in den Reglergrenzen; jedes Preset zeigt, was sein Name sagt (Ring C5: Baum 6, frei 5; ein großer Standort: Baum = frei; Mittelmatrix billig und fast ohne Deckung).
- **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler an beiden Grenzen, jede Auswahl), Layout (Schnellstart oben, aktives Preset hervorgehoben, jede Änderung eines Reglers hebt die Markierung auf; alle elf Regler stehen in `SETTING_SPECS`), Footer, Laufzeit-Importe, `modul_frisch`.
- **Orakel:** `tests/test_oracle_hose_modell.py` (andere Rechenwege für Baum, Ecken, Aufnahme, freien Entwurf und Gegenlage).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik, kein festes Port) |
| `app.py` | Streamlit-App: Ergebnis, Kernfragen, fünf Experimente, Expander |
| `hos_texte.py` | Erklärtexte der App (einfache Worte, Verfahren, Formeln, Grenzen) |
| `hos_instanzen.py` | Netzerzeuger (vollständig, Zufallsnetz, Ring; drei Familien von Obergrenzen), kürzeste Wege |
| `hos_baum.py` | billigster Baum (Teilmengen-Programmierung), Seiten, Extremmatrizen |
| `hos_matrizen.py` | zulässige Matrizen, Verteilungen S1 bis S3, Ecken (Qhull), Preis der Unsicherheit |
| `hos_lp.py` | Lineare Programme: Schnitt-LP, Mehrweg, Pool, exakter freier Entwurf, Deckung |
| `hos_pruefer.py` | unabhängige Prüfer: Aufzählung der Bäume, Basislösungen, ganzzahlige Matrizen, Wegformulierung |
| `hos_rng.py` | SplitMix64 (Kopie der Vorlage) |
| `hos_tables.py` | Messzeilen und Auswertungen der eingefrorenen Tabellen |
| `hos_befunde.py` | Tabellen und Sätze der Befunde für App und Tests |
| `hos_frozen.json` | eingefrorene Messreihen (erzeugt von `tools/hos_make_tables.py`) |
| `hos_evaluation.py` | Einstellungen, Rechenläufe je Experiment, Verdikt-Funktionen |
| `hos_constants.py` | Regler-Grenzen, Zufalls-Seed-Rollen, Farben, Voreinstellungen |
| `hos_presets.py` | Permalink, Voreinstellungen, Zufalls-Seed-Button (alle Regler in `SETTING_SPECS`) |
| `hos_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `hos_layout.py` | fester Kopf (Stylesheet) |
| `modul_frisch.py` | lädt Hilfsmodule nach einem Update neu |
| `tools/hos_make_tables.py` | erzeugt und prüft `hos_frozen.json` |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit-Bibliotheken (ungepinnt), dazu pytest |
| `tests/` | Kern, Orakel, Verdikte, Zahlen, Randfälle, Presets, Layout, AppTest, Footer, Laufzeit-Importe, Zufallsgenerator |

## Bewusst nicht umgesetzt

* Gerichteter (asymmetrischer) Verkehr und andere Unsicherheitsmengen (Budget-Mengen, Ellipsoide).
* Kostenfunktionen mit Mengenrabatt oder Fixkosten.
* Ein Beweis oder eine Suche nach Gegenbeispielen für „Baum = Mehrweg“; es gibt nur die Zählung.
* Ein exakter freier Entwurf ab n = 8 und Messreihen mit mehr als drei Familien von Obergrenzen.
* Eine Erklärung der Zickzack-Form des Preises bei b = 1.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
