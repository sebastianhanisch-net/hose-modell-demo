"""Erklärtexte der App (Markdown), getrennt von app.py, damit Tests und README sie lesen können. Befundzahlen stehen als f-String in app.py aus der Rechnung
oder aus der eingefrorenen Messreihe (hos_frozen.json); feste Zahlen stehen hier nicht (der Expander „In einfachen Worten“ kommt aus der Spezifikation der Erklärseite, siehe app.py)."""

EINLEITUNG = """
Ein Unternehmen verbindet **n Standorte** mit einem Netz und kauft für jede Strecke Kapazität zu festen Kosten je Einheit. Wie viel Verkehr zwischen zwei Standorten fließt, weiß niemand; bekannt ist nur
je Standort eine **Obergrenze b** für alles, was er insgesamt sendet und empfängt. Das ist das **Hose-Modell** (englisch hose model). Das Netz soll **jede** mögliche Verkehrsmatrix aufnehmen, die zu diesen Obergrenzen passt,
und möglichst wenig kosten.

Hier lässt sich ausprobieren: ob ein **Baum** reicht (Experiment 1), ob ein Entwurf für ein paar gezogene **Szenarien** die ganze Menge ersetzt (2), was **freie Wegwahl** gegenüber dem Baum spart (3), wie sich der **Preis der
Unsicherheit** je nach Verteilung ändert (4) und ein Ring als **Lehrfall** (5). Alle Netze sind erfunden. Weiter unten: die **Kernfragen**, die fünf **Experimente** und die Expander
**🔧 Wie funktioniert das Verfahren?** und **📐 Mathematische Formulierung**.
"""

SO_FUNKTIONIERT = """
**Das Modell.** Jeder Standort v hat eine Obergrenze b_v. Eine **Verkehrsmatrix** (englisch traffic matrix) sagt, wie viel Verkehr zwischen je zwei Standorten fließt; sie ist hier **symmetrisch** (von i nach j so viel wie
von j nach i). **Zulässig** ist jede Matrix, bei der für jeden Standort die Summe seiner Verkehre höchstens b_v beträgt. Ein **Entwurf** wählt je Strecke eine Kapazität; er muss **jede** zulässige Matrix aufnehmen. Er kostet
Kapazität mal Kosten je Einheit, summiert über alle Strecken.

**Der Baum und seine Last.** Ein Baum verbindet alle Standorte ohne Kreis; zwischen zwei Standorten gibt es genau einen Weg. Entfernt man eine Strecke, zerfällt der Baum in zwei Seiten A und B. Über die Strecke fließt
nur Verkehr zwischen A und B. A kann höchstens b(A) senden (die Summe der Obergrenzen in A), B höchstens b(B) empfangen, und umgekehrt. Mehr als **min(b(A), b(B))** kann also nie fließen. Diese Last tritt auch
tatsächlich auf: Schickt die kleinere Seite alles an die größere, ist die Matrix zulässig und erreicht genau diese Last. Kapazität min(b(A), b(B)) je Baumkante reicht deshalb für jede zulässige Matrix, und weniger
reicht nicht. Der billigste Baum im vorhandenen Netz wird per Teilmengen-Programmierung (englisch dynamic programming) gesucht; zur Kontrolle gibt es die Aufzählung aller Bäume.

**Wegwahl.** Beim Baum gibt es für jedes Paar nur einen Weg (*feste Wegwahl*). Man kann feste Anteile auf mehrere Wege verteilen (*Mehrweg*). Oder man erlaubt, dass der Weg je Matrix wechselt (*freie Wegwahl*):
dann braucht der Entwurf nur zu jeder einzelnen Matrix einen passenden Fluss zu haben. Frei ist nie teurer als Mehrweg und Mehrweg nie teurer als der Baum. Die **Schnitt-Bedingung** (über jede Teilmenge S von Standorten
müssen mindestens min(b(S), b(V∖S)) fließen können) gilt für jeden Entwurf und gibt eine Untergrenze.

**Exakt oder Untergrenze.** Die Menge der zulässigen Matrizen ist ein Vieleck (Polytop) mit endlich vielen Ecken. Ein Entwurf, der alle Ecken aufnimmt, nimmt die ganze Menge auf. Bis n = 6 werden alle Ecken
berechnet (exakter Wert); darüber liefert ein Entwurf für einige Ecken plus die Schnitt-Bedingungen nur eine **Untergrenze** der Kosten.

**Szenarien und Preis.** *Szenarien* sind gezogene Matrizen. Ein Entwurf für wenige davon nimmt die übrigen nicht automatisch auf (Experiment 2). Der **Preis der Unsicherheit** ist der Baum geteilt durch das Mittel
der Einzelentwürfe, die für jede gezogene Matrix einzeln (mit Wissen der Matrix) gebaut würden; er hängt an der Verteilung, aus der man zieht (Experiment 4).
"""

MATHE_WEITERE = r"""
**Weitere Symbole** (die übrigen stehen in der Lesehilfe oben; $\pi$, $F$, $H$, $g$, $\delta$ und der Abstand kommen in den Gleichungen unten vor):

| Symbol | Bedeutung |
|---|---|
| $\mathrm{dist}_p$, Abstand | kürzester Weg zwischen den beiden Standorten des Paars $p$, gemessen in den Kosten $c_e$ je Einheit |
| $\bar d_p$, $N$ | Mittelwert des Verkehrs $d_p$ über die $N$ gezogenen Matrizen |
| $F(S,r)$ | Kosten des billigsten Baums auf der Standortmenge $S$ mit Wurzel $r$ (Basisfall: $F(\{r\},r)=0$) |
| $T$ | Standortmenge eines Teilbaums, der an der Wurzel $r$ hängt; $c\in T$ ist der Standort, an dem er über die Strecke $r$–$c$ anschließt |
| $H(T,r)$ | Kosten des billigsten Teilbaums auf $T$ samt der Anschlussstrecke $r$–$c$ (mit der Last $\min(b(T),\,b(V)-b(T))$), beste Wahl von $c$ |
| $\delta(S)$ | Strecken mit genau einem Endpunkt in $S$ (der Schnitt) |
| $g^{p}_e$ | Anteil des Verkehrs von Paar $p$, der bei fester Aufteilung (Mehrweg) über die Strecke $e$ läuft |
| $\pi^{e}_v$ | Dualvariablen der inneren Maximierung zur Strecke $e$, je Standort $v$ (es gilt $\pi^{e}_v\ge 0$) |
"""

MATHE_BLOECKE = [
    ("Die Hose-Menge:", r"\mathcal D=\Bigl\{d\in\mathbb R_{\ge 0}^{\binom n2}\ :\ \sum_{j\ne i} d_{ij}\le b_i\ \text{ für alle } i\Bigr\}"),
    ("Ein Entwurf $u$ nimmt $d$ auf, wenn es einen Fluss $f^{d}$ mit den Bedarfen $d_{ij}$ gibt, dessen Last auf jeder Strecke höchstens $u_e$ ist. Frei (Wegwahl je Matrix):",
     r"\min_{u\ge 0}\ \sum_{e} c_e\,u_e\quad\text{so dass jedes } d\in\mathcal D \text{ von } u \text{ aufgenommen wird}"),
    ("Baum-Entwurf, Last der Kante $e$ (Seiten $A_e$ und $B_e$):", r"u_e=\min\bigl(b(A_e),\,b(B_e)\bigr),\qquad \text{Kosten}=\sum_{e\in\text{Baum}} c_e\,u_e"),
    ("Teilmengen-Programmierung für den billigsten Baum ($F(S,r)$: billigster Baum auf $S$ mit Wurzel $r$; $T$ ein Teilbaum an $r$; Basisfall $F(\\{r\\},r)=0$):",
     r"F(S,r)=\min_{\emptyset\ne T\subseteq S\setminus\{r\}}\bigl[F(S\setminus T,\,r)+H(T,r)\bigr]"),
    ("mit", r"H(T,r)=\min_{c\in T}\Bigl[F(T,c)+c_{rc}\,\min\bigl(b(T),\,b(V)-b(T)\bigr)\Bigr]"),
    ("Schnitt-Bedingung (Untergrenze jedes Entwurfs):", r"\sum_{e\in\delta(S)} u_e\ \ge\ \min\bigl(b(S),\,b(V\setminus S)\bigr)\quad\text{für alle } S\subset V"),
    ("Mehrweg (feste Anteile $g^{p}_e$ je Paar $p$; die Last auf $e$ ist $\\max\\{\\sum_p g^{p}_e d_p : d\\in\\mathcal D\\}$, diese innere Maximierung wird dualisiert; $\\pi^{e}_v \\ge 0$ sind die Dualvariablen):",
     r"u_e\ \ge\ \sum_v b_v\,\pi^{e}_v,\qquad \pi^{e}_i+\pi^{e}_j\ \ge\ g^{\{i,j\}}_e"),
    ("Deckung eines Entwurfs $u$ für eine Matrix $d$ (größter Faktor $\\lambda$, mit dem $\\lambda d$ noch fließt; Aufnahme heißt $\\lambda\\ge 1$):", r"\lambda(u,d)=\max\{\lambda\ :\ \lambda d \text{ ist durch } u \text{ leitbar}\}"),
    ("Preis der Unsicherheit (Einzelentwurf je Matrix $d^k$: Kosten $\\sum_p d^k_p\\,\\mathrm{dist}_p$, linear in $d$):",
     r"\text{Preis}=\frac{\text{Baum}}{\frac1N\sum_{k=1}^{N}\sum_p d^{k}_p\,\mathrm{dist}_p}=\frac{\text{Baum}}{\sum_p \bar d_p\,\mathrm{dist}_p}"),
    ("Vergleichsgrößen (Alt = Baum, Neu = freier Entwurf; beide werden immer mit Namen genannt):", r"\text{Ersparnis}=1-\frac{\text{Neu}}{\text{Alt}},\qquad \text{Aufschlag}=\frac{\text{Alt}}{\text{Neu}}-1"),
]
MATHE_SKIZZE = ("Der Formelblock beschreibt das Modell vollständig bis auf die Flussformulierung des Aufnehmens (Flusserhaltung je Quelle, Last je Strecke in beiden Richtungen); sie steht im Code (`hos_lp.add_routing`) "
                "und im Wegformulierungs-Prüfer (`hos_pruefer.covers_by_paths`).")

GRENZEN = """
**Annahmen**
* Der Verkehr ist **symmetrisch** (von i nach j so viel wie von j nach i); das Hose-Modell mit gerichtetem Verkehr ist hier nicht gerechnet.
* Kosten sind **linear** in der Kapazität (kein Mengenrabatt, keine Fixkosten) und die Kapazität ist beliebig teilbar.
* Der Baum ist ein Spannbaum **im vorhandenen Graphen**; Netze sind erfunden (Standorte auf einem Raster 0 bis 99, Kosten = Länge).
* „Frei“ meint: Der Weg darf je Matrix wechseln. Das ist das Ziel der Aufgabe, keine Aussage über eine laufende Verkehrslenkung.

**Grenzen**
* Gemessen sind zwei Graphfamilien (vollständig, Zufallsnetz; dazu der Ring als Lehrfall), drei Familien von Obergrenzen und, für die Linearen Programme, Netze mit höchstens acht Standorten (exakt: live bis n = 6, in den eingefrorenen Messreihen bis n = 7; darüber ist der freie Entwurf nur eine Untergrenze der Kosten). Der Baum und der Preis der Unsicherheit sind bis n = 10 gerechnet.
* Die Messreihen gelten für diese Familien; eine Aussage über andere Netze (andere Kosten, größere n) folgt daraus nicht.
* Literatur: Duffield u. a. beschrieben das Hose-Modell 1999 als Dienstmodell für virtuelle private Netze ([A Flexible Model for Resource Management in Virtual Private Networks](https://conferences2.sigcomm.org/sigcomm/1999/papers/session3-2.pdf), SIGCOMM).
  Goyal, Olver und Shepherd ([The VPN Conjecture Is True](https://ir.cwi.nl/pub/26959), Journal of the ACM 60(3), 2013) beweisen für **einen Weg je Paar**: Unter den billigsten Entwürfen ist immer ein Baum (Theorem 1.1).
  Für **feste aufgeteilte Anteile** gilt das nicht: Abschnitt 3 gibt Netze an, in denen sie billiger sind als jeder Baum (der Baum kostet dort 16/15- bzw. 9/8-mal so viel). Ebenfalls dort zitiert: Die Lücke ist höchstens 2 (Gupta u. a. 2001, Fingerhut u. a. 1997),
  und auf Ringen sowie Netzen mit höchstens vier Knoten ist auch mit festen Anteilen ein Baum optimal (Hurkens u. a. 2007). Neuheit wird hier nicht behauptet.

**Bekannte Probleme und Unsicherheiten**
* Zeiten auf der Streamlit Cloud sind nicht gemessen (nur auf dem Entwicklungsrechner); der exakte freie Entwurf bricht nach 10 Sekunden ab und zeigt dann „Untergrenze“.
* Die Ergebnisse der Linearen Programme (HiGHS) gelten bis auf Rechengenauigkeit; Gleichstände entscheidet eine Toleranz zwischen 1e-9 und 1e-6; die Zählungen „billiger“ in den Messreihen (freie Wegwahl, Schwelle, Voreinstellungstest) bleiben bei Toleranzen von 1e-12 bis 1e-5 gleich.
* Die Deutung, warum der Preis bei b = 1 mit der Parität von n springt, ist nicht gemessen.
* Die Seitenleiste und die Reiter wurden mit dem Testwerkzeug von Streamlit geprüft, nicht mit echtem Mausklick im Browser.
* „Der Baum ist auch der billigste Entwurf mit festen Anteilen“ ist eine Zählung an den gemessenen Netzen (dort kein Gegenbeispiel gefunden); allgemein gilt der Satz nicht (Goyal, Olver und Shepherd 2013, Abschnitt 3).
* Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; geprüft wurde automatisiert und in Stichproben.
"""
