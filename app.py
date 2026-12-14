# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
"""Unbekannter Verkehr: das Hose-Modell - interaktive Fall-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Netze mit n erfundenen Standorten, je Standort nur eine Obergrenze b für den Verkehr (Hose-Modell). Fünf Experimente: Baum und Gegenprobe, Szenarien statt Menge,
Wegwahl-Leiter, Preis der Unsicherheit, Ring. Rechnung: hos_*.py; eingefrorene Messreihen: hos_frozen.json (tools/hos_make_tables.py).

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import hos_constants as C
import hos_evaluation as E
import hos_befunde as BF
import hos_tables as TB
import hos_texte as X
import hos_visualization as V
from hos_baum import tree_dp
from hos_instanzen import ring_instanz
from hos_layout import dunkles_design, kopf_css
from hos_presets import (
    SETTING_SPECS,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Unbekannter Verkehr: das Hose-Modell – Sebastian Hanisch", layout="wide")

SPIN_EXAKT = "Rechne den freien Entwurf (alle Ecken der Hose-Menge): bei n = 6 meist unter 3 Sekunden (in den Messreihen bei 87 % der Netze), selten bis 8, bei kleinerem n weniger, nach 10 Sekunden Abbruch mit Untergrenze."
SPIN_SZEN = "Rechne Szenarien-Entwurf und Prüfmatrizen (je 40): meist unter 2 Sekunden."
SPIN_PREIS = "Ziehe Matrizen und rechne die Preise (bei n = 10 rund 2 Sekunden)."


@st.cache_data(show_spinner=False)
def _frozen():
    fz = TB.lade_frozen()
    return fz, BF.zusammenfassung(fz)


@st.cache_data(show_spinner="Rechne Baum und ziehe Matrizen (bei S3 je Matrix ein LP: 500 Matrizen etwa 2 Sekunden).")
def _baum(n, graph, bfam, seed, dist1, nmat):
    return E.analyse_baum(E.Settings(n=n, graph=graph, bfam=bfam, seed=seed, dist1=dist1, nmat=nmat))


@st.cache_data(show_spinner=SPIN_EXAKT)
def _leiter(n, graph, bfam, seed):
    return E.analyse_leiter(E.Settings(n=n, graph=graph, bfam=bfam, seed=seed))


@st.cache_data(show_spinner=SPIN_SZEN)
def _szen(n, graph, bfam, seed, k, variante, dist2):
    return E.analyse_szenarien(E.Settings(n=n, graph=graph, bfam=bfam, seed=seed, k=k, variante=variante, dist2=dist2))


@st.cache_data(show_spinner=SPIN_PREIS)
def _preis(n, graph, bfam, seed):
    return E.analyse_preis(E.Settings(n=n, graph=graph, bfam=bfam, seed=seed))


@st.cache_data(show_spinner="Rechne den Ring (alle Ecken der Hose-Menge).")
def _ring(n):
    return E.analyse_ring(n)


def _tabelle(zeilen, spalten):
    """Tabelle ohne Index; Gleitkommazahlen mit Dezimalkomma als Text (zwei Stellen), alles andere unverändert."""
    def zelle(x):
        return E.fmt(x, 2) if isinstance(x, float) else x
    st.dataframe({sp: [zelle(z[i]) for z in zeilen] for i, sp in enumerate(spalten)}, hide_index=True, width="stretch")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in hos_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Unbekannter Verkehr: das Hose-Modell")
st.markdown(X.EINLEITUNG)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/unbekannter-verkehr-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Stellen Sie sich vor, mehrere Standorte sollen durch Leitungen verbunden werden. Sie wissen nicht, wer wie viel mit wem austauscht, nur: Jeder Standort sendet und empfängt insgesamt höchstens eine bestimmte Menge. Das Netz muss für jedes Verkehrsmuster reichen, das diese Grenzen einhält, nicht nur für ein geschätztes.

Ein einfaches Netz ohne Kreise, ein Baum, reicht dafür schon: Jede Leitung bekommt so viel Kapazität, wie die kleinere der beiden Seiten, die sie verbindet, höchstens senden kann. Ein schlaueres Netz, in dem der Verkehr je Verteilung andere Wege nimmt, kann etwas billiger sein, in den gemessenen Netzen im Mittel nur wenig, in Einzelfällen mehr. Und ein Netz, das nur für einige durchgespielte Fälle gebaut ist, reicht für die schlimmsten Fälle oft nicht.

Alle Netze sind erfunden. Die fünf Experimente zeigen das an Beispielen.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/unbekannter-verkehr-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert das Hose-Modell", expanded=True):
    st.markdown(X.SO_FUNKTIONIERT)

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Netz** (gilt für alle Experimente außer dem Ring)")
    st.slider("Standorte n", C.N_MIN, C.N_MAX, key="n_slider", help="Zahl der Standorte. Der Baum rechnet bis n = 10, die Linearen Programme bis n = 8, der exakte freie Entwurf bis n = 6 (n = 7, 8: Untergrenze).")
    st.selectbox("Strecken", C.GRAPHEN, key="graph_select", format_func=C.GRAPH_LABEL.get, help="Welche Strecken gebaut werden können. Kosten: Länge der Strecke (Ring: 1).")
    st.selectbox("Obergrenzen b", C.BFAMILIEN, key="bfam_select", format_func=C.BFAM_LABEL.get, help="Wie viel Verkehr jeder Standort höchstens sendet und empfängt.")
    st.number_input("Zufalls-Seed des Netzes", 0, C.SEED_MAX, key="seed_input", step=1, help="Gleicher Zufalls-Seed gibt auf jedem Rechner dasselbe Netz und dieselben Zufallszahlen; Ergebnisse der Linearen Programme können je nach Version der Bibliothek in der letzten Stelle (bei Gleichständen auch in der gewählten Ecke) abweichen.")
    st.button("🎲 Neues Netz würfeln", width="stretch", on_click=randomize_seed)
    st.caption("Weitere Regler stehen in den Reitern der Experimente (Verteilung, Zahl der Matrizen, K, Ringgröße).")

ss = st.session_state
s = E.Settings(n=int(ss["n_slider"]), graph=ss["graph_select"], bfam=ss["bfam_select"], seed=int(ss["seed_input"]), dist1=ss["dist1_select"], nmat=int(ss["nmat_slider"]),
               cut=int(ss["cut_slider"]), k=int(ss["k_slider"]), variante=ss["variante_select"], dist2=ss["dist2_select"], ring=int(ss["ring_slider"]))
sync_query_params({key: ss[key] for key in SETTING_SPECS})
fz, Z = _frozen()

# --- Rechnung für alle Reiter (zwischengespeichert; Experiment 3 enthält die einzige teure Rechnung) --------------------------------------------------------------
a_baum = _baum(s.n, s.graph, s.bfam, s.seed, s.dist1, s.nmat)
a_leiter = _leiter(s.n, s.graph, s.bfam, s.seed)
inst = a_baum.inst
live_lp = a_leiter.M is not None
a_szen = _szen(s.n, s.graph, s.bfam, s.seed, s.k, s.variante, s.dist2) if live_lp else None
for problem in a_baum.probleme:
    st.error(f"Prüfer: {problem}")

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------
st.markdown("## 🎯 Ergebnis")
st.caption(f"Netz: {inst.n} Standorte, {inst.m} mögliche Strecken, Obergrenzen b = ({', '.join(str(int(x)) for x in inst.b)}). Standorte sind von 1 an nummeriert.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Baum (ein Weg je Paar)", E.fmt(a_baum.kosten, 1))
if live_lp:
    label = "Freie Wegwahl (exakt)" if a_leiter.frei_exakt else "Freie Wegwahl (Untergrenze)"
    m2.metric(label, E.fmt(a_leiter.FREI, 1), delta=f"{E.fmt(a_leiter.FREI - a_baum.kosten, 1)} gegen den Baum", delta_color="inverse")
    m3.metric("Ersparnis = 1 − frei ÷ Baum" + ("" if a_leiter.frei_exakt else " (höchstens)"), E.pct(TB.ersparnis(a_leiter.FREI, a_baum.kosten)), delta="Bezug: Kosten des Baums", delta_color="off")
    m4.metric("Aufschlag = Baum ÷ frei − 1" + ("" if a_leiter.frei_exakt else " (höchstens)"), E.pct(TB.aufschlag(a_baum.kosten, a_leiter.FREI)), delta="Bezug: Kosten der freien Wegwahl", delta_color="off")
else:
    m2.info(a_leiter.grund)
st.plotly_chart(V.build_netz(inst, a_baum.kanten, a_baum.u, titel="Der billigste Baum (Zahlen: Kapazität je Strecke)"), width="stretch", key="main_chart")
st.caption("Dick und farbig: die Baumkanten mit ihrer Kapazität min(b(A), b(B)). Grau: Strecken, die es zusätzlich gäbe. Unter jedem Standort steht seine Obergrenze b.")

# --- Kernfragen ----------------------------------------------------------------------------------------------------------------------------
st.markdown("## ❓ Kernfragen")
st.markdown("**1. Reicht der Baum für jede zulässige Matrix?**")
kind, text = E.verdict_gegenprobe(a_baum.nmat, a_baum.n_viol, a_baum.k_erreicht, len(a_baum.kanten))
getattr(st, kind)(text)
st.markdown("**2. Was spart freie Wegwahl gegenüber dem Baum?**")
if live_lp:
    kind, text = E.verdict_leiter(a_leiter.T, a_leiter.M, a_leiter.CL, a_leiter.FREI, a_leiter.frei_exakt)
    getattr(st, kind)(text)
else:
    st.info(a_leiter.grund)
st.markdown("**3. Ersetzt ein Entwurf für ein paar gezogene Szenarien die ganze Menge?**")
if a_szen is not None:
    exakt_ratio = (a_leiter.FREI / a_leiter.T) if a_leiter.frei_exakt else None
    kind, text = E.verdict_szenarien(s.k, s.variante, a_szen.ratio, a_szen.deck_ecken, a_szen.deck_ziehung, a_szen.lam_ecken, a_szen.n_test, exakt_ratio)
    getattr(st, kind)(text)
else:
    st.info(f"Ab n = {C.N_LP_MAX + 1} wird der Szenarien-Entwurf nicht live gerechnet.")

st.markdown("---")

# --- Experimente ---------------------------------------------------------------------------------------------------------------------------
st.markdown("## 🔬 Experimente")
t1, t2, t3, t4, t5 = st.tabs(["1 · Baum und Gegenprobe", "2 · Szenarien statt Menge", "3 · Wegwahl-Leiter", "4 · Preis der Unsicherheit", "5 · Ring"])

# ---- 1 ----
with t1:
    st.subheader("🔬 Der Baum und die Gegenprobe")
    st.markdown("Der Baum hat je Kante die Kapazität min(b(A), b(B)). Hier werden zufällige zulässige Matrizen gezogen und auf die Baumwege gelegt: Keine darf eine Kante überlasten. Der Beweis steht oben unter „So funktioniert das Hose-Modell“; die Ziehung ist nur eine Gegenprobe.")
    c1, c2, c3 = st.columns(3)
    c1.selectbox("Verteilung der gezogenen Matrizen", C.VERTEILUNGEN, key="dist1_select", format_func=C.VERT_LABEL.get, help="S3 braucht je Matrix ein Lineares Programm und zieht höchstens 500 Matrizen.")
    c2.slider("Zahl der Matrizen", C.N_MATRIZEN_MIN, C.N_MATRIZEN_MAX, key="nmat_slider", step=50, help="Bei S3 werden höchstens 500 gezogen.")
    c3.slider("Eine Baumkante kürzen um … %", C.CUT_MIN, C.CUT_MAX, key="cut_slider", help="Zeigt, dass jede Baumkante ohne Spielraum ist: Ihre Extremmatrix überlastet die gekürzte Kante.")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(V.build_netz(inst, a_baum.kanten, a_baum.u, titel="Baum und Kapazitäten"), width="stretch", key="t1_netz")
    with right:
        labels = [f"{inst.edges[k][0] + 1}–{inst.edges[k][1] + 1}" for k in a_baum.kanten]
        st.plotly_chart(V.build_lastbalken(labels, a_baum.caps, a_baum.max_last), width="stretch", key="t1_last")
    faktor = 1.0 / (1.0 - s.cut / 100.0)
    zeilen = []
    for row, k in enumerate(a_baum.kanten):
        ex = a_baum.extrem[row]
        A = ", ".join(str(v + 1) for v in ex["a"])
        zeilen.append([labels[row], A, int(sum(inst.b[v] for v in ex["a"])), int(inst.total_b - sum(inst.b[v] for v in ex["a"])), ex["kap"], float(a_baum.max_last[row]), ex["last"], ex["last"] / (ex["kap"] * (1 - s.cut / 100.0))])
    _tabelle(zeilen, ["Baumkante", "kleinere Seite A", "b(A)", "b(B)", "Kapazität", "größte Last der Ziehung", "Last der Extremmatrix", f"Last ÷ gekürzte Kapazität (−{s.cut} %)"])
    kind, text = E.verdict_kuerzen(s.cut, len(a_baum.kanten), sum(1 for e in a_baum.extrem if e["last"] > e["kap"] * (1 - s.cut / 100.0) + 1e-12), faktor)
    getattr(st, kind)(text)
    kind, text = E.verdict_gegenprobe(a_baum.nmat, a_baum.n_viol, a_baum.k_erreicht, len(a_baum.kanten))
    getattr(st, kind)(text)
    if a_baum.extrem:
        gross = max(range(len(a_baum.extrem)), key=lambda r: a_baum.extrem[r]["last"])
        ex = a_baum.extrem[gross]
        st.markdown(f"**Beispiel: Extremmatrix der Kante {labels[gross]}** (alle Standorte der kleineren Seite A = {', '.join(str(v + 1) for v in ex['a'])} schicken ihre ganze Obergrenze zur anderen Seite; zulässig: {'ja' if ex['zulaessig'] else 'nein'}).")
        P = inst.pairs
        _tabelle([[f"{i + 1}–{j + 1}", float(ex["matrix"][p])] for p, (i, j) in enumerate(P) if ex["matrix"][p] > 0], ["Paar", "Verkehr"])
    dom = a_baum.dom
    kind, text = E.verdict_satz(dom, int(inst.b[dom]) if dom is not None else 0, inst.total_b - int(inst.b[dom]) if dom is not None else 0, a_baum.schranke, a_baum.kosten, a_baum.gleich_schranke, a_baum.ist_sp_baum, a_baum.ist_stern)
    getattr(st, kind)(text)

# ---- 2 ----
with t2:
    st.subheader("🔬 Szenarien statt Menge (Regler K)")
    st.markdown("Statt die ganze Menge zuzulassen, zieht man **K Szenarien** (Matrizen) und baut den billigsten Entwurf, der jedes davon aufnimmt. Geprüft wird er gegen **frische** Matrizen: 40 Ecken der Hose-Menge zu Zufallsgewichten (S3) und 40 Ziehungen aus derselben Verteilung wie die Szenarien. "
                "Deckung = Anteil der frischen Matrizen, die der Entwurf aufnimmt (λ ≥ 1); λ ist der größte Faktor, mit dem eine Matrix noch passt, das kleinste λ zeigt die Schwere des Fehlschlags.")
    c1, c2, c3 = st.columns(3)
    c1.slider("Zahl der Szenarien K", C.K_MIN, C.K_MAX, key="k_slider", help="Wie viele Matrizen gezogen werden.")
    c2.selectbox("Variante", C.VARIANTEN, key="variante_select", format_func=C.VARIANTE_LABEL.get, help="Mittelmatrix: nur ein Entwurf für den Durchschnitt der K Szenarien. Schnittbedingungen: zusätzlich die Untergrenzen, die jeder Entwurf erfüllen muss.")
    c3.selectbox("Verteilung der Szenarien", C.VERTEILUNGEN, key="dist2_select", format_func=C.VERT_LABEL.get)
    if a_szen is None:
        st.info(f"Ab n = {C.N_LP_MAX + 1} wird nicht live gerechnet; kleineres n wählen. Die Messreihe unten gilt für n = 6.")
    else:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Kosten ÷ Baum", E.pct(a_szen.ratio))
        e2.metric("Deckung frischer Ecken", E.pct(a_szen.deck_ecken), delta=f"kleinstes λ = {E.fmt(a_szen.lam_ecken)}", delta_color="off")
        e3.metric("Deckung frischer Ziehungen", E.pct(a_szen.deck_ziehung), delta=f"kleinstes λ = {E.fmt(a_szen.lam_ziehung)}", delta_color="off")
        e4.metric("Unterschied Ziehungen − Ecken", f"{E.fmt(100 * (a_szen.deck_ziehung - a_szen.deck_ecken), 1)} Prozentpunkte")
        exakt_ratio = (a_leiter.FREI / a_leiter.T) if a_leiter.frei_exakt else None
        kind, text = E.verdict_szenarien(s.k, s.variante, a_szen.ratio, a_szen.deck_ecken, a_szen.deck_ziehung, a_szen.lam_ecken, a_szen.n_test, exakt_ratio)
        getattr(st, kind)(text)
    live = (s.k, a_szen.deck_ecken, a_szen.deck_ziehung, a_szen.ratio) if (a_szen is not None and s.variante == "szenarien" and s.n == 6 and s.bfam == "gemischt" and s.dist2 == "S1") else None
    st.plotly_chart(V.build_k_kurve(fz["regler_k"], live), width="stretch", key="t2_kurve")
    st.caption("Die Messreihe ist eingefroren (hos_frozen.json, Tabelle regler_k): n = 6, Obergrenzen gemischt, Szenarien aus S1, Mittel über je 25 vollständige und 25 Zufallsnetze. Der Stern erscheint nur, wenn die aktuelle Einstellung genau dieser Messreihe entspricht (n = 6, gemischt, S1, Variante Szenarien).")
    st.markdown("**Messreihe (eingefroren): Deckung und Kosten nach K**")
    _tabelle(Z["regler_tabelle"], ["K", "Netze", "Deckung Ecken (vollst. / Zufallsnetz)", "Deckung Ziehungen (vollst. / Zufallsnetz)", "Kosten ÷ Baum (vollst. / Zufallsnetz)"])
    st.markdown("**Mittelmatrix (Entwurf für den Durchschnitt der K Szenarien), eingefroren:**")
    _tabelle(Z["mittel_tabelle"], ["K", "Kosten ÷ Baum (vollst. / Zufallsnetz)", "Deckung Ecken (vollst. / Zufallsnetz)"])
    st.markdown(Z["regler_text"])

# ---- 3 ----
with t3:
    st.subheader("🔬 Wegwahl-Leiter: Baum, Mehrweg, freie Wegwahl")
    st.markdown("Gleiches Netz, vier Arten, den Verkehr zu leiten. **Baum**: ein Weg je Paar. **Mehrweg**: je Paar feste Anteile auf mehreren Wegen. **Frei**: der Weg wechselt je Matrix. **Schnitt-LP**: nur die Untergrenze, die jeder Entwurf erfüllen muss. "
                "Es gilt Schnitt-LP ≤ frei ≤ Mehrweg ≤ Baum.")
    if live_lp:
        st.plotly_chart(V.build_leiter(a_leiter.T, a_leiter.M, a_leiter.CL, a_leiter.FREI, a_leiter.frei_exakt), width="stretch", key="t3_leiter")
        kind, text = E.verdict_leiter(a_leiter.T, a_leiter.M, a_leiter.CL, a_leiter.FREI, a_leiter.frei_exakt)
        getattr(st, kind)(text)
        if a_leiter.frei_exakt:
            st.caption(f"Exakt: alle {a_leiter.ecken} Ecken der Hose-Menge (ohne Nullmatrix) wurden aufgenommen; Rechenzeit auf diesem Rechner {E.fmt(a_leiter.sekunden, 1)} Sekunden.")
        elif s.n <= C.N_EXACT_MAX:
            st.warning(f"Nach {C.EXACT_TIME_LIMIT:.0f} Sekunden abgebrochen: der Wert ist eine Untergrenze.")
        else:
            st.caption(f"Ab n = {C.N_EXACT_MAX + 1} nur Untergrenze (Pool aus Matrizen + Schnittbedingungen); der exakte Wert wird nicht live berechnet.")
    else:
        st.info(a_leiter.grund)
    st.markdown("**Messreihe (eingefroren): freie Wegwahl gegen Baum, exakt (alle Ecken)**")
    _tabelle(Z["exakt_tabelle"], ["n", "Netze", "mittlere Ersparnis ± SE", "mittlerer Aufschlag ± SE", "größte Ersparnis", "frei billiger in"])
    st.caption(Z["exakt_text"])
    st.markdown("**Messreihe (eingefroren): Obergrenze der Ersparnis mit dem Pool (nur Untergrenze der Kosten)**")
    _tabelle(Z["pool_tabelle"], ["n", "Netze (alle / ohne großen Standort)", "mittlere Ersparnis höchstens (alle / ohne)", "größte"])
    st.markdown(Z["mehrweg_text"])
    gz = Z["gegenlage"]
    st.markdown("**Gegenlage: ein Standort mit b_v ≥ Summe der übrigen**")
    st.markdown(f"In den {gz['n']} Netzen der Familie „ein großer Standort“ (Messreihe) kostete der Baum genau Σ b_i · Abstand(v, i) in {gz['gleich']} von {gz['n']}; er war ein Kürzeste-Wege-Baum um den großen Standort in {gz['sp']} von {gz['n']} und "
                f"ein Stern in {gz['stern']} von {gz['n']} (im vollständigen Graphen {gz['stern_voll']} von {gz['n_voll']}, im Zufallsnetz {gz['stern_zufall']} von {gz['n_zufall']}). "
                "Voraussetzung: symmetrischer Verkehr, b_v ≥ Summe der übrigen Obergrenzen; Beweis: die Matrix „jeder Standort sendet seine ganze Obergrenze an v“ ist zulässig und ihr Einzelentwurf ist eine Untergrenze jedes Entwurfs.")
    st.markdown("**Schwelle (eingefroren): n = 5, Obergrenzen (b_v, 1, 1, 1, 1)**")
    _tabelle(Z["schwelle_tabelle"], ["b_v", "Summe der übrigen", "Netze", "Baum teurer als frei in", "mittlerer Aufschlag in diesen Netzen"])

# ---- 4 ----
with t4:
    st.subheader("🔬 Preis der Unsicherheit")
    st.markdown("**Preis = Baum ÷ Mittel der Einzelentwürfe.** Ein Einzelentwurf wird für eine einzelne Matrix gebaut (Wissen der Matrix vorausgesetzt) und kostet Σ d · Abstand. Weil das linear in d ist, ist das Mittel der Einzelentwürfe der Einzelentwurf der "
                "**Mittelmatrix** der gezogenen Verteilung: Der Preis vergleicht den Baum mit einem Verkehr, den man im Mittel erwartet, nicht mit dem schlimmsten. Darum hängt er an der Verteilung.")
    a_preis = _preis(s.n, s.graph, s.bfam, s.seed)
    st.plotly_chart(V.build_preis(a_preis.preise), width="stretch", key="t4_preis")
    _tabelle([[C.VERT_LABEL[v], a_preis.anzahl[v], a_preis.preise[v], a_preis.kosten_mittelmatrix[v], a_preis.T] for v in C.VERTEILUNGEN], ["Verteilung", "gezogene Matrizen", "Preis", "Kosten des Entwurfs für die Mittelmatrix", "Baum"])
    kind, text = E.verdict_preis(a_preis.preise, a_preis.T)
    getattr(st, kind)(text)
    st.markdown("**Messreihe (eingefroren): Preis über n bei b = 1, vollständiger Graph**")
    st.plotly_chart(V.build_zickzack(Z["zickzack_s1"], Z["zickzack_s2"]), width="stretch", key="t4_zick")
    st.markdown(Z["preis_text"])
    _tabelle(Z["preis_tabelle"], ["Verteilung", "kleinster Zellenmittelwert", "größter Zellenmittelwert", "Zellen"])

# ---- 5 ----
with t5:
    st.subheader("🔬 Ring-Lehrfall")
    st.markdown("Ring mit n Standorten, alle Obergrenzen 1, Kosten 1 je Strecke. Der Baum ist ein Pfad (der Ring ohne eine Strecke). Bei n = 5 kennt man die Zahlen von Hand: Baum 6, freie Wegwahl 5.")
    st.slider("Zahl der Standorte im Ring", C.RING_MIN, C.RING_MAX, key="ring_slider")
    r = _ring(s.ring)
    rinst = ring_instanz(s.ring)
    _, rk, ru = tree_dp(rinst)
    st.plotly_chart(V.build_netz(rinst, rk, ru, titel=f"Ring C{s.ring}: der Baum (Pfad) und seine Kapazitäten"), width="stretch", key="t5_netz")
    f1, f2, f3 = st.columns(3)
    f1.metric("Baum", E.fmt(r.T, 2))
    f2.metric("Freie Wegwahl (exakt)", E.fmt(r.FREI, 2))
    f3.metric("Schnitt-LP (Untergrenze)", E.fmt(r.CL, 2))
    kind, text = E.verdict_ring(s.ring, r.T, r.FREI)
    getattr(st, kind)(text)
    if r.pentagramm is not None:
        st.markdown(f"**Von Hand bei n = 5:** Die Matrix „½ auf den fünf Paaren im Abstand 2“ ist zulässig (jeder Standort sendet ½ + ½ = 1). Jedes dieser Paare ist im Ring zwei Strecken entfernt, ihr Einzelentwurf kostet 5 · ½ · 2 = {E.fmt(r.pentagramm, 1)}: "
                    f"Jeder Entwurf kostet mindestens so viel, also ist die freie Wegwahl bei {E.fmt(r.FREI, 1)} optimal. Der Baum (Pfad) hat die Lasten 1, 2, 2, 1 und kostet {E.fmt(r.T, 1)}.")
    st.markdown("**Messreihe (eingefroren): Ringe n = 3 bis 8**")
    st.plotly_chart(V.build_ring_zeilen(fz["ring"]), width="stretch", key="t5_ringe")
    st.markdown(Z["ring_text"])

st.markdown("---")
st.markdown("## 🚧 Wo die Annahmen enden")
st.markdown("Symmetrischer Verkehr, lineare Kosten, erfundene Netze mit höchstens zehn Standorten und in den Messreihen zwei Graphfamilien (dazu der Ring als Lehrfall). Was darüber hinaus gilt, zeigt diese Demo nicht; Einzelheiten stehen im Ausklapper „Annahmen, Grenzen und bekannte Probleme“.")

with st.expander("🔧 Wie funktioniert das Verfahren? Rechenwege im Überblick"):
    st.markdown(
        "* **Baum:** Teilmengen-Programmierung (englisch dynamic programming) über alle Teilmengen der Standorte, Aufwand O(n · 3^n). Kontrolle: Aufzählung aller n^(n−2) Bäume (nur in den Tests).\n"
        "* **Matrizen ziehen:** S1 sättigend, S2 skaliert (Exponentialzahlen, 30-mal symmetrisch skaliert), S3 Ecke zu Zufallsgewichten (ein Lineares Programm je Matrix). Zufall: SplitMix64 (Zufalls-Seed als Eingabe, auf jeder Plattform dieselben Zufallszahlen; die Ecken zu den Gewichten der Verteilung S3 hängen am Löser und können bei Gleichständen abweichen).\n"
        "* **Aufnehmen einer Matrix:** ein Flussproblem (Lineares Programm, HiGHS über scipy); λ ist der größte Faktor, mit dem die Matrix noch durch die Kapazitäten fließt.\n"
        "* **Freie Wegwahl exakt:** alle Ecken der Hose-Menge per Qhull (scipy), dann abwechselnd: Entwurf für einige Ecken lösen, alle Ecken prüfen, verletzte Ecken hinzunehmen, bis alle aufgenommen werden.\n"
        "* **Untergrenze:** Entwurf für einige Matrizen plus alle Schnittbedingungen (n ≤ 8).\n"
        "* **Mehrweg:** Lineares Programm mit einem Einheitsfluss je Paar; die Last über die Hose-Menge ist per Dualität eingebaut.\n"
        "* **Prüfer:** Der Baum wird vor der Anzeige auf Spannbaum, Kapazität min(b(A), b(B)) und Kosten nachgerechnet; der Zielwert jedes Entwurfs wird aus den Kapazitäten neu berechnet."
    )

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/unbekannter-verkehr-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind Standorte $V$ mit Obergrenzen $b_v$ und Strecken $E$ mit Kosten $c_e$ je Einheit Kapazität. Gesucht sind Kapazitäten $u_e \ge 0$ von minimalen Kosten, die jede Matrix der Hose-Menge aufnehmen.

| Symbol | Bedeutung |
|---|---|
| $b_v$ | Obergrenze für den Gesamtverkehr von Standort $v$ |
| $d_{ij} = d_{ji}$ | Verkehr zwischen den Standorten $i$ und $j$ (symmetrisch) |
| $\mathcal D$ | Menge der zulässigen Matrizen (Hose-Menge) |
| $c_e,\ u_e$ | Kosten je Einheit und gewählte Kapazität der Strecke $e$ |
| $b(S)$ | Summe der Obergrenzen $b_v$ über die Standorte in $S$ |
| $A_e,\ B_e$ | die beiden Seiten des Baums nach Entfernen der Kante $e$ |
| $\lambda$ | größter Faktor, mit dem eine Matrix noch durch den Entwurf passt |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/unbekannter-verkehr-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(X.MATHE_WEITERE)
    for beschriftung, formel in X.MATHE_BLOECKE:
        st.markdown(beschriftung)
        st.markdown(f"$$\n{formel}\n$$")          # je Display-Gleichung ein eigener $$-Block
    st.markdown(X.MATHE_SKIZZE)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(X.GRENZEN)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
