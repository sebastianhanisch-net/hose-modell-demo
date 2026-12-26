"""Auswertung: Einstellungen, Rechenläufe je Experiment und die Verdikte (reine Funktionen `verdict_*(...) -> (Art, Text)`).

Jede Zahl in einem Verdikt wird aus der aktuellen Einstellung gerechnet, nie aus einer gespeicherten Zahl. Die eingefrorenen Messreihen (hos_frozen.json) stehen
daneben und sind als solche gekennzeichnet. Bezugsgrößen (Linie-Regel): Ersparnis = 1 − Neu ÷ Alt, Aufschlag = Alt ÷ Neu − 1; hier Alt = Baum, Neu = freier Entwurf."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import hos_constants as C
from hos_baum import baum_ist_spannbaum, extreme_matrix, seiten, trenn_matrix, tree_dp
from hos_instanzen import Instanz, apsp, b_dominiert, gen, pair_dist, pairs_of, ring_instanz
from hos_lp import cut_lp, cut_rows, deckung, design_for_matrices, free_exact, free_pool, splittable_lp
from hos_matrizen import hose_ok, preis_der_unsicherheit, ziehe
from hos_rng import SplitMix64
from hos_tables import aufschlag, ersparnis, gleich


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    graph: str = C.DEFAULT_GRAPH
    bfam: str = C.DEFAULT_BFAM
    seed: int = C.DEFAULT_SEED
    dist1: str = "S1"
    nmat: int = C.DEFAULT_N_MATRIZEN
    cut: int = C.DEFAULT_CUT
    k: int = C.DEFAULT_K
    variante: str = "szenarien"
    dist2: str = "S1"
    ring: int = C.DEFAULT_RING


def fmt(x: float, d: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{d}f}".replace(".", ",")


def pct(x: float, d: int = 1) -> str:
    """Anteil (0 bis 1) als Prozentzahl mit Dezimalkomma."""
    return f"{fmt(100.0 * x, d)} %"


def instanz_von(n: int, graph: str, bfam: str, seed: int) -> Instanz:
    return gen(n, graph, bfam, seed)


# ====================================================================================================== Experiment 1: Baum und Gegenprobe
@dataclass
class BaumAnalyse:
    inst: Instanz
    kosten: float
    kanten: list
    u: np.ndarray
    side: dict
    caps: np.ndarray
    max_last: np.ndarray
    nmat: int
    n_viol: int
    k_erreicht: int
    extrem: list
    dom: int | None
    schranke: float | None
    gleich_schranke: bool | None
    ist_sp_baum: bool | None
    ist_stern: bool | None
    probleme: list = field(default_factory=list)


def validiere_baum(inst: Instanz, kanten, u, kosten: float) -> list:
    """Prüfer vor der Anzeige (DEMO-PLAYBOOK §1d): Spannbaum, Kapazität = min(b(A), b(B)) je Kante aus den Seiten neu gerechnet, Kosten neu gerechnet."""
    probleme = []
    if not baum_ist_spannbaum(inst, kanten):
        probleme.append("Das Ergebnis ist kein Spannbaum.")
        return probleme
    side = seiten(inst, kanten)
    B = int(inst.b.sum())
    for k in kanten:
        bs = int(sum(inst.b[v] for v in side[k]))
        if abs(u[k] - min(bs, B - bs)) > 1e-9:
            probleme.append(f"Kapazität der Kante {k} weicht von min(b(A), b(B)) ab.")
    neu = float(sum(inst.c[k] * min(int(sum(inst.b[v] for v in side[k])), B - int(sum(inst.b[v] for v in side[k]))) for k in kanten))
    if abs(neu - kosten) > 1e-7 * max(1.0, kosten):
        probleme.append("Die Kosten des Baums stimmen nicht mit der Summe c · min(b(A), b(B)) überein.")
    return probleme


def _tree_dist_from(inst: Instanz, kanten, v: int) -> np.ndarray:
    adj = {x: [] for x in range(inst.n)}
    for k in kanten:
        i, j = inst.edges[k]
        adj[i].append((j, inst.c[k]))
        adj[j].append((i, inst.c[k]))
    dist = np.full(inst.n, np.inf)
    dist[v] = 0.0
    st = [v]
    while st:
        x = st.pop()
        for y, w in adj[x]:
            if dist[y] == np.inf:
                dist[y] = dist[x] + w
                st.append(y)
    return dist


def analyse_baum(s: Settings) -> BaumAnalyse:
    inst = instanz_von(s.n, s.graph, s.bfam, s.seed)
    kosten, kanten, u = tree_dp(inst)
    probleme = validiere_baum(inst, kanten, u, kosten)
    side = seiten(inst, kanten)
    S = trenn_matrix(inst, kanten, side)
    caps = np.array([u[k] for k in kanten])
    nmat = min(s.nmat, 500) if s.dist1 == "S3" else s.nmat
    D = ziehe(inst, s.dist1, nmat, SplitMix64(s.seed + C.OFFSET_MATRIZEN))
    loads = D @ S.T if len(D) else np.zeros((0, len(kanten)))
    max_last = loads.max(axis=0) if len(D) else np.zeros(len(kanten))
    n_viol = int(np.sum((loads > caps + 1e-9).any(axis=1))) if len(D) else 0
    k_erreicht = int(np.sum(max_last >= caps - 1e-9))
    extrem = []
    for row, k in enumerate(kanten):
        M = extreme_matrix(inst, side[k])
        last = float(S[row] @ M)
        extrem.append(dict(kante=k, a=sorted(side[k]), kap=float(u[k]), last=last, zulaessig=hose_ok(inst, M), matrix=M))
    dom = b_dominiert(inst)
    schranke = gl = sp = stern = None
    if dom is not None:
        Dm = apsp(inst.n, inst.edges, inst.c)
        schranke = float(sum(int(inst.b[i]) * Dm[dom, i] for i in range(inst.n) if i != dom))
        gl = bool(abs(kosten - schranke) <= 1e-9 * max(1.0, schranke))
        td = _tree_dist_from(inst, kanten, dom)
        sp = bool(np.all(np.abs(td - Dm[dom]) <= 1e-9 * np.maximum(1.0, Dm[dom])))
        stern = bool(all(dom in inst.edges[k] for k in kanten))
    return BaumAnalyse(inst, kosten, kanten, u, side, caps, max_last, nmat, n_viol, k_erreicht, extrem, dom, schranke, gl, sp, stern, probleme)


def verdict_gegenprobe(nmat: int, n_viol: int, k_erreicht: int, n_kanten: int):
    if n_viol > 0:
        return "error", f"Fehler: {n_viol} von {nmat} gezogenen Matrizen verletzen die Kapazität des Baums. Das darf nach dem Aufbau nicht vorkommen."
    text = f"Von {nmat} gezogenen Matrizen verletzte keine die Kapazität des Baums; bei {k_erreicht} von {n_kanten} Baumkanten wurde die Kapazität genau erreicht."
    if k_erreicht < n_kanten:
        text += " Die übrigen Kanten wurden in dieser Ziehung nie ausgereizt. Dass sie nie überlastet werden, folgt aus dem Aufbau (Abschnitt „So funktioniert das Hose-Modell“), nicht aus der Ziehung."
    return "success", text


def verdict_kuerzen(cut: int, n_kanten: int, n_verletzt: int, faktor: float):
    """Wird jede Baumkante einzeln um `cut` Prozent gekürzt, steigt die Last ihrer Extremmatrix auf `faktor` mal die gekürzte Kapazität."""
    if n_kanten == 0:
        return "info", "Mit nur einem Standort gibt es keine Baumkante."
    return "info", (f"Wird eine Baumkante um {cut} % gekürzt, verletzt ihre Extremmatrix (die kleinere Seite sendet alles zur größeren) sie: "
                    f"die Last beträgt dann {pct(faktor, 1)} der gekürzten Kapazität. Das gilt für {n_verletzt} von {n_kanten} Baumkanten.")


def verdict_satz(dom, bv, rest, schranke, kosten, gleich_schranke, ist_sp_baum, ist_stern):
    """Satz zur Gegenlage: ist b_v ≥ Summe der übrigen b_i, kostet der Baum genau Σ b_i · Abstand(v, i)."""
    if dom is None:
        return "info", "Kein Standort kann so viel Verkehr aufnehmen wie alle anderen zusammen (b_v ≥ Summe der übrigen): der Satz zur Gegenlage greift hier nicht."
    if not gleich_schranke:
        return "error", f"Fehler: Der Baum kostet {fmt(kosten)}, die Untergrenze des Satzes ist {fmt(schranke)}."
    form = "ein Kürzeste-Wege-Baum um den großen Standort" if ist_sp_baum else "kein Kürzeste-Wege-Baum um den großen Standort"
    stern = " und sogar ein Stern" if ist_stern else (", aber kein Stern" if ist_sp_baum else "")
    return "success", (f"Standort {dom + 1} darf {bv} aufnehmen, alle übrigen zusammen {rest}: Seine Obergrenze reicht für alle. Dann ist die Matrix „jeder Standort sendet seine ganze Obergrenze an Standort {dom + 1}“ zulässig, "
                       f"und jeder Entwurf kostet mindestens {fmt(schranke)}. Der Baum kostet genau das ({fmt(kosten)}): Hier ist der Baum auch bei freier Wegwahl der billigste. In dieser Instanz ist er {form}{stern}.")


# ====================================================================================================== Experiment 3: Leiter der Wegwahl
@dataclass
class LeiterAnalyse:
    inst: Instanz
    T: float
    M: float | None
    CL: float | None
    FREI: float | None
    frei_exakt: bool
    POOL: float | None
    ecken: int
    sekunden: float
    grund: str = ""


def analyse_leiter(s: Settings) -> LeiterAnalyse:
    import time

    inst = instanz_von(s.n, s.graph, s.bfam, s.seed)
    T = tree_dp(inst)[0]
    if inst.n > C.N_LP_MAX:
        return LeiterAnalyse(inst, T, None, None, None, False, None, 0, 0.0, f"Ab n = {C.N_LP_MAX + 1} werden die Linearen Programme nicht live gerechnet (nur der Baum).")
    t0 = time.monotonic()
    M = splittable_lp(inst)[0]
    cuts = cut_rows(inst)
    CL = cut_lp(inst, cuts)[0]
    if inst.n <= C.N_EXACT_MAX:
        ex = free_exact(inst, s.seed + C.OFFSET_POOL, time_limit=C.EXACT_TIME_LIMIT)
        return LeiterAnalyse(inst, T, M, CL, ex["cost"], bool(ex["exakt"]), ex["pool_cost"], ex["ecken"], time.monotonic() - t0)
    fr = free_pool(inst, SplitMix64(s.seed + C.OFFSET_POOL), cuts)
    return LeiterAnalyse(inst, T, M, CL, fr["cost"], False, fr["cost"], 0, time.monotonic() - t0)


def verdict_leiter(T: float, M: float, CL: float, FREI: float, exakt: bool):
    """Verdikt der Wegwahl-Leiter für eine Instanz. FREI ist der exakte freie Entwurf (exakt) oder nur eine Untergrenze (Pool + Schnitte)."""
    teile = []
    kind = "info"
    if M < T * (1 - 1e-6):
        teile.append(f"Auffällig: Die feste aufgeteilte Wegwahl (Mehrweg, {fmt(M)}) ist billiger als der Baum ({fmt(T)}). Das wäre ein Gegenbeispiel zur Zählung dieser Demo. Solche Netze gibt es (Goyal, Olver und Shepherd 2013), in den Messreihen kam keines vor.")
        kind = "warning"
    elif gleich(M, T, 1e-7):
        teile.append(f"Feste Wegwahl (ein Weg oder feste Anteile je Paar): Der Baum ({fmt(T)}) und der beste Entwurf mit festen Anteilen (Mehrweg) kosten gleich.")
    else:
        teile.append(f"Mehrweg kostet {fmt(M)}, der Baum {fmt(T)}.")
    if exakt:
        if gleich(FREI, T, 1e-7):
            teile.append(f"Bei freier Wegwahl (der Weg darf je Matrix wechseln) kostet der beste Entwurf ebenfalls {fmt(FREI)}. In dieser Instanz spart die freie Wegwahl nichts gegenüber dem Baum (Baum = frei).")
            kind = "success" if kind != "warning" else kind
        else:
            teile.append(f"Bei freier Wegwahl kostet der beste Entwurf {fmt(FREI)}: Ersparnis = 1 − frei ÷ Baum = {pct(ersparnis(FREI, T))}; "
                         f"der Baum ist um {pct(aufschlag(T, FREI))} teurer (Aufschlag = Baum ÷ frei − 1).")
            kind = "info" if kind != "warning" else kind
    else:
        if gleich(FREI, T, 1e-7):
            teile.append(f"Die Untergrenze des freien Entwurfs ({fmt(FREI)}) und der Baum kosten gleich; der exakte freie Wert liegt dazwischen, ist also auch gleich dem Baum.")
        else:
            teile.append(f"Der freie Entwurf kostet mindestens {fmt(FREI)} (Untergrenze: Pool aus einigen Matrizen plus Schnittbedingungen, nicht exakt). "
                         f"Die Ersparnis gegen den Baum ist damit höchstens {pct(ersparnis(FREI, T))}; der Aufschlag des Baums höchstens {pct(aufschlag(T, FREI))}.")
    return kind, " ".join(teile)


# ====================================================================================================== Experiment 2: Szenarien statt Menge
@dataclass
class SzenarienAnalyse:
    inst: Instanz
    T: float
    kosten: float
    ratio: float
    deck_ecken: float
    deck_ziehung: float
    lam_ecken: float
    lam_ziehung: float
    n_test: int
    n_szenarien: int


def analyse_szenarien(s: Settings) -> SzenarienAnalyse | None:
    """Entwurf für K gezogene Szenarien (Verteilung dist2); Deckung gegen frische Ecken (S3) und frische Ziehungen derselben Verteilung wie die Szenarien."""
    inst = instanz_von(s.n, s.graph, s.bfam, s.seed)
    if inst.n > C.N_LP_MAX:
        return None
    T = tree_dp(inst)[0]
    scen = ziehe(inst, s.dist2, s.k, SplitMix64(s.seed + C.OFFSET_SZENARIEN))
    rt = SplitMix64(s.seed + C.OFFSET_TEST)
    test_v = ziehe(inst, "S3", C.N_TEST, rt)
    test_z = ziehe(inst, s.dist2, C.N_TEST, rt)
    if s.variante == "mittelmatrix":
        mats, cuts = [scen.mean(axis=0)], None
    else:
        mats, cuts = list(scen), (cut_rows(inst) if s.variante == "mit_schnitten" else None)
    kosten, u = design_for_matrices(inst, mats, cuts)
    dv, lv = deckung(inst, u, test_v)
    dz, lz = deckung(inst, u, test_z)
    return SzenarienAnalyse(inst, T, kosten, kosten / T, dv, dz, lv, lz, C.N_TEST, s.k)


def verdict_szenarien(K: int, variante: str, ratio: float, deck_ecken: float, deck_ziehung: float, lam_ecken: float, n_test: int, exakt_ratio: float | None):
    """Verdikt zum Szenarien-Entwurf. `exakt_ratio` = exakter freier Entwurf ÷ Baum (nur wenn berechnet), sonst None."""
    diff = deck_ziehung - deck_ecken
    name = {"szenarien": f"Der Entwurf für {K} gezogene Szenarien", "mit_schnitten": f"Der Entwurf für {K} gezogene Szenarien plus Schnittbedingungen",
            "mittelmatrix": f"Der Entwurf für die Mittelmatrix von {K} Szenarien"}[variante]
    teile = []
    if deck_ecken >= 1 - 1e-12:
        kind = "success"
        teile.append(f"{name} nahm alle {n_test} frischen Hose-Ecken auf. Das beweist nicht, dass er jede zulässige Matrix aufnimmt: geprüft wurden nur diese {n_test}.")
    else:
        kind = "warning"
        teile.append(f"{name} nahm nur {pct(deck_ecken)} der {n_test} frischen Hose-Ecken auf (kleinstes λ = {fmt(lam_ecken)}: bei der schlimmsten dieser Matrizen fließt nur das {fmt(lam_ecken)}-Fache des Verkehrs).")
    teile.append(f"Er kostet {pct(ratio)} des Baums.")
    if ratio < 1 - 1e-9 and deck_ecken < 1 - 1e-12:
        teile.append("Die niedrigeren Kosten sind kein Gewinn, sondern fehlende Deckung.")
        if exakt_ratio is not None and ratio < exakt_ratio - 1e-9:
            teile.append(f"Er liegt sogar unter dem Wert des exakten freien Entwurfs ({pct(exakt_ratio)} des Baums); ein Entwurf unter diesem Wert kann nicht jede Matrix aufnehmen.")
    teile.append(_satz_eigene_verteilung(deck_ziehung, diff))
    return kind, " ".join(teile)


def _satz_eigene_verteilung(deck_ziehung: float, diff: float) -> str:
    """Satz zum Vergleich Ziehungen − Ecken (diff in Anteilen). Vorzeichen und Betrag bestimmen den Zweig: unter 5 Prozentpunkten „nur“, ab 20 „deutlich“;
    ein negativer Unterschied heißt, dass die Prüfung an der eigenen Verteilung strenger war als die an den Ecken (sie schönt dann nicht)."""
    anfang = f"Gegen frische Ziehungen aus derselben Verteilung wie die Szenarien waren es {pct(deck_ziehung)}"
    betrag = abs(diff) + 1e-9                    # Ränder (0,05 und 0,2) gehören zum stärkeren Zweig, auch bei Rundungsfehlern der Gleitkommazahlen
    pp = fmt(100 * abs(diff), 1)
    if betrag < 0.05:
        return f"{anfang}: die Prüfung an der eigenen Verteilung ändert hier nur um {pp} Prozentpunkte."
    if diff > 0:
        wirkung = "schönt hier deutlich" if betrag >= 0.2 else "schönt hier etwas"
        return f"{anfang}, also {pp} Prozentpunkte mehr: die Prüfung an der eigenen Verteilung {wirkung}."
    wirkung = "war hier deutlich strenger als die an den Ecken" if betrag >= 0.2 else "war hier etwas strenger als die an den Ecken"
    return f"{anfang}, also {pp} Prozentpunkte weniger: die Prüfung an der eigenen Verteilung {wirkung}; sie schönt hier nicht."


# ====================================================================================================== Experiment 4: Preis der Unsicherheit
@dataclass
class PreisAnalyse:
    inst: Instanz
    T: float
    preise: dict
    anzahl: dict
    teuerster: dict
    kosten_mittelmatrix: dict


def analyse_preis(s: Settings) -> PreisAnalyse:
    inst = instanz_von(s.n, s.graph, s.bfam, s.seed)
    T = tree_dp(inst)[0]
    rm = SplitMix64(s.seed + C.OFFSET_MATRIZEN + 1)
    dpc = pair_dist(inst)
    preise, teuer, kmm = {}, {}, {}
    for v in C.VERTEILUNGEN:
        r = preis_der_unsicherheit(inst, T, ziehe(inst, v, C.PREIS_ANZAHL[v], rm), dpc)
        preise[v], teuer[v], kmm[v] = r["preis"], r["teuerster"], r["kosten_mittelmatrix"]
    return PreisAnalyse(inst, T, preise, dict(C.PREIS_ANZAHL), teuer, kmm)


def verdict_preis(preise: dict, T: float):
    """Der Preis der Unsicherheit (Baum ÷ Mittel der Einzelentwürfe) je Verteilung; er hängt an der Verteilung, wenn sie sich um mehr als 0,05 unterscheiden."""
    lo, hi = min(preise.values()), max(preise.values())
    teile = [f"Baum ÷ Mittel der Einzelentwürfe: S1 {fmt(preise['S1'])}, S2 {fmt(preise['S2'])}, S3 {fmt(preise['S3'])}."]
    if hi - lo > 0.05:
        teile.append(f"Die Zahl hängt an der gezogenen Verteilung (Spanne {fmt(hi - lo)}): „der Preis ist x“ ohne Verteilung ist keine Aussage.")
        kind = "warning"
    else:
        teile.append(f"In dieser Einstellung unterscheiden sich die drei Verteilungen um höchstens {fmt(hi - lo)}; das gilt nur für diese Einstellung, nicht allgemein.")
        kind = "info"
    return kind, " ".join(teile)


# ====================================================================================================== Experiment 5: Ring
@dataclass
class RingAnalyse:
    n: int
    T: float
    CL: float
    FREI: float
    M: float
    ecken: int
    pentagramm: float | None


def analyse_ring(n: int) -> RingAnalyse:
    inst = ring_instanz(n)
    T = tree_dp(inst)[0]
    CL = cut_lp(inst)[0]
    M = splittable_lp(inst)[0]
    ex = free_exact(inst, 31 + n, time_limit=C.EXACT_TIME_LIMIT)
    pent = None
    if n == 5:
        P = pairs_of(5)
        d = np.array([0.5 if (j - i) in (2, 3) else 0.0 for i, j in P])
        pent = float(d @ pair_dist(inst))
    return RingAnalyse(n, T, CL, ex["cost"], M, ex["ecken"], pent)


def verdict_ring(n: int, T: float, FREI: float):
    if gleich(FREI, T, 1e-9):
        return "info", f"Ring mit {n} Standorten, alle Obergrenzen 1, Kosten 1 je Strecke: Baum und freie Wegwahl kosten gleich ({fmt(T, 1)}). Beobachtung an den Ringen n = 3 bis 8, kein Satz."
    return "success", (f"Ring mit {n} Standorten: Baum {fmt(T, 1)}, freie Wegwahl {fmt(FREI, 1)}. Ersparnis = 1 − frei ÷ Baum = {pct(ersparnis(FREI, T))}, "
                       f"Aufschlag des Baums = Baum ÷ frei − 1 = {pct(aufschlag(T, FREI))}. Beobachtung an den Ringen n = 3 bis 8, kein Satz.")
