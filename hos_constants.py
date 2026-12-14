"""Konstanten: Regler-Grenzen, feste Annahmen, Zufalls-Seed-Rollen, Farben und Voreinstellungen.

Rechenaufwand am Regler-Maximum (DEMO-PLAYBOOK §1c): Baum-DP O(3^n · n) (n ≤ 10), Schnitt-LP 2^(n-1) - 1 Zeilen (n ≤ 8), Mehrweg-LP n(n-1)/2 Flüsse je Strecke (n ≤ 8),
Pool-Entwurf höchstens rund 30 Runden à 80 Fluss-LPs (n ≤ 8), exakter freier Entwurf alle Ecken der Hose-Menge (n ≤ 6: bis rund 800 Fluss-LPs je Runde)."""

# --- Netz ----------------------------------------------------------------------------------------------------------------------------------
N_MIN, N_MAX, DEFAULT_N = 3, 10, 6          # Baum-DP und Preis rechnen bis n = 10
N_LP_MAX = 8                                # Schnitt-LP, Mehrweg, Pool und Szenarien-Entwurf: höchstens n = 8
N_EXACT_MAX = 6                             # exakter freier Entwurf (alle Ecken): höchstens n = 6 live, n = 7 eingefroren
N_EXACT_FROZEN = 7
EXACT_TIME_LIMIT = 10.0                     # Sekunden; danach „Untergrenze“ statt „exakt“ (die Verdikte hängen nicht an der Wanduhr)
SEED_MAX, DEFAULT_SEED = 999999, 7
GRAPHEN = ("voll", "zufall", "ring")
GRAPH_LABEL = {"voll": "vollständig (jede Strecke möglich)", "zufall": "Zufallsnetz (Strecke mit Wahrscheinlichkeit ½)", "ring": "Ring (Kosten 1 je Strecke)"}
BFAMILIEN = ("einheit", "gemischt", "ein_grosser")
BFAM_LABEL = {"einheit": "alle gleich (b = 1)", "gemischt": "gemischt (b von 1 bis 5)", "ein_grosser": "ein großer Standort (b = n − 1, übrige 1)"}
DEFAULT_GRAPH, DEFAULT_BFAM = "voll", "gemischt"

# --- Matrizen und Experimente ---------------------------------------------------------------------------------------------------------------
VERTEILUNGEN = ("S1", "S2", "S3")
VERT_LABEL = {
    "S1": "S1 sättigend (zufällige Paarfolge, jedes Paar nimmt so viel wie möglich)",
    "S2": "S2 skaliert (positive Zufallsmatrix, auf die Obergrenzen skaliert)",
    "S3": "S3 Ecke (extremste Matrix zu Zufallsgewichten)",
}
VERT_KURZ = {"S1": "S1 sättigend", "S2": "S2 skaliert", "S3": "S3 Ecke"}
N_MATRIZEN_MIN, N_MATRIZEN_MAX, DEFAULT_N_MATRIZEN = 50, 2000, 400
CUT_MIN, CUT_MAX, DEFAULT_CUT = 1, 50, 10   # Prozent, um die eine Baumkante gekürzt wird
K_MIN, K_MAX, DEFAULT_K = 1, 16, 4          # Zahl der Szenarien
VARIANTEN = ("szenarien", "mit_schnitten", "mittelmatrix")
VARIANTE_LABEL = {
    "szenarien": "Entwurf für die K Szenarien",
    "mit_schnitten": "Szenarien + Schnittbedingungen",
    "mittelmatrix": "Entwurf für die Mittelmatrix der K Szenarien",
}
N_TEST = 40                                 # frische Prüfmatrizen je Art (Ecken, Ziehungen)
RING_MIN, RING_MAX, DEFAULT_RING = 3, 6, 5
RING_FROZEN = (7, 8)
PREIS_ANZAHL = {"S1": 400, "S2": 200, "S3": 60}   # gezogene Matrizen je Verteilung bei der Preisrechnung
PREIS_N_ANZEIGE = 6                         # größtes n der eingefrorenen Preis-über-n-Reihe: 5 bis 10

# --- Zufalls-Seed-Rollen (kein Seed in zwei Rollen) ---------------------------------------------------------------------------------------
# Oberfläche und Voreinstellungen: 0 bis 8999; Abstimmen (Voreinstellung wählen, Probeläufe): 9000 bis 99999; Messen (eingefrorene Tabellen): ab 100000.
SEED_UI_MAX = 8999
SEED_ABSTIMM = 9000
SEED_MESS = {"leiter": 100000, "exakt": 200000, "preis_n": 300000, "regler_k": 400000, "schwelle": 500000, "gegenprobe": 600000}
# Abgeleitete Ströme je Instanz-Zufalls-Seed: Matrizen, Pool, frische Prüfmatrizen, Szenarien (nie derselbe Strom wie das Netz)
OFFSET_MATRIZEN, OFFSET_POOL, OFFSET_TEST, OFFSET_SZENARIEN = 10_000_000, 20_000_000, 30_000_000, 40_000_000

# --- Darstellung ---------------------------------------------------------------------------------------------------------------------------
COLOR_TREE = "#2F6B65"
COLOR_FREE = "#c0504d"
COLOR_OTHER = "rgba(150,150,150,0.55)"
COLOR_LINE = "#4c78a8"
COLOR_WARN = "#d98c2b"

# --- Voreinstellungen ----------------------------------------------------------------------------------------------------------------------
# Jeder Eintrag setzt jeden Regler (apply_preset); fehlende Schlüssel meinen den Standardwert (SETTING_SPECS).
_BASIS = {"dist1": "S1", "nmat": DEFAULT_N_MATRIZEN, "cut": DEFAULT_CUT, "k": DEFAULT_K, "variante": "szenarien", "dist2": "S1", "ring": DEFAULT_RING}
PRESETS = {
    "Zufällige Standorte (Voreinstellung)": {**_BASIS, "n": DEFAULT_N, "graph": "voll", "bfam": "gemischt", "seed": DEFAULT_SEED},
    "Ring C5 (Handbeispiel)": {**_BASIS, "n": 5, "graph": "ring", "bfam": "einheit", "seed": 1},
    "Ein großer Standort": {**_BASIS, "n": DEFAULT_N, "graph": "voll", "bfam": "ein_grosser", "seed": DEFAULT_SEED},
    "Falle: Mittelmatrix (K = 16)": {**_BASIS, "n": DEFAULT_N, "graph": "voll", "bfam": "gemischt", "seed": DEFAULT_SEED, "k": 16, "variante": "mittelmatrix"},
}
PRESET_HELP = {
    "Zufällige Standorte (Voreinstellung)": "Sechs erfundene Standorte mit zufälligen Obergrenzen (1 bis 5), jede Strecke möglich. Der Zufalls-Seed ist so gewählt, dass die freie Wegwahl billiger ist als der Baum.",
    "Ring C5 (Handbeispiel)": "Fünf Standorte im Ring, Obergrenze 1, Kosten 1 je Strecke: von Hand nachrechenbar (Baum 6, freie Wegwahl 5).",
    "Ein großer Standort": "Ein Standort darf so viel Verkehr aufnehmen wie alle anderen zusammen: Baum und freie Wegwahl kosten dasselbe.",
    "Falle: Mittelmatrix (K = 16)": "Der Entwurf für die Mittelmatrix von 16 gezogenen Szenarien ist billig, nimmt aber fast keine frische Extremmatrix auf.",
}
