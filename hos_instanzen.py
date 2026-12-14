"""Erfundene Netze (Instanzen) für das Hose-Modell: Standorte, Strecken, Kosten und Obergrenzen b_v.

Ein Netz hat n Standorte auf einem ganzzahligen Raster 0..99, Strecken mit Kosten je Einheit Kapazität (euklidische Länge, bei einem Ring 1)
und je Standort eine Obergrenze b_v (ganzzahlig) für den Gesamtverkehr dieses Standorts. Nichts hier stammt aus einem echten Netz.

Graph `voll`: jede Strecke ist möglich. `zufall`: jede Strecke mit Wahrscheinlichkeit ½, bis der Graph zusammenhängt. `ring`: Ring C_n, Kosten 1.
b-Familie `einheit`: alle 1. `gemischt`: je Standort 1 bis 5. `ein_grosser`: ein Standort n − 1, alle übrigen 1.
Zufall: SplitMix64 (hos_rng), nie Python-`random` oder `hash()`."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from hos_rng import SplitMix64

GRAPHEN = ("voll", "zufall", "ring")
BFAMILIEN = ("einheit", "gemischt", "ein_grosser")


@lru_cache(maxsize=None)
def pairs_of(n: int) -> tuple:
    """Alle ungeordneten Paare (i, j), i < j, in fester Reihenfolge: die Spalten einer Verkehrsmatrix."""
    return tuple((i, j) for i in range(n) for j in range(i + 1, n))


@lru_cache(maxsize=None)
def _incidence(n: int) -> np.ndarray:
    P = pairs_of(n)
    A = np.zeros((n, len(P)))
    for p, (i, j) in enumerate(P):
        A[i, p] = 1.0
        A[j, p] = 1.0
    A.setflags(write=False)
    return A


def incidence(n: int) -> np.ndarray:
    """Zeilensummen-Matrix A (n x Paare): (A d)_v = Verkehr, den Standort v sendet und empfängt."""
    return _incidence(n)


def connected(n: int, edges) -> bool:
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in edges:
        par[find(a)] = find(b)
    return len({find(i) for i in range(n)}) == 1


class Instanz:
    """Ein Netz: n Standorte, b (ganzzahlige Obergrenzen), Strecken `edges` (i < j) mit Kosten c je Einheit Kapazität."""

    def __init__(self, n, b, edges, c, pts=None, graph="", bfam="", seed=0):
        self.n = int(n)
        self.b = np.asarray(b, dtype=int)
        self.edges = tuple((int(i), int(j)) for i, j in edges)
        self.c = np.asarray(c, dtype=float)
        self.pts = tuple(pts) if pts is not None else tuple((50.0 + 45.0 * math.cos(2 * math.pi * i / self.n), 50.0 + 45.0 * math.sin(2 * math.pi * i / self.n)) for i in range(self.n))
        self.graph = graph
        self.bfam = bfam
        self.seed = int(seed)
        if len(self.b) != self.n or len(self.c) != len(self.edges):
            raise ValueError("Länge von b oder c passt nicht")
        if any(not (0 <= i < j < self.n) for i, j in self.edges):
            raise ValueError("Strecken müssen i < j innerhalb 0..n-1 haben")
        if self.n >= 2 and not connected(self.n, self.edges):
            raise ValueError("Das Netz hat keine Strecken, die alle Standorte verbinden (kein Spannbaum möglich)")

    @property
    def m(self) -> int:
        return len(self.edges)

    @property
    def pairs(self) -> tuple:
        return pairs_of(self.n)

    @property
    def total_b(self) -> int:
        return int(self.b.sum())

    def mit_b(self, b) -> "Instanz":
        """Dasselbe Netz mit anderen Obergrenzen."""
        return Instanz(self.n, b, self.edges, self.c, self.pts, self.graph, "eigen", self.seed)

    def edge_index(self) -> dict:
        idx = {}
        for k, (i, j) in enumerate(self.edges):
            idx[(i, j)] = k
            idx[(j, i)] = k
        return idx


def ring_kanten(n: int) -> tuple:
    return tuple(sorted({tuple(sorted((i, (i + 1) % n))) for i in range(n)}))


def gen(n: int, graph: str, bfam: str, seed: int) -> Instanz:
    """Erzeuger der Instanzen (SplitMix64, `seed` = Zufalls-Seed). Gleicher Zufalls-Seed gibt auf jedem Rechner dasselbe Netz."""
    if graph not in GRAPHEN or bfam not in BFAMILIEN:
        raise ValueError(f"unbekannte Familie: {graph}/{bfam}")
    if n < 2:
        raise ValueError("mindestens zwei Standorte")
    r = SplitMix64(seed)
    if graph == "ring":
        pts = None
    else:
        pts = [(r.below(100), r.below(100)) for _ in range(n)]
    if bfam == "einheit":
        b = [1] * n
    elif bfam == "gemischt":
        b = [1 + r.below(5) for _ in range(n)]
    else:
        b = [1] * n
        b[r.below(n)] = max(1, n - 1)
    allp = pairs_of(n)
    if graph == "voll":
        edges = list(allp)
    elif graph == "ring":
        edges = list(ring_kanten(n))
    else:
        while True:
            edges = [e for e in allp if r.random() < 0.5]
            if connected(n, edges):
                break
    if graph == "ring":
        c = [1.0] * len(edges)
    else:
        c = [math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) for i, j in edges]
    return Instanz(n, b, edges, c, pts, graph, bfam, seed)


def ring_instanz(n: int, b=None) -> Instanz:
    """Ring C_n mit Einheitskosten, Obergrenzen b (Standard: alle 1); kein Zufall."""
    return Instanz(n, [1] * n if b is None else b, ring_kanten(n), [1.0] * len(ring_kanten(n)), None, "ring", "einheit", 0)


def apsp(n: int, edges, length) -> np.ndarray:
    """Kürzeste Wege zwischen allen Standorten (Floyd-Warshall) bei Streckenlängen `length`."""
    D = np.full((n, n), np.inf)
    np.fill_diagonal(D, 0.0)
    for (a, b), x in zip(edges, length):
        D[a, b] = min(D[a, b], x)
        D[b, a] = min(D[b, a], x)
    for k in range(n):
        D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D


def pair_dist(inst: Instanz, length=None) -> np.ndarray:
    """Kürzester Abstand (Kosten je Einheit) je Paar, in der Reihenfolge `pairs_of(n)`."""
    D = apsp(inst.n, inst.edges, inst.c if length is None else length)
    return np.array([D[i, j] for i, j in inst.pairs])


def b_dominiert(inst: Instanz):
    """Index des Standorts mit b_v >= Summe der übrigen b_i, sonst None (Satz über die Gegenlage, README)."""
    v = int(np.argmax(inst.b))
    if int(inst.b[v]) >= int(inst.b.sum()) - int(inst.b[v]):
        return v
    return None
