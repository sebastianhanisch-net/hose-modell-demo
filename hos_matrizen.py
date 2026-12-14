"""Verkehrsmatrizen des Hose-Modells: die Menge der zulässigen Matrizen, ihre Ecken und drei Arten, Matrizen zu ziehen.

Eine Matrix ist ein Vektor d über die Paare i < j (symmetrisch: d_ij = d_ji ≥ 0). Zulässig (Hose-Menge) heißt: für jeden Standort v ist die Summe der
Einträge seiner Paare höchstens b_v. Ziehverteilungen:
 S1 sättigend: Paare in zufälliger Reihenfolge, jedes Paar nimmt so viel, wie beide Standorte noch haben (ganzzahlig, meist am Rand der Menge).
 S2 skaliert: positive Zufallsmatrix (Exponentialzahlen), symmetrisch so skaliert, dass die Zeilensummen etwa b sind (innere Punkte).
 S3 Ecke: die Ecke der Hose-Menge zu zufälligen Gewichten (Ecken sind die für den Entwurf kritischen Matrizen: nimmt ein Entwurf alle Ecken auf, nimmt er die ganze Menge auf)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from hos_instanzen import Instanz, incidence, pairs_of
from hos_rng import SplitMix64

VERTEILUNGEN = ("S1", "S2", "S3")


def hose_ok(inst: Instanz, d, tol: float = 1e-7) -> bool:
    d = np.asarray(d, float)
    return bool(np.all(d >= -tol) and np.all(incidence(inst.n) @ d <= inst.b + tol))


def hose_vertex(inst: Instanz, w) -> np.ndarray:
    """Ecke der Hose-Menge, die w · d maximiert (lineares Programm, HiGHS)."""
    r = linprog(-np.asarray(w, float), A_ub=incidence(inst.n), b_ub=inst.b.astype(float), bounds=(0, None), method="highs")
    if r.status != 0:
        raise RuntimeError(f"Hose-LP Status {r.status}: {r.message}")
    return np.array(r.x)


def sample_s1(inst: Instanz, rng: SplitMix64) -> np.ndarray:
    """S1 sättigend: zufällige Paarreihenfolge, jedes Paar nimmt min(Rest_i, Rest_j)."""
    P = pairs_of(inst.n)
    rest = [float(x) for x in inst.b]
    order = list(range(len(P)))
    rng.shuffle(order)
    d = np.zeros(len(P))
    for p in order:
        i, j = P[p]
        x = min(rest[i], rest[j])
        d[p] = x
        rest[i] -= x
        rest[j] -= x
    return d


def sample_s2(inst: Instanz, rng: SplitMix64) -> np.ndarray:
    """S2 skaliert: Exponentialzahlen je Paar, 30-mal symmetrisch auf Zeilensumme ≈ b skaliert, am Ende durch max(Zeilensumme ÷ b) geteilt (mindestens 1)."""
    n = inst.n
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = rng.expovariate(1.0)
    b = inst.b.astype(float)
    for _ in range(30):
        f = np.sqrt(b / M.sum(1))
        M = M * f[:, None] * f[None, :]
    M = M / max(1.0, float(np.max(M.sum(1) / b)))
    return np.array([M[i, j] for i, j in pairs_of(n)])


def sample_s3(inst: Instanz, rng: SplitMix64) -> np.ndarray:
    """S3 Ecke: Ecke der Hose-Menge zu zufälligen Exponentialgewichten."""
    return hose_vertex(inst, np.array([rng.expovariate(1.0) for _ in pairs_of(inst.n)]))


_SAMPLER = {"S1": sample_s1, "S2": sample_s2, "S3": sample_s3}


def ziehe(inst: Instanz, verteilung: str, anzahl: int, rng: SplitMix64) -> np.ndarray:
    """`anzahl` Matrizen (Zeilen) aus der Verteilung S1, S2 oder S3."""
    f = _SAMPLER[verteilung]
    if anzahl <= 0:
        return np.zeros((0, len(pairs_of(inst.n))))
    return np.array([f(inst, rng) for _ in range(anzahl)])


def hose_vertices(inst: Instanz) -> np.ndarray:
    """Alle Ecken der Hose-Menge (Zeilen), per Qhull (HalfspaceIntersection); einschließlich der Nullmatrix. n = 2: die zwei Ecken von Hand."""
    n = inst.n
    b = inst.b.astype(float)
    if n == 2:
        return np.array([[0.0], [float(b.min())]])
    from scipy.spatial import HalfspaceIntersection

    P = len(pairs_of(n))
    A = incidence(n)
    hs = np.vstack([np.hstack([A, -b[:, None]]), np.hstack([-np.eye(P), np.zeros((P, 1))])])
    x0 = np.full(P, 0.5 * float(b.min()) / (n - 1))
    V = HalfspaceIntersection(hs, x0).intersections
    V = np.round(V, 9)
    V = np.unique(V, axis=0)
    V[np.abs(V) < 1e-9] = 0.0
    return V


def preis_der_unsicherheit(inst: Instanz, baum_kosten: float, D, dist_pairs) -> dict:
    """Baumkosten ÷ Mittel der Einzelentwürfe über die Matrizen D (je Zeile Σ d_p · Abstand_p, wait-and-see).

    Da der Einzelentwurf linear in d ist, ist das Mittel der Einzelentwürfe der Einzelentwurf der Mittelmatrix: Preis = Baum ÷ Kosten für die Mittelmatrix."""
    D = np.asarray(D, float)
    einzel = D @ np.asarray(dist_pairs, float)
    mittel = float(einzel.mean())
    mean_matrix = D.mean(axis=0)
    return {"preis": baum_kosten / mittel, "mittel_einzel": mittel, "teuerster": float(einzel.max()), "mittelmatrix": mean_matrix,
            "kosten_mittelmatrix": float(mean_matrix @ np.asarray(dist_pairs, float))}
