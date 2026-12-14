"""Der Baum-Entwurf für das Hose-Modell: billigster Spannbaum, dessen Kante e die Kapazität min(b(A), b(B)) bekommt.

A und B sind die beiden Seiten des Baums nach dem Entfernen von e, b(S) die Summe der Obergrenzen. Mehr als min(b(A), b(B)) kann über e nie fließen
(A sendet höchstens b(A), B empfängt höchstens b(B), und umgekehrt), und diese Last wird von einer zulässigen Matrix erreicht, wenn die kleinere Seite alles
zur größeren schickt (extreme_matrix). Der billigste Baum wird per Teilmengen-Programmierung (DP) in O(n · 3^n) gesucht; die Aufzählung aller Bäume als zweites
Verfahren steht in hos_pruefer.py."""

from __future__ import annotations

import numpy as np

from hos_instanzen import Instanz, pairs_of

INF = float("inf")


def tree_dp(inst: Instanz):
    """Billigster Spannbaum im vorhandenen Graphen bei Kantenlast min(b(C), B - b(C)), C = Seite unterhalb der Kante.

    F[S][r]: billigster Baum auf der Teilmenge S mit Wurzel r. H[T][r] (r nicht in T): billigste Art, T als Teilbaum an r zu hängen,
    H[T][r] = min über c in T von F[T][c] + Kosten(r, c) · Last(T). Rückgabe (Kosten, Kantenindizes, Kapazität je Kante des Netzes; 0 außerhalb des Baums)."""
    n, b, edges, c = inst.n, inst.b, inst.edges, inst.c
    if n == 1:
        return 0.0, [], np.zeros(len(edges))
    Cm = [[INF] * n for _ in range(n)]
    eidx = {}
    for k, (i, j) in enumerate(edges):
        eidx[(i, j)] = k
        eidx[(j, i)] = k
        Cm[i][j] = Cm[j][i] = float(c[k])
    N = 1 << n
    B = int(b.sum())
    bs = [0] * N
    for S in range(1, N):
        low = (S & -S).bit_length() - 1
        bs[S] = bs[S & (S - 1)] + int(b[low])
    last = [min(bs[S], B - bs[S]) for S in range(N)]
    F = [[INF] * n for _ in range(N)]
    H = [[INF] * n for _ in range(N)]
    aF = [[0] * n for _ in range(N)]
    aH = [[-1] * n for _ in range(N)]
    for S in range(1, N):
        bits = [v for v in range(n) if S >> v & 1]
        if len(bits) == 1:
            F[S][bits[0]] = 0.0
        else:
            for r in bits:
                rest = S ^ (1 << r)
                low = rest & -rest
                best, arg = INF, 0
                sub = rest
                while sub:
                    if sub & low:
                        v = F[S ^ sub][r] + H[sub][r]
                        if v < best:
                            best, arg = v, sub
                    sub = (sub - 1) & rest
                F[S][r] = best
                aF[S][r] = arg
        for r in range(n):
            if S >> r & 1:
                continue
            bv, bc = INF, -1
            for cc in bits:
                if Cm[r][cc] < INF and F[S][cc] < INF:
                    v = F[S][cc] + Cm[r][cc] * last[S]
                    if v < bv:
                        bv, bc = v, cc
            H[S][r] = bv
            aH[S][r] = bc
    full = N - 1
    cost = F[full][0]
    if cost == INF:
        raise ValueError("kein Spannbaum im Graphen")
    es, u = [], np.zeros(len(edges))

    def rec(S, r):
        if S & (S - 1) == 0:
            return
        sub = aF[S][r]
        cc = aH[sub][r]
        k = eidx[(r, cc)]
        es.append(k)
        u[k] = last[sub]
        rec(S ^ sub, r)
        rec(sub, cc)

    rec(full, 0)
    return float(cost), sorted(es), u


def baum_kosten(inst: Instanz, kanten, u) -> float:
    """Kosten eines Entwurfs aus seinen Kapazitäten: Summe c_e · u_e (Prüfer, unabhängig von der DP)."""
    return float(sum(inst.c[k] * u[k] for k in kanten))


def baum_ist_spannbaum(inst: Instanz, kanten) -> bool:
    """n - 1 Kanten, die alle Standorte verbinden."""
    if len(kanten) != inst.n - 1:
        return False
    par = list(range(inst.n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for k in kanten:
        i, j = inst.edges[k]
        a, b = find(i), find(j)
        if a == b:
            return False
        par[a] = b
    return True


def seiten(inst: Instanz, kanten) -> dict:
    """Je Baumkante k die Knotenmenge der Seite, die den kleineren Wert b(S) hat (bei Gleichstand die mit dem kleinsten Knoten)."""
    n = inst.n
    adj = {v: [] for v in range(n)}
    for k in kanten:
        i, j = inst.edges[k]
        adj[i].append((j, k))
        adj[j].append((i, k))
    out = {}
    B = int(inst.b.sum())
    for ke in kanten:
        a0 = inst.edges[ke][0]
        seen, st = {a0}, [a0]
        while st:
            x = st.pop()
            for y, k in adj[x]:
                if k == ke or y in seen:
                    continue
                seen.add(y)
                st.append(y)
        bs = int(sum(inst.b[v] for v in seen))
        if bs > B - bs or (bs == B - bs and 0 not in seen):
            seen = set(range(n)) - seen
        out[ke] = frozenset(seen)
    return out


def trenn_matrix(inst: Instanz, kanten, side) -> np.ndarray:
    """0/1-Matrix (Baumkanten x Paare): Eintrag 1, wenn das Paar durch Entfernen der Kante getrennt wird. Last je Kante = Matrix @ d."""
    P = pairs_of(inst.n)
    S = np.zeros((len(kanten), len(P)))
    for row, k in enumerate(kanten):
        a = side[k]
        for p, (i, j) in enumerate(P):
            if (i in a) != (j in a):
                S[row, p] = 1.0
    return S


def extreme_matrix(inst: Instanz, a_side) -> np.ndarray:
    """Hose-zulässige Matrix, bei der die kleinere Seite A (b(A) <= b(B)) ihre ganze Obergrenze zur anderen Seite schickt.

    Jeder Standort a in A sendet b_a, verteilt der Reihe nach auf die Standorte von B (je höchstens b_j). Die Last über die Trennung ist dann b(A)."""
    n = inst.n
    a_side = sorted(a_side)
    b_side = [v for v in range(n) if v not in set(a_side)]
    rest = {v: int(inst.b[v]) for v in b_side}
    d = {}
    for a in a_side:
        need = int(inst.b[a])
        for j in b_side:
            if need == 0:
                break
            x = min(need, rest[j])
            if x:
                d[(min(a, j), max(a, j))] = d.get((min(a, j), max(a, j)), 0) + x
                rest[j] -= x
                need -= x
        if need:
            raise ValueError("b(A) > b(B): A ist nicht die kleinere Seite")
    P = pairs_of(n)
    return np.array([float(d.get(pq, 0)) for pq in P])
