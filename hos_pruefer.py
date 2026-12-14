"""Unabhängige Prüfer: zweite Rechenwege, die nicht dieselben Funktionen wie der Kern benutzen.

 * `tree_enum`: billigster Baum durch Aufzählung aller Spannbäume (Prüfer-Folgen), Last je Kante direkt aus den Seiten (Definition).
 * `hose_vertices_enum`: alle Ecken der Hose-Menge durch Aufzählung aller Basislösungen (n ≤ 5 praktikabel).
 * `integer_matrices`: alle ganzzahligen symmetrischen Matrizen mit Zeilensumme ≤ b (kleine Beispiele).
 * `covers_by_paths`: nimmt eine Kapazität u die Matrix d auf? Wegformulierung (ein Variable je einfachen Weg) statt Streckenfluss.
Sie laufen in den Tests und auf Knopfdruck in der App (Prüfung des Baums für n ≤ 7), nicht in jedem Rechenlauf."""

from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from hos_instanzen import Instanz, pairs_of

INF = float("inf")


def prufer_trees(n: int):
    """Alle n^(n-2) beschrifteten Bäume als Kantenlisten (Prüfer-Decodierung)."""
    if n == 2:
        yield [(0, 1)]
        return
    for seq in itertools.product(range(n), repeat=n - 2):
        deg = [1] * n
        for x in seq:
            deg[x] += 1
        te = []
        for x in seq:
            leaf = next(v for v in range(n) if deg[v] == 1)
            te.append((leaf, x))
            deg[leaf] -= 1
            deg[x] -= 1
        rest = [v for v in range(n) if deg[v] == 1]
        te.append((rest[0], rest[1]))
        yield te


def tree_enum(inst: Instanz) -> float:
    """Zweites Verfahren (Definition): Aufzählung aller Bäume im Graphen, Last = min(b(Seite A), b(Seite B)) durch Entfernen der Kante."""
    n, b, c = inst.n, inst.b, inst.c
    eidx = inst.edge_index()
    B = int(b.sum())
    best = INF
    for te in prufer_trees(n):
        if any((i, j) not in eidx for i, j in te):
            continue
        adj = {v: [] for v in range(n)}
        for i, j in te:
            adj[i].append(j)
            adj[j].append(i)
        tot = 0.0
        for i, j in te:
            seen, st = {i}, [i]
            while st:
                x = st.pop()
                for y in adj[x]:
                    if (x, y) in ((i, j), (j, i)):
                        continue
                    if y not in seen:
                        seen.add(y)
                        st.append(y)
            sa = sum(int(b[v]) for v in seen)
            tot += c[eidx[(i, j)]] * min(sa, B - sa)
        best = min(best, tot)
    return best


def hose_vertices_enum(n: int, b) -> list:
    """Alle Ecken der Hose-Menge {d ≥ 0, A d ≤ b} durch Aufzählung aller Basislösungen (n Zeilenbedingungen, P Nichtnegativitäten)."""
    P = pairs_of(n)
    A = np.zeros((n, len(P)))
    for p, (i, j) in enumerate(P):
        A[i, p] = A[j, p] = 1
    rows = np.vstack([A, np.eye(len(P))])
    bb = np.array(b, float)
    rhs = np.concatenate([bb, np.zeros(len(P))])
    out = set()
    for comb in itertools.combinations(range(n + len(P)), len(P)):
        G = rows[list(comb)]
        if abs(np.linalg.det(G)) < 1e-9:
            continue
        x = np.linalg.solve(G, rhs[list(comb)])
        if np.all(x >= -1e-9) and np.all(A @ x <= bb + 1e-9):
            out.add(tuple(np.round(np.where(np.abs(x) < 1e-9, 0.0, x), 6)))
    return [np.array(v) for v in sorted(out)]


def integer_matrices(n: int, b):
    """Alle ganzzahligen symmetrischen Matrizen (als Paarvektoren) mit Zeilensumme ≤ b (rekursive Aufzählung, nur für kleine Beispiele)."""
    P = pairs_of(n)
    b = [int(x) for x in b]

    def rec(p, rest, cur):
        if p == len(P):
            yield tuple(cur)
            return
        i, j = P[p]
        for x in range(min(rest[i], rest[j]) + 1):
            rest[i] -= x
            rest[j] -= x
            cur.append(x)
            yield from rec(p + 1, rest, cur)
            cur.pop()
            rest[i] += x
            rest[j] += x

    for t in rec(0, list(b), []):
        yield np.array(t, float)


def simple_paths(n: int, edges, s: int, t: int) -> list:
    """Alle einfachen Wege s → t als Listen von Streckenindizes."""
    adj = {v: [] for v in range(n)}
    for k, (a, c) in enumerate(edges):
        adj[a].append((c, k))
        adj[c].append((a, k))
    out = []

    def dfs(v, seen, es):
        if v == t:
            out.append(list(es))
            return
        for w, k in adj[v]:
            if w not in seen:
                seen.add(w)
                es.append(k)
                dfs(w, seen, es)
                es.pop()
                seen.remove(w)

    dfs(s, {s}, [])
    return out


def covers_by_paths(inst: Instanz, u, d, tol: float = 1e-7) -> bool:
    """Nimmt die Kapazität u die Matrix d auf? Wegformulierung: eine nichtnegative Variable je einfachem Weg, Summe je Paar = d_p, Last je Strecke ≤ u_e."""
    P = pairs_of(inst.n)
    m = inst.m
    nv = 0
    load = [[] for _ in range(m)]
    eq_r, eq_c, eq_b = [], [], []
    for p, (i, j) in enumerate(P):
        if d[p] < 1e-12:
            continue
        paths = simple_paths(inst.n, inst.edges, i, j)
        ids = list(range(nv, nv + len(paths)))
        nv += len(paths)
        r = len(eq_b)
        eq_r += [r] * len(ids)
        eq_c += ids
        eq_b.append(float(d[p]))
        for q, path in zip(ids, paths):
            for k in path:
                load[k].append(q)
    if nv == 0:
        return True
    ub_r, ub_c, ub_b = [], [], []
    for k in range(m):
        if load[k]:
            r = len(ub_b)
            ub_r += [r] * len(load[k])
            ub_c += load[k]
            ub_b.append(float(u[k]) + tol)
    A_eq = sp.csr_matrix((np.ones(len(eq_r)), (eq_r, eq_c)), shape=(len(eq_b), nv))
    A_ub = sp.csr_matrix((np.ones(len(ub_r)), (ub_r, ub_c)), shape=(len(ub_b), nv))
    r = linprog(np.zeros(nv), A_ub=A_ub, b_ub=np.array(ub_b), A_eq=A_eq, b_eq=np.array(eq_b), bounds=(0, None), method="highs")
    return r.status == 0
