"""Lineare Programme für die Entwürfe (scipy.optimize.linprog, HiGHS, ein Faden, keine Ganzzahlen).

Entwürfe (u_e = Kapazität der Strecke e, Kosten Σ c_e · u_e):
 * Schnitt-LP: u(δ(S)) ≥ min(b(S), b(V∖S)) für jede Teilmenge S. Nur eine Untergrenze (jeder Entwurf muss das erfüllen).
 * Mehrweg (feste aufgeteilte Wegwahl): je Paar ein fester Einheitsfluss, u_e ≥ Maximum der Last über die Hose-Menge; innere Maximierung dualisiert.
 * Frei (Wegwahl wechselt je Matrix): Entwurf, der jede Matrix der Menge einzeln aufnimmt. Exakt = alle Ecken der Menge bedienen (hos_matrizen.hose_vertices).
   Pool-Verfahren: nur einige Matrizen + Schnittbedingungen, also eine Untergrenze.
„Status optimal" gilt nie als Beweis: der Zielwert wird aus den Kapazitäten neu berechnet (`neu_kosten`)."""

from __future__ import annotations

import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

from hos_instanzen import Instanz, pair_dist, pairs_of  # noqa: E402
from hos_matrizen import hose_vertex, hose_vertices  # noqa: E402
from hos_rng import SplitMix64  # noqa: E402


class LP:
    """Kleiner Baukasten: Variablen, Ungleichungen (≤), Gleichungen; `solve` ruft HiGHS."""

    def __init__(self):
        self.cost, self.lb, self.ub = [], [], []
        self.ur, self.uc, self.uv, self.urhs = [], [], [], []
        self.er, self.ec, self.ev, self.erhs = [], [], [], []
        self.cap_is_var = True

    def var(self, cost=0.0, lb=0.0, ub=None):
        self.cost.append(float(cost))
        self.lb.append(lb)
        self.ub.append(ub)
        return len(self.cost) - 1

    def le(self, idx, val, rhs):
        i = len(self.urhs)
        self.ur.extend([i] * len(idx))
        self.uc.extend(idx)
        self.uv.extend(float(x) for x in val)
        self.urhs.append(float(rhs))

    def eq(self, idx, val, rhs):
        i = len(self.erhs)
        self.er.extend([i] * len(idx))
        self.ec.extend(idx)
        self.ev.extend(float(x) for x in val)
        self.erhs.append(float(rhs))

    def solve(self):
        nv = len(self.cost)
        kw = {}
        if self.urhs:
            kw["A_ub"] = sp.csr_matrix((self.uv, (self.ur, self.uc)), shape=(len(self.urhs), nv))
            kw["b_ub"] = np.array(self.urhs)
        if self.erhs:
            kw["A_eq"] = sp.csr_matrix((self.ev, (self.er, self.ec)), shape=(len(self.erhs), nv))
            kw["b_eq"] = np.array(self.erhs)
        return linprog(np.array(self.cost), bounds=list(zip(self.lb, self.ub)), method="highs", **kw)


def add_routing(M: LP, inst: Instanz, d, cap, lam=None):
    """Leitet die Matrix d (Paarvektor) durch das Netz: je Quellstandort ein Fluss, gerichtete Richtungen xp und xm je Strecke.

    `cap[e]` ist ein Variablenindex (Entwurf: die Kapazität wird gewählt) oder eine Zahl (fest). `lam`: Variablenindex, dann wird lam · d geleitet."""
    n, edges = inst.n, inst.edges
    m = len(edges)
    P = pairs_of(n)
    dem = {}
    for p, (i, j) in enumerate(P):
        if d[p] > 1e-12:
            dem.setdefault(i, {})[j] = float(d[p])
    loads = [[] for _ in range(m)]
    inc = [[] for _ in range(n)]
    for k, (a, b) in enumerate(edges):
        inc[a].append((k, 1.0))
        inc[b].append((k, -1.0))
    for s, tg in dem.items():
        xp = [M.var() for _ in range(m)]
        xm = [M.var() for _ in range(m)]
        for k in range(m):
            loads[k].extend([xp[k], xm[k]])
        tot = sum(tg.values())
        for v in range(n):
            idx, val = [], []
            for k, sg in inc[v]:
                idx += [xp[k], xm[k]]
                val += [sg, -sg]
            q = tot if v == s else (-tg[v] if v in tg else 0.0)
            if lam is None:
                M.eq(idx, val, q)
            else:
                M.eq(idx + [lam], val + [-q], 0.0)
    for k in range(m):
        if not loads[k]:
            continue
        if M.cap_is_var:
            M.le(loads[k] + [cap[k]], [1.0] * len(loads[k]) + [-1.0], 0.0)
        else:
            M.le(loads[k], [1.0] * len(loads[k]), float(cap[k]))


def cut_rows(inst: Instanz):
    """Alle Mengen S mit Standort 0, S ≠ V: (Streckenindizes von δ(S), min(b(S), b(V∖S)))."""
    n, b, edges = inst.n, inst.b, inst.edges
    B = int(b.sum())
    out = []
    for mm in range((1 << (n - 1)) - 1):
        S = (mm << 1) | 1
        ks = [k for k, (i, j) in enumerate(edges) if ((S >> i) & 1) != ((S >> j) & 1)]
        bsum = sum(int(b[v]) for v in range(n) if S >> v & 1)
        out.append((ks, min(bsum, B - bsum)))
    return out


def neu_kosten(inst: Instanz, u) -> float:
    """Kosten eines Entwurfs aus seinen Kapazitäten, unabhängig vom Zielwert des Lösers."""
    return float(np.dot(inst.c, u))


def design_for_matrices(inst: Instanz, mats, cuts=None):
    """Billigste Kapazitäten, die jede Matrix aus `mats` einzeln aufnehmen (+ optional die Schnittbedingungen). Rückgabe (Kosten, u)."""
    M = LP()
    u = [M.var(cost=x) for x in inst.c]
    for d in mats:
        add_routing(M, inst, d, u)
    if cuts:
        for ks, rhs in cuts:
            M.le([u[k] for k in ks], [-1.0] * len(ks), -float(rhs))
    r = M.solve()
    if r.status != 0 or r.x is None:
        raise RuntimeError(f"Entwurfs-LP Status {r.status}: {r.message}")
    uu = np.array(r.x[: len(u)])
    return neu_kosten(inst, uu), uu


def cut_lp(inst: Instanz, cuts=None):
    """Schnitt-LP: billigste Kapazitäten mit u(δ(S)) ≥ min(b(S), b(V∖S)) für alle S (Untergrenze jedes Hose-Entwurfs). Rückgabe (Kosten, u)."""
    M = LP()
    u = [M.var(cost=x) for x in inst.c]
    for ks, rhs in (cuts if cuts is not None else cut_rows(inst)):
        M.le([u[k] for k in ks], [-1.0] * len(ks), -float(rhs))
    r = M.solve()
    if r.status != 0 or r.x is None:
        raise RuntimeError(f"Schnitt-LP Status {r.status}: {r.message}")
    uu = np.array(r.x)
    return neu_kosten(inst, uu), uu


def route_lambda(inst: Instanz, u, d, cap_lam: float = 5.0) -> float:
    """Größter Faktor λ ≤ cap_lam, mit dem λ · d durch die Kapazitäten u geleitet werden kann. λ ≥ 1: die Matrix wird aufgenommen."""
    M = LP()
    M.cap_is_var = False
    lam = M.var(cost=-1.0, ub=cap_lam)
    add_routing(M, inst, d, [float(x) for x in u], lam=lam)
    r = M.solve()
    if r.status != 0 or r.x is None:
        raise RuntimeError(f"Fluss-LP Status {r.status}: {r.message}")
    return float(-r.fun)


def carries(inst: Instanz, u, d, tol: float = 1e-7) -> bool:
    return route_lambda(inst, u, d) >= 1.0 - tol


def splittable_lp(inst: Instanz):
    """Mehrweg: feste aufgeteilte Wegwahl (Einheitsfluss je Paar), u_e ≥ max_{d in Hose} Σ_p d_p g^p_e, innere Maximierung dualisiert:
    u_e ≥ Σ_v b_v π^e_v, π^e_i + π^e_j ≥ g^p_e. Rückgabe (Kosten, u, G) mit G[p, e] = Anteil von Paar p auf Strecke e."""
    n, b, edges, c = inst.n, inst.b, inst.edges, inst.c
    m = len(edges)
    P = pairs_of(n)
    M = LP()
    u = [M.var(cost=x) for x in c]
    inc = [[] for _ in range(n)]
    for k, (a, bb) in enumerate(edges):
        inc[a].append((k, 1.0))
        inc[bb].append((k, -1.0))
    f = []
    for p, (i, j) in enumerate(P):
        xp = [M.var() for _ in range(m)]
        xm = [M.var() for _ in range(m)]
        f.append((xp, xm))
        for v in range(n):
            idx, val = [], []
            for k, sg in inc[v]:
                idx += [xp[k], xm[k]]
                val += [sg, -sg]
            q = 1.0 if v == i else (-1.0 if v == j else 0.0)
            M.eq(idx, val, q)
    for k in range(m):
        pi = [M.var() for _ in range(n)]
        M.le(pi + [u[k]], [float(x) for x in b] + [-1.0], 0.0)
        for p, (i, j) in enumerate(P):
            M.le([f[p][0][k], f[p][1][k], pi[i], pi[j]], [1.0, 1.0, -1.0, -1.0], 0.0)
    r = M.solve()
    if r.status != 0 or r.x is None:
        raise RuntimeError(f"Mehrweg-LP Status {r.status}: {r.message}")
    x = r.x
    G = np.zeros((len(P), m))
    for p in range(len(P)):
        for k in range(m):
            G[p, k] = x[f[p][0][k]] + x[f[p][1][k]]
    uu = np.array(x[:m])
    return neu_kosten(inst, uu), uu, G


def single_cost(inst: Instanz, d, dist_pairs=None) -> float:
    """Entwurf für genau eine Matrix: Kapazität frei, lineare Kosten, also kürzeste Wege: Kosten Σ d_p · Abstand_p."""
    if dist_pairs is None:
        dist_pairs = pair_dist(inst)
    return float(np.dot(d, dist_pairs))


def free_pool(inst: Instanz, rng: SplitMix64, cuts=None, max_rounds: int = 30, n_cand: int = 18, n_rand: int = 60, extra_rounds: int = 1):
    """Untergrenze für den Entwurf mit freier Wegwahl je Matrix (Pool aus Hose-Ecken + Schnittbedingungen; jede Pool-Menge ist eine Relaxation, also ≤ exakt).

    Trennung (A): Längenfunktionen l, Ecke d(l) = argmax d · dist_l; verletzt, wenn d · dist_l > l · u. (B): Zufallsecken direkt mit dem Fluss-LP geprüft.
    Rückgabe dict(cost, u, rounds, pool, mats)."""
    n, edges, c = inst.n, inst.edges, inst.c
    m = len(edges)
    P = pairs_of(n)
    if cuts is None:
        cuts = cut_rows(inst)
    pool, keys = [], set()

    def add(d):
        key = tuple(np.round(d, 6))
        if key in keys:
            return False
        keys.add(key)
        pool.append(d.copy())
        return True

    dpc = pair_dist(inst)
    add(hose_vertex(inst, dpc))
    cost, u = design_for_matrices(inst, pool, cuts)
    rounds, quiet = 0, 0
    while rounds < max_rounds:
        rounds += 1
        cand = [c.copy(), np.ones(m)]
        for sg in (0.3, 0.7, 1.2):
            for _ in range(n_cand // 3):
                cand.append(c * np.exp(sg * np.array([rng.expovariate(1.0) - 1.0 for _ in range(m)])))
        cand.append(1.0 / (u + 0.05))
        viol = []
        for lg in cand:
            w = pair_dist(inst, lg)
            d = hose_vertex(inst, w)
            val = float(np.dot(d, w))
            lu = float(np.dot(lg, u))
            if val > lu * (1 + 1e-7) + 1e-9:
                viol.append(((val - lu) / max(lu, 1e-9), d))
        viol.sort(key=lambda t: -t[0])
        added = 0
        for _, d in viol[:6]:
            if add(d):
                added += 1
        bad = []
        for t in range(n_rand):
            if t % 3 == 0:
                w = np.array([rng.expovariate(1.0) for _ in P]) * (dpc + 0.1)
            elif t % 3 == 1:
                w = np.array([rng.expovariate(1.0) for _ in P])
            else:
                w = np.array([rng.expovariate(1.0) for _ in P]) * (dpc + 0.1) ** 2
            d = hose_vertex(inst, w)
            lam = route_lambda(inst, u, d)
            if lam < 1 - 1e-7:
                bad.append((lam, d))
        bad.sort(key=lambda t: t[0])
        for _, d in bad[:8]:
            if add(d):
                added += 1
        if added == 0:
            quiet += 1
            if quiet > extra_rounds:
                break
        else:
            quiet = 0
            cost, u = design_for_matrices(inst, pool, cuts)
    return dict(cost=cost, u=u, rounds=rounds, pool=len(pool), mats=pool)


def free_exact(inst: Instanz, seed: int, time_limit: float | None = None):
    """Freier Entwurf exakt: Pool-Entwurf, dann alle Ecken der Hose-Menge (Qhull) mit dem Fluss-LP prüfen, die sechs schlechtesten verletzten Ecken
    in den Pool, neu lösen, bis jede Ecke aufgenommen wird. Dann ist der Wert der freie Optimalwert (die Hose-Menge ist die konvexe Hülle ihrer Ecken).

    Bei Überschreiten von `time_limit` (Sekunden) endet das Verfahren mit dem Wert der bis dahin gesammelten Matrizen: eine Untergrenze (`exakt` False).
    Rückgabe dict(cost, u, exakt, pool_cost, ecken, runden, sekunden)."""
    t0 = time.monotonic()

    def zu_spaet():
        return time_limit is not None and time.monotonic() - t0 > time_limit

    cuts = cut_rows(inst)
    fr = free_pool(inst, SplitMix64(seed), cuts)
    mats = list(fr["mats"])
    cost, u = fr["cost"], fr["u"]
    if zu_spaet():
        return dict(cost=cost, u=u, exakt=False, pool_cost=fr["cost"], ecken=0, runden=0, sekunden=time.monotonic() - t0)
    V = [v for v in hose_vertices(inst) if v.sum() > 1e-9]
    runden = 0
    while True:
        lams = []
        for i, v in enumerate(V):
            if zu_spaet():
                return dict(cost=cost, u=u, exakt=False, pool_cost=fr["cost"], ecken=len(V), runden=runden, sekunden=time.monotonic() - t0)
            lams.append((route_lambda(inst, u, v), i))
        bad = sorted(x for x in lams if x[0] < 1 - 1e-7)
        if not bad:
            break
        runden += 1
        for _, i in bad[:6]:
            mats.append(V[i])
        cost, u = design_for_matrices(inst, mats, cuts)
    return dict(cost=cost, u=u, exakt=True, pool_cost=fr["cost"], ecken=len(V), runden=runden, sekunden=time.monotonic() - t0)


def deckung(inst: Instanz, u, mats):
    """Anteil der Matrizen, die der Entwurf u aufnimmt (λ ≥ 1), und das kleinste λ (Maß der Schwere; λ ist bei 5 gedeckelt)."""
    lams = [route_lambda(inst, u, d) for d in mats]
    if not lams:
        return 1.0, 5.0
    ok = sum(1 for x in lams if x >= 1.0 - 1e-7)
    return ok / len(lams), float(min(lams))
