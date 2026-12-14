"""Plotly-Figuren (alle Achsen fest, `fixedrange`; Beschriftungen als Annotationen)."""

from __future__ import annotations

import plotly.graph_objects as go

import hos_constants as C

_LAYOUT = dict(margin=dict(l=10, r=10, t=40, b=10), template="plotly_white", font=dict(size=13))


def _fest(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def build_netz(inst, kanten=(), caps=None, titel="", farbe=None):
    """Netz mit den Standorten (Nummer innen, Obergrenze b daneben), dünn grau alle möglichen Strecken, farbig dick die gewählten Strecken mit ihrer Kapazität."""
    farbe = farbe or C.COLOR_TREE
    fig = go.Figure()
    pts = inst.pts
    gew = set(kanten)
    gx, gy = [], []
    for k, (i, j) in enumerate(inst.edges):
        if k in gew:
            continue
        gx += [pts[i][0], pts[j][0], None]
        gy += [pts[i][1], pts[j][1], None]
    if gx:
        fig.add_trace(go.Scatter(x=gx, y=gy, mode="lines", line=dict(color="rgba(150,150,150,0.45)", width=1), hoverinfo="skip", showlegend=False))
    cmax = max([caps[k] for k in gew] + [1.0]) if caps is not None and gew else 1.0
    for k in sorted(gew):
        i, j = inst.edges[k]
        c = caps[k] if caps is not None else 1.0
        w = 2.0 + 7.0 * (c / cmax)
        fig.add_trace(go.Scatter(x=[pts[i][0], pts[j][0]], y=[pts[i][1], pts[j][1]], mode="lines", line=dict(color=farbe, width=w), showlegend=False,
                                 hovertemplate=f"Strecke {i + 1}–{j + 1}<br>Kapazität {c:.3g}<extra></extra>"))
        if caps is not None:
            fig.add_annotation(x=(pts[i][0] + pts[j][0]) / 2, y=(pts[i][1] + pts[j][1]) / 2, text=f"{c:.3g}".replace(".", ","), showarrow=False,
                               bgcolor="rgba(255,255,255,0.88)", font=dict(size=12, color=farbe))
    fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="markers+text", text=[str(v + 1) for v in range(inst.n)], textposition="middle center",
                             textfont=dict(color="white", size=13), marker=dict(size=26, color="#444"), showlegend=False,
                             hovertext=[f"Standort {v + 1}: Obergrenze b = {int(inst.b[v])}" for v in range(inst.n)], hoverinfo="text"))
    for v, (x, y) in enumerate(pts):
        fig.add_annotation(x=x, y=y, text=f"b={int(inst.b[v])}", showarrow=False, yshift=-24, font=dict(size=11, color="#555"))
    # unsichtbare Eckmarker: gleicher Maßstab in x und y ohne festen Bereich
    fig.add_trace(go.Scatter(x=[-10, 110], y=[-10, 110], mode="markers", marker=dict(opacity=0), hoverinfo="skip", showlegend=False))
    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    fig.update_layout(title=titel, height=430, **_LAYOUT)
    return _fest(fig)


def build_lastbalken(labels, caps, max_last):
    """Je Baumkante: Kapazität gegen die größte Last unter den gezogenen Matrizen."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=list(caps), name="Kapazität = min(b(A), b(B))", marker_color=C.COLOR_TREE))
    fig.add_trace(go.Bar(x=labels, y=list(max_last), name="größte Last der gezogenen Matrizen", marker_color=C.COLOR_LINE))
    fig.update_layout(barmode="group", height=330, title="Last gegen Kapazität je Baumkante", legend=dict(orientation="h", y=-0.25), yaxis_title="Verkehr", **_LAYOUT)
    return _fest(fig)


def build_leiter(T, M, CL, FREI, exakt):
    """Die Leiter der Wegwahl: Schnitt-LP ≤ freie Wegwahl ≤ Mehrweg ≤ Baum (Kosten)."""
    namen = ["Schnitt-LP (Untergrenze jedes Entwurfs)", "freie Wegwahl" + (" (exakt)" if exakt else " (Untergrenze)"), "feste aufgeteilte Wegwahl (Mehrweg)", "Baum (ein Weg je Paar)"]
    werte = [CL, FREI, M, T]
    farben = ["rgba(150,150,150,0.8)", C.COLOR_FREE, C.COLOR_LINE, C.COLOR_TREE]
    fig = go.Figure(go.Bar(x=werte, y=namen, orientation="h", marker_color=farben, text=[f"{w:.1f}".replace(".", ",") for w in werte], textposition="outside"))
    fig.update_layout(height=300, title="Kosten des Entwurfs je Wegwahl", xaxis_title="Kosten", **_LAYOUT)
    fig.update_xaxes(range=[0, 1.12 * max(werte)])
    fig.update_yaxes(autorange="reversed")
    return _fest(fig)


def build_k_kurve(zeilen, live=None):
    """Eingefrorene Messreihe (n = 6, gemischt): Mittel über die Instanzen je K, Variante „szenarien“; `live` = (K, Deckung Ecken, Deckung Ziehung, Kosten/Baum)."""
    import numpy as np

    fig = go.Figure()
    ks = sorted({r["K"] for r in zeilen if r["variante"] == "szenarien" and r["szen"] == "S1"})
    for feld, name, farbe in (("deck_ecken", "Deckung frischer Ecken", C.COLOR_FREE), ("deck_ziehung", "Deckung frischer Ziehungen (S1)", C.COLOR_LINE), ("ratio", "Kosten ÷ Baum", C.COLOR_TREE)):
        ys = []
        for K in ks:
            sub = [r for r in zeilen if r["variante"] == "szenarien" and r["szen"] == "S1" and r["K"] == K]
            ys.append(float(np.mean([r["kosten"] / r["T"] if feld == "ratio" else r[feld] for r in sub])))
        fig.add_trace(go.Scatter(x=ks, y=ys, mode="lines+markers", name=name + " (Messreihe)", line=dict(color=farbe)))
    if live is not None:
        K, de, dz, ra = live
        fig.add_trace(go.Scatter(x=[K, K, K], y=[de, dz, ra], mode="markers", name="diese Einstellung", marker=dict(symbol="star", size=14, color="black"),
                                 hovertext=["Deckung Ecken", "Deckung Ziehungen", "Kosten ÷ Baum"], hoverinfo="text+y"))
    fig.update_layout(height=340, title="Messreihe: Szenarien-Entwurf bei n = 6, gemischt (Mittel über 50 Netze)", xaxis_title="Zahl der Szenarien K", yaxis_title="Anteil bzw. Verhältnis",
                      legend=dict(orientation="h", y=-0.3), **_LAYOUT)
    fig.update_xaxes(type="log", tickvals=ks, ticktext=[str(k) for k in ks])
    fig.update_yaxes(range=[0, 1.05])
    return _fest(fig)


def build_preis(preise):
    fig = go.Figure(go.Bar(x=[C.VERT_KURZ[v] for v in preise], y=[preise[v] for v in preise], marker_color=[C.COLOR_TREE, C.COLOR_LINE, C.COLOR_FREE],
                           text=[f"{preise[v]:.2f}".replace(".", ",") for v in preise], textposition="outside"))
    fig.update_layout(height=320, title="Preis der Unsicherheit = Baum ÷ Mittel der Einzelentwürfe", yaxis_title="Verhältnis", **_LAYOUT)
    fig.update_yaxes(range=[1, 1.15 * max(max(preise.values()), 1.3)])
    return _fest(fig)


def build_zickzack(zeilen_s1, zeilen_s2):
    """Preis über n bei b = 1, vollständiger Graph (eingefrorene Messreihe): Zellenmittel je n für S1 und S2."""
    fig = go.Figure()
    for zeilen, name, farbe in ((zeilen_s1, "S1 sättigend", C.COLOR_TREE), (zeilen_s2, "S2 skaliert", C.COLOR_FREE)):
        fig.add_trace(go.Scatter(x=[z[0] for z in zeilen], y=[z[1] for z in zeilen], mode="lines+markers", name=name, line=dict(color=farbe)))
    fig.update_layout(height=320, title="Messreihe: Preis über n bei b = 1, vollständiger Graph", xaxis_title="Zahl der Standorte n", yaxis_title="Baum ÷ Mittel der Einzelentwürfe",
                      legend=dict(orientation="h", y=-0.3), **_LAYOUT)
    fig.update_xaxes(dtick=1)
    return _fest(fig)


def build_ring_zeilen(zeilen):
    """Ring C_n, b = 1: Baum und freie Wegwahl (Kosten) je n; die Zeilen kommen aus der eingefrorenen Messreihe."""
    fig = go.Figure()
    ns = [z["n"] for z in zeilen]
    fig.add_trace(go.Bar(x=ns, y=[z["T"] for z in zeilen], name="Baum", marker_color=C.COLOR_TREE))
    fig.add_trace(go.Bar(x=ns, y=[z["FREI"] for z in zeilen], name="freie Wegwahl", marker_color=C.COLOR_FREE))
    fig.update_layout(barmode="group", height=320, title="Ring C_n, alle Obergrenzen 1, Kosten 1 je Strecke", xaxis_title="Zahl der Standorte n", yaxis_title="Kosten",
                      legend=dict(orientation="h", y=-0.3), **_LAYOUT)
    fig.update_xaxes(dtick=1)
    return _fest(fig)
