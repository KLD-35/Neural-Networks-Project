"""Interactive (Plotly) drawing of the network - ONE drawing used by every
section.

mode="forward"  : neuron colour = activation value, line = weight W
mode="backward" : neuron colour = error signal dZ,  line = gradient dW
dropped         : optional list with one boolean array per layer (input
                  layer included); dropped neurons are drawn grey with an x.
"""
import numpy as np
import plotly.graph_objects as go

COLORSCALE = [[0.0, "#3B82F6"], [0.5, "#1E2742"], [1.0, "#F59E0B"]]
POS, NEG = "96,165,250", "248,113,113"          # blue +, red -
N_BINS = 6


def draw_network(net, cache, mode="forward", dW=None, dZs=None, dropped=None):
    sizes = net.layer_sizes
    n_layers = len(sizes)

    def ypos(n):
        return np.linspace((n - 1) / 2, -(n - 1) / 2, n)

    if mode == "backward":
        values = [None] + [dZs[l][0] for l in range(net.n_layers)]
        edge_w = dW
        bar = "error dZ"
        edge_note = "line = gradient dW"
    else:
        values = [cache["A"][i][0] for i in range(n_layers)]
        edge_w = net.W
        bar = "neuron value"
        edge_note = "line = weight W"
    inputs = cache["A"][0][0]

    vmax = max(1e-12, max(np.abs(v).max() for v in values if v is not None))
    wmax = max(1e-12, max(np.abs(W).max() for W in edge_w))

    fig = go.Figure()

    # ---- lines, grouped in a few width bins (fast to draw) ----
    bins = {}
    for l, W in enumerate(edge_w):
        y0, y1 = ypos(sizes[l]), ypos(sizes[l + 1])
        for i in range(sizes[l]):
            for j in range(sizes[l + 1]):
                w = W[i, j]
                b = min(N_BINS - 1, int(abs(w) / wmax * N_BINS))
                xs_, ys_ = bins.setdefault((w < 0, b), ([], []))
                xs_ += [l, l + 1, None]
                ys_ += [y0[i], y1[j], None]
    for (neg, b), (ex, ey) in bins.items():
        fig.add_trace(go.Scatter(
            x=ex, y=ey, mode="lines", hoverinfo="skip", showlegend=False,
            line=dict(color=f"rgba({NEG if neg else POS},0.55)",
                      width=0.6 + 3.2 * (b + 1) / N_BINS)))

    # ---- neurons ----
    colorbar_done = False
    for l in range(n_layers):
        y = ypos(sizes[l])
        vals = inputs if values[l] is None else values[l]
        off = [bool(dropped is not None and dropped[l][i]) for i in range(sizes[l])]
        txt = ["✕" if o else (f"{v:.2f}" if mode == "forward" else f"{v:.3f}")
               for v, o in zip(vals, off)]
        if values[l] is None:
            marker = dict(size=46, color="#475569", line=dict(color="#CBD5E1", width=1.5))
        else:
            cols = ["#475569" if o else v for v, o in zip(values[l], off)]
            marker = dict(size=46, color=cols, colorscale=COLORSCALE, cmin=-vmax, cmax=vmax,
                          line=dict(color="#E2E8F0", width=1.5))
            if not colorbar_done and not any(off):
                marker.update(showscale=True, colorbar=dict(
                    title=dict(text=f"{bar}<br>({edge_note})", font=dict(size=10)),
                    thickness=10, len=0.75, x=1.01))
                colorbar_done = True
        hover = [f"layer {l}, neuron {i + 1}<br>{bar}: {v:.4f}" for i, v in enumerate(vals)]
        fig.add_trace(go.Scatter(
            x=[l] * sizes[l], y=y, mode="markers+text", text=txt,
            textfont=dict(size=10, color="white"), marker=marker,
            hovertext=hover, hoverinfo="text", showlegend=False))

        if l == 0:
            title = "Input"
        elif l == n_layers - 1:
            title = f"Output<br><span style='font-size:10px'>{net.output_activation}</span>"
        else:
            title = f"Hidden {l}<br><span style='font-size:10px'>{net.hidden_activation}</span>"
        fig.add_annotation(x=l, y=y.max() + 0.95, text=f"<b>{title}</b>", showarrow=False,
                           font=dict(size=12))

    fig.update_xaxes(visible=False, range=[-0.5, n_layers - 0.5])
    fig.update_yaxes(visible=False, range=[-max(sizes) / 2 - 0.4, max(sizes) / 2 + 1.7])
    return fig