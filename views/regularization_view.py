"""Section 3: overfitting and regularization (early stopping, weight decay, dropout)."""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from nn.network import NeuralNetwork
from nn.activations import HIDDEN_ACTIVATIONS
from nn import data
from views.ui import page_header, show, color_of

TASKS = {"regression": "Regression - sine curve (MSE)",
         "classification": "Classification - moons (cross-entropy)"}
DECAYS = [0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


# ----------------------------------------------------------------------
# data + training (cached, so moving a slider back is instant)
# ----------------------------------------------------------------------
def get_data(task, n_train, noise, seed):
    """Few training points (easy to overfit) + a big validation set."""
    if task == "regression":
        Xt, Yt = data.make_sine(n_train, noise, seed)
        Xv, Yv = data.make_sine(300, noise, seed + 1000)
        return Xt, Yt, Xv, Yv, "mse", "linear"
    Xt, Yt = data.make_moons(n_train, noise, seed)
    Xv, Yv = data.make_moons(300, noise, seed + 1000)
    return Xt, Yt, Xv, Yv, "cross_entropy", "softmax"


@st.cache_data(show_spinner=False)
def train_model(task, n_train, noise, hidden_sizes, act, lr, epochs, seed,
                l1=0.0, l2=0.0, weight_decay=0.0, dropout=0.0,
                early_stopping=False, patience=30):
    Xt, Yt, Xv, Yv, loss, out_act = get_data(task, n_train, noise, seed)
    n_in, n_out = Xt.shape[1], Yt.shape[1]
    net = NeuralNetwork([n_in] + list(hidden_sizes) + [n_out], act, out_act, seed)
    hist = net.fit(Xt, Yt, loss, lr=lr, epochs=epochs, optimizer="adam",
                   l1=l1, l2=l2, weight_decay=weight_decay, dropout=dropout,
                   X_val=Xv, Y_val=Yv, early_stopping=early_stopping,
                   patience=patience, seed=seed)
    return hist, net


# ----------------------------------------------------------------------
# plots (Plotly = drawn natively in the page, hover for exact values)
# ----------------------------------------------------------------------
def curves_fig(runs, val_only=False):
    """runs: {label: hist}.  Solid = validation, dashed = training."""
    fig = go.Figure()
    for i, (label, h) in enumerate(runs.items()):
        c = color_of(i)
        if not val_only:
            fig.add_trace(go.Scatter(y=h["train_loss"], mode="lines", name=f"{label} - train",
                                     line=dict(color=c, width=1.8, dash="dash")))
        fig.add_trace(go.Scatter(y=h["val_loss"], mode="lines", name=f"{label} - validation",
                                 line=dict(color=c, width=3)))
        b = int(np.nanargmin(h["val_loss"]))
        fig.add_trace(go.Scatter(x=[b], y=[h["val_loss"][b]], mode="markers", showlegend=False,
                                 marker=dict(color=c, size=11, line=dict(color="white", width=1.5)),
                                 hovertemplate=f"best epoch {b}<extra></extra>"))
    fig.update_xaxes(title="epoch")
    fig.update_yaxes(title="loss (without penalty)", type="log")
    return fig


def fit_fig(net, task, n_train, noise, seed):
    Xt, Yt, Xv, Yv, _, _ = get_data(task, n_train, noise, seed)
    fig = go.Figure()
    with np.errstate(all="ignore"):
        if task == "regression":
            xs = np.linspace(-3.2, 3.2, 300)[:, None]
            fig.add_trace(go.Scatter(x=Xv[:, 0], y=Yv[:, 0], mode="markers", name="validation",
                                     marker=dict(size=4, color="rgba(148,163,184,.45)")))
            fig.add_trace(go.Scatter(x=Xt[:, 0], y=Yt[:, 0], mode="markers", name="training",
                                     marker=dict(size=10, color=color_of(1),
                                                 line=dict(color="white", width=1.2))))
            fig.add_trace(go.Scatter(x=xs[:, 0], y=np.sin(xs[:, 0]), mode="lines", name="true sin(x)",
                                     line=dict(color=color_of(4), width=2, dash="dot")))
            fig.add_trace(go.Scatter(x=xs[:, 0], y=np.clip(np.nan_to_num(net.predict(xs)[:, 0]), -3, 3),
                                     mode="lines", name="network",
                                     line=dict(color=color_of(2), width=3.5)))
            fig.update_yaxes(range=[-2.5, 2.5])
        else:
            gx, gy = np.meshgrid(np.linspace(-1.6, 2.6, 160), np.linspace(-1.2, 1.7, 160))
            p = np.nan_to_num(net.predict(np.c_[gx.ravel(), gy.ravel()])[:, 1]).reshape(gx.shape)
            fig.add_trace(go.Heatmap(x=gx[0], y=gy[:, 0], z=p, opacity=0.5, showscale=False,
                                     colorscale=[[0, color_of(1)], [0.5, "#1E2742"], [1, color_of(2)]],
                                     hoverinfo="skip"))
            fig.add_trace(go.Contour(x=gx[0], y=gy[:, 0], z=p, showscale=False, hoverinfo="skip",
                                     contours=dict(start=0.5, end=0.5, size=1, coloring="none"),
                                     line=dict(color="white", width=2.5), name="boundary"))
            fig.add_trace(go.Scatter(x=Xv[:, 0], y=Xv[:, 1], mode="markers", name="validation",
                                     marker=dict(size=4, color=[color_of(1 + int(c)) for c in Yv[:, 1]],
                                                 opacity=0.4)))
            fig.add_trace(go.Scatter(x=Xt[:, 0], y=Xt[:, 1], mode="markers", name="training",
                                     marker=dict(size=10, color=[color_of(1 + int(c)) for c in Yt[:, 1]],
                                                 line=dict(color="white", width=1.3))))
    return fig


def summary_row(label, h):
    v = np.asarray(h["val_loss"])
    row = {"model": label,
           "final train loss": h["train_loss"][-1],
           "final val loss": v[-1],
           "best val loss": float(np.nanmin(v)),
           "best epoch": int(np.nanargmin(v)),
           "gap (val - train)": v[-1] - h["train_loss"][-1]}
    if h["val_acc"]:
        row["final val accuracy"] = h["val_acc"][-1]
    return row


def fmt_table(df):
    f = {c: "{:.4f}" for c in df.columns if "loss" in c or "gap" in c}
    if "final val accuracy" in df.columns:
        f["final val accuracy"] = "{:.1%}"
    return df.style.format(f)


def architecture_fig(layer_sizes, hidden_activation, output_activation, dropout, seed):
    """Draw the editable layer structure and one illustrative dropout mask."""
    fig = go.Figure()
    n_layers = len(layer_sizes)
    ys = [np.linspace((n - 1) / 2, -(n - 1) / 2, n) for n in layer_sizes]

    # Connections are grouped by transition so even larger networks stay responsive.
    for layer in range(n_layers - 1):
        xs, yvals = [], []
        for y0 in ys[layer]:
            for y1 in ys[layer + 1]:
                xs.extend([layer, layer + 1, None])
                yvals.extend([y0, y1, None])
        fig.add_trace(go.Scatter(x=xs, y=yvals, mode="lines", hoverinfo="skip",
                                 showlegend=False,
                                 line=dict(color="rgba(148,163,184,0.28)", width=0.8)))

    rng = np.random.default_rng(seed)
    for layer, (count, y) in enumerate(zip(layer_sizes, ys)):
        if 0 < layer < n_layers - 1 and dropout:
            n_dropped = min(count, int(round(count * dropout)))
            dropped = set(rng.choice(count, n_dropped, replace=False).tolist())
        else:
            dropped = set()
        labels = []
        colors = []
        symbols = []
        for i in range(count):
            off = i in dropped
            labels.append("dropped in this example" if off else "active in this example")
            colors.append("#64748B" if off else color_of(layer))
            symbols.append("x" if off else "circle")
        if layer == 0:
            title = "Input"
        elif layer == n_layers - 1:
            title = f"Output · {output_activation}"
        else:
            title = f"Hidden {layer} · {hidden_activation}"
        fig.add_trace(go.Scatter(
            x=[layer] * count, y=y, mode="markers+text",
            text=["×" if i in dropped else "" for i in range(count)],
            textposition="middle center", textfont=dict(color="white", size=11),
            marker=dict(size=22, color=colors, symbol=symbols,
                        line=dict(color="rgba(255,255,255,0.72)", width=1.2)),
            customdata=[[title, i + 1, labels[i]] for i in range(count)],
            hovertemplate="%{customdata[0]}<br>Neuron %{customdata[1]}<br>"
                          "%{customdata[2]}<extra></extra>", showlegend=False))
        fig.add_annotation(x=layer, y=(max(y) + 1 if len(y) else 1),
                           text=f"<b>{title}</b><br>{count} neurons", showarrow=False,
                           font=dict(size=11))

    fig.update_xaxes(visible=False, range=[-0.5, n_layers - 0.5])
    fig.update_yaxes(visible=False,
                     range=[-max(layer_sizes) / 2 - 1, max(layer_sizes) / 2 + 1.8])
    fig.update_layout(height=max(390, min(850, max(layer_sizes) * 24)),
                      margin=dict(l=12, r=12, t=18, b=12),
                      showlegend=False)
    return fig


# ----------------------------------------------------------------------
def render(cfg=None):
    page_header("🛡️", "Regularization",
                "Reduce overfitting with early stopping, weight decay and dropout.")
    st.markdown(
        "A **big network** trained on **few, noisy examples** can memorize the "
        "training data: training loss keeps falling while validation loss rises. "
        "That is **overfitting**. Try these methods:\n"
        "- **Early stopping**: stop when validation loss stops improving and restore the best weights.\n"
        "- **Weight decay**: gently shrinks weights after each training step.\n"
        "- **Dropout**: randomly switches off hidden neurons during training so "
        "the network cannot rely on only a few neurons.")

    if "reg_hidden_sizes" not in st.session_state:
        st.session_state.reg_hidden_sizes = [16, 16]

    with st.sidebar:
        st.subheader("Problem")
        task = st.radio("Task", list(TASKS), format_func=TASKS.get, key="reg_task")
        n_train = st.slider("Training examples (few = overfits)", 10, 150, 20, 5, key="reg_n")
        noise = st.slider("Noise", 0.0, 0.6, 0.3 if task == "regression" else 0.25,
                          0.05, key="reg_noise")
        st.subheader("Model settings")
        act = st.selectbox("Hidden activation", HIDDEN_ACTIVATIONS,
                           index=HIDDEN_ACTIVATIONS.index("tanh"), key="reg_act")
        epochs = st.slider("Maximum epochs", 200, 4000, 2000, 100, key="reg_epochs")
        lr = st.select_slider("Learning rate (Adam)", [0.001, 0.003, 0.01, 0.03],
                              value=0.01, key="reg_lr")
        seed = int(st.number_input("Random seed", 0, 9999, 0, key="reg_seed"))

    st.subheader("Network architecture")
    st.caption("Adjust each hidden layer. The diagram updates when you add or remove neurons.")
    layer_actions = st.columns([1, 1, 4])
    if layer_actions[0].button("+ Add layer", disabled=len(st.session_state.reg_hidden_sizes) >= 4,
                               key="reg_add_layer"):
        st.session_state.reg_hidden_sizes.append(16)
    if layer_actions[1].button("− Remove layer", disabled=len(st.session_state.reg_hidden_sizes) <= 2,
                               key="reg_remove_layer"):
        st.session_state.reg_hidden_sizes.pop()

    for i, count in enumerate(list(st.session_state.reg_hidden_sizes)):
        cols = st.columns([5, 1, 1])
        cols[0].write(f"Hidden layer {i + 1}: **{count} neurons**")
        if cols[1].button("−", key=f"reg_neuron_minus_{i}",
                          disabled=count <= 1, help="Remove one neuron from this layer"):
            st.session_state.reg_hidden_sizes[i] -= 1
        if cols[2].button("+", key=f"reg_neuron_plus_{i}",
                          disabled=count >= 32, help="Add one neuron to this layer"):
            st.session_state.reg_hidden_sizes[i] += 1

    hidden_sizes = list(st.session_state.reg_hidden_sizes)
    base = dict(task=task, n_train=n_train, noise=noise, hidden_sizes=hidden_sizes,
                act=act, lr=lr, epochs=epochs, seed=seed)

    st.subheader("Your regularization")
    c1, c2, c3 = st.columns(3)
    early = c1.checkbox("Early stopping", value=True, key="reg_early")
    patience = c2.slider("Patience (epochs)", 5, 100, 20, 5,
                         disabled=not early, key="reg_patience")
    drop = c3.slider("Dropout rate p", 0.0, 0.7, 0.0, 0.05, key="reg_drop")
    wd = st.select_slider("Weight decay", DECAYS, value=0.0, key="reg_wd",
                          format_func=lambda v: "0" if v == 0 else f"{v:g}")
    reg_cols = st.columns(2)
    l1 = reg_cols[0].select_slider("L1 strength λ", [0.0, 0.001, 0.01, 0.1, 0.3, 1.0],
                                   value=0.0, key="reg_l1")
    l2 = reg_cols[1].select_slider("L2 strength λ", [0.0, 0.001, 0.01, 0.1, 0.3, 1.0],
                                   value=0.0, key="reg_l2")

    n_in = 1 if task == "regression" else 2
    n_out = 1 if task == "regression" else 2
    st.plotly_chart(architecture_fig([n_in] + hidden_sizes + [n_out], act,
                                     "linear" if task == "regression" else "softmax",
                                     drop, seed), use_container_width=True,
                    config={"displayModeBar": False})
    if drop:
        st.caption("× marks an example dropout mask for the selected rate. Training samples a new mask each batch.")

    parts = []
    if early:
        parts.append(f"early stopping (patience {patience})")
    if drop:
        parts.append(f"dropout {drop:g}")
    if wd:
        parts.append(f"weight decay {wd:g}")
    if l1:
        parts.append(f"L1 {l1:g}")
    if l2:
        parts.append(f"L2 {l2:g}")
    reg_label = " + ".join(parts) if parts else "no regularization"

    with st.spinner("Training..."):
        h0, net0 = train_model(**base)
        h1, net1 = train_model(**base, l1=l1, l2=l2, weight_decay=wd, dropout=drop,
                               early_stopping=early, patience=patience)

    tab1, tab2, tab3 = st.tabs(["1. Overfitting vs your model",
                                "2. Early stopping", "3. Compare methods"])

    with tab1:
        v0 = np.asarray(h0["val_loss"])
        b0 = int(np.nanargmin(v0))
        st.info(f"Without regularization the validation loss is lowest at epoch "
                f"**{b0}** ({v0[b0]:.4f}) and ends at **{v0[-1]:.4f}**. "
                f"Training loss ends at **{h0['train_loss'][-1]:.4f}**.")
        p1, p2 = st.columns(2)
        with p1:
            show(curves_fig({"no regularization": h0}), title="Unregularized model")
            show(fit_fig(net0, task, n_train, noise, seed), title="Unregularized fit")
        with p2:
            show(curves_fig({reg_label: h1}), title=f"Your model: {reg_label}")
            show(fit_fig(net1, task, n_train, noise, seed), title=f"Your model: {reg_label}")
        st.dataframe(fmt_table(pd.DataFrame([summary_row("no regularization", h0),
                                             summary_row(reg_label, h1)])),
                     hide_index=True)
        st.caption("Dashed = training loss; solid = validation loss; dot = best validation epoch. "
                   "Loss curves show data loss without a penalty.")

    with tab2:
        st.markdown("Early stopping monitors validation loss and restores the weights "
                    "from its best epoch once the loss has not improved for the chosen patience.")
        h_es, net_es = train_model(**base, early_stopping=True, patience=patience)
        show(curves_fig({"no early stopping": h0, "early stopping": h_es}),
             title="Effect of early stopping")
        c1, c2 = st.columns(2)
        c1.metric("Best epoch", h_es["best_epoch"])
        c2.metric("Stopped at epoch", h_es["stopped_epoch"] or epochs)
        show(fit_fig(net_es, task, n_train, noise, seed), title="Fit using best epoch weights")

    with tab3:
        st.markdown("Compare each method using the same network and data split.")
        configs = {
            "none": {},
            "early stopping": {"early_stopping": True, "patience": patience},
            "dropout": {"dropout": drop or 0.3},
            "weight decay": {"weight_decay": wd or 1e-2},
            "L1": {"l1": l1 or 0.1},
            "L2": {"l2": l2 or 0.1},
            "your combination": {"early_stopping": early, "patience": patience,
                                 "dropout": drop, "weight_decay": wd, "l1": l1, "l2": l2},
        }
        runs, nets = {}, {}
        with st.spinner("Training comparison models..."):
            for label, extra in configs.items():
                runs[label], nets[label] = train_model(**base, **extra)
        p1, p2 = st.columns(2)
        with p1:
            show(curves_fig(runs, val_only=True), title="Validation loss by method")
        with p2:
            fig = go.Figure()
            for i, label in enumerate(configs):
                w = np.concatenate([W.ravel() for W in nets[label].W])
                counts, edges = np.histogram(w, bins=60, range=(-1.5, 1.5))
                centers = (edges[:-1] + edges[1:]) / 2
                fig.add_trace(go.Scatter(x=centers, y=np.where(counts > 0, counts, np.nan),
                                         mode="lines", name=label,
                                         line=dict(width=2.5, color=color_of(i), shape="hvh")))
            fig.update_xaxes(title="weight value")
            fig.update_yaxes(title="count", type="log")
            show(fig, title="Weight distributions")
        table = pd.DataFrame([summary_row(label, h) for label, h in runs.items()])
        st.dataframe(fmt_table(table), hide_index=True)
        best_label = table.loc[table["final val loss"].idxmin(), "model"]
        st.caption(f"Lowest final validation loss: **{best_label}**.")
