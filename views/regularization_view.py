"""Section 3: overfitting and regularization (L1 / L2, weight decay, dropout)."""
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
STRENGTHS = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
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
def train_model(task, n_train, noise, n_hidden, neurons, act, lr, epochs, seed,
                l1=0.0, l2=0.0, weight_decay=0.0, dropout=0.0):
    Xt, Yt, Xv, Yv, loss, out_act = get_data(task, n_train, noise, seed)
    n_in, n_out = Xt.shape[1], Yt.shape[1]
    net = NeuralNetwork([n_in] + [neurons] * n_hidden + [n_out], act, out_act, seed)
    hist = net.fit(Xt, Yt, loss, lr=lr, epochs=epochs, optimizer="adam",
                   l1=l1, l2=l2, weight_decay=weight_decay, dropout=dropout,
                   X_val=Xv, Y_val=Yv, seed=seed)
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


# ----------------------------------------------------------------------
def render(cfg=None):
    page_header("🛡️", "Regularization",
                "Stop the network from memorising noise: L1, L2, weight decay and dropout.")
    st.markdown(
        "A **big network** trained on **few, noisy examples** starts to memorise "
        "the noise: the training error keeps falling while the validation error "
        "goes up again. That is **overfitting**. Regularization fights it:\n"
        "- **L2**: adds $\\frac{\\lambda}{2m}\\sum W^2$ to the cost - keeps all weights small\n"
        "- **L1**: adds $\\frac{\\lambda}{m}\\sum |W|$ - pushes many weights to exactly 0\n"
        "- **Weight decay**: after every step $W \\leftarrow W - \\alpha\\,wd\\,W$\n"
        "- **Dropout**: during training every hidden neuron is switched off with "
        "probability $p$, so the network cannot rely on single neurons")

    with st.sidebar:
        st.subheader("Problem")
        task = st.radio("Task", list(TASKS), format_func=TASKS.get, key="reg_task")
        n_train = st.slider("Training examples (few = overfits)", 10, 150, 20, 5, key="reg_n")
        noise = st.slider("Noise", 0.0, 0.6, 0.3 if task == "regression" else 0.25,
                          0.05, key="reg_noise")
        st.subheader("Model (big on purpose)")
        n_hidden = st.slider("Hidden layers", 2, 4, 2, key="reg_layers")
        neurons = st.select_slider("Neurons per hidden layer", [8, 16, 32, 64, 128],
                                   value=64, key="reg_neurons")
        act = st.selectbox("Hidden activation", HIDDEN_ACTIVATIONS,
                           index=HIDDEN_ACTIVATIONS.index("tanh"), key="reg_act")
        epochs = st.slider("Epochs", 200, 4000, 2000, 100, key="reg_epochs")
        lr = st.select_slider("Learning rate (Adam)", [0.001, 0.003, 0.01, 0.03],
                              value=0.01, key="reg_lr")
        seed = int(st.number_input("Random seed", 0, 9999, 0, key="reg_seed"))

    base = dict(task=task, n_train=n_train, noise=noise, n_hidden=n_hidden,
                neurons=neurons, act=act, lr=lr, epochs=epochs, seed=seed)

    # ---------------- regularization controls ----------------
    st.subheader("Your regularization")
    c1, c2, c3, c4 = st.columns(4)
    penalty = c1.radio("Penalty", ["L2", "L1", "none"], key="reg_pen")
    lam = c2.select_slider("Strength λ", STRENGTHS[1:], value=1.0, key="reg_lam",
                           disabled=penalty == "none")
    drop = c3.slider("Dropout rate p", 0.0, 0.7, 0.0, 0.05, key="reg_drop")
    wd = c4.select_slider("Weight decay", DECAYS, value=0.0, key="reg_wd",
                          format_func=lambda v: "0" if v == 0 else f"{v:g}")
    l1 = lam if penalty == "L1" else 0.0
    l2 = lam if penalty == "L2" else 0.0

    parts = []
    if penalty != "none":
        parts.append(f"{penalty} λ={lam:g}")
    if drop:
        parts.append(f"dropout {drop:g}")
    if wd:
        parts.append(f"wd {wd:g}")
    reg_label = " + ".join(parts) if parts else "no regularization"

    with st.spinner("Training..."):
        h0, net0 = train_model(**base)
        h1, net1 = train_model(**base, l1=l1, l2=l2, weight_decay=wd, dropout=drop)

    tab1, tab2, tab3 = st.tabs(["1. Overfitting vs your model",
                                "2. Choosing the strength λ",
                                "3. Compare L1 / L2 / dropout / weight decay"])

    # ------------------------------------------------------------------
    with tab1:
        v0 = np.asarray(h0["val_loss"])
        b0 = int(np.argmin(v0))
        st.info(f"Without regularization the validation loss is lowest at epoch "
                f"**{b0}** ({v0[b0]:.4f}) and then rises to **{v0[-1]:.4f}**, while the "
                f"training loss keeps falling to **{h0['train_loss'][-1]:.4f}** "
                "→ overfitting.")
        p1, p2 = st.columns(2)
        with p1:
            show(curves_fig({"no regularization": h0}), title="Unregularized (overfitting)")
            show(fit_fig(net0, task, n_train, noise, seed), title="Unregularized model")
        with p2:
            show(curves_fig({reg_label: h1}), title=f"Your model: {reg_label}")
            show(fit_fig(net1, task, n_train, noise, seed), title=f"Your model: {reg_label}")
        st.dataframe(fmt_table(pd.DataFrame([summary_row("no regularization", h0),
                                             summary_row(reg_label, h1)])),
                     hide_index=True)
        st.caption("Dashed = training, solid = validation, dot = best validation epoch. "
                   "The curves show the data loss only (no penalty) so both models "
                   "are compared fairly.")

    # ------------------------------------------------------------------
    with tab2:
        kind = penalty if penalty != "none" else "L2"
        st.markdown(f"Train the same network with different **{kind}** strengths and "
                    "keep the λ with the **lowest validation loss**. Too small λ → "
                    "still overfits; too large λ → underfits (both errors high).")
        rows, curves = [], {}
        bar = st.progress(0.0, text="Training one model per λ...")
        for i, s in enumerate(STRENGTHS):
            h, _ = train_model(**base, l1=s if kind == "L1" else 0.0,
                               l2=s if kind == "L2" else 0.0)
            rows.append({"λ": s, "train loss": h["train_loss"][-1],
                         "validation loss": h["val_loss"][-1]})
            if s in (0.0, 0.1, 1.0, 10.0):
                curves[f"λ={s:g}"] = h
            bar.progress((i + 1) / len(STRENGTHS))
        bar.empty()
        df = pd.DataFrame(rows)
        best = df.loc[df["validation loss"].idxmin()]

        p1, p2 = st.columns(2)
        with p1:
            labels = [f"{s:g}" for s in df["λ"]]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=labels, y=df["train loss"], mode="lines+markers", name="train",
                                     line=dict(dash="dash", width=2, color=color_of(1)),
                                     marker=dict(size=8)))
            fig.add_trace(go.Scatter(x=labels, y=df["validation loss"], mode="lines+markers",
                                     name="validation", line=dict(width=3.5, color=color_of(0)),
                                     marker=dict(size=9)))
            fig.add_trace(go.Scatter(x=[f"{best['λ']:g}"], y=[best["validation loss"]],
                                     mode="markers", name=f"best λ = {best['λ']:g}",
                                     marker=dict(symbol="star", size=20, color=color_of(3),
                                                 line=dict(color="white", width=1.5))))
            fig.update_xaxes(title=f"{kind} strength λ", type="category")
            fig.update_yaxes(title="final loss", type="log")
            show(fig, title="Final loss vs λ")
        with p2:
            show(curves_fig(curves, val_only=True), title="Validation curves for some λ")
        st.success(f"Best {kind} strength: **λ = {best['λ']:g}** "
                   f"(validation loss {best['validation loss']:.4f}).")
        st.dataframe(df.style.format({"λ": "{:g}", "train loss": "{:.4f}",
                                      "validation loss": "{:.4f}"}),
                     hide_index=True)

    # ------------------------------------------------------------------
    with tab3:
        st.markdown("Each method on its own, using the values chosen above "
                    "(λ, dropout rate and weight decay; a default is used if yours is 0).")
        lam_ = lam if penalty != "none" else 1.0
        drop_ = drop or 0.3
        wd_ = wd or 1e-2
        configs = {
            "none": {},
            f"L2 λ={lam_:g}": {"l2": lam_},
            f"L1 λ={lam_:g}": {"l1": lam_},
            f"dropout p={drop_:g}": {"dropout": drop_},
            f"weight decay {wd_:g}": {"weight_decay": wd_},
        }
        runs, nets = {}, {}
        with st.spinner("Training 5 models..."):
            for k, extra in configs.items():
                runs[k], nets[k] = train_model(**base, **extra)
        p1, p2 = st.columns(2)
        with p1:
            show(curves_fig(runs, val_only=True), title="Validation loss of every method")
        with p2:
            fig = go.Figure()
            for i, k in enumerate(configs):
                w = np.concatenate([W.ravel() for W in nets[k].W])
                counts, edges = np.histogram(w, bins=60, range=(-1.5, 1.5))
                centers = (edges[:-1] + edges[1:]) / 2
                fig.add_trace(go.Scatter(x=centers, y=np.where(counts > 0, counts, np.nan),
                                         mode="lines", name=k, line=dict(width=2.5, color=color_of(i),
                                                                         shape="hvh")))
            fig.update_xaxes(title="weight value")
            fig.update_yaxes(title="count", type="log")
            show(fig, title="Weight distribution (L1 → many weights ≈ 0)")
        table = pd.DataFrame([summary_row(k, h) for k, h in runs.items()])
        table["weights ≈ 0 (|w|<1e-3)"] = [
            float(np.mean(np.abs(np.concatenate([W.ravel() for W in nets[k].W])) < 1e-3))
            for k in configs]
        st.dataframe(fmt_table(table).format({"weights ≈ 0 (|w|<1e-3)": "{:.1%}"}),
                     hide_index=True)
        best_k = table.loc[table["final val loss"].idxmin(), "model"]
        st.caption(f"Lowest final validation loss: **{best_k}**.")