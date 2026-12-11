"""Section 4: a full classification task - train / validation / test split,
early stopping, accuracy + confusion matrix, prediction."""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from nn.network import NeuralNetwork
from nn.activations import HIDDEN_ACTIVATIONS
from nn import data, losses
from views.ui import page_header, show, color_of, class_heatmap

DATASETS = {
    "moons": "Moons (2 classes)",
    "circles": "Circles (2 classes)",
    "spirals": "Spirals (3 classes)",
    "blobs": "Blobs (4 classes)",
}
if data.digits_available():
    DATASETS["digits"] = "Hand-written digits 8x8 (10 classes)"


# ----------------------------------------------------------------------
def load(dataset, n, noise, seed):
    if dataset == "moons":
        return data.make_moons(n, noise, seed)
    if dataset == "circles":
        return data.make_circles(n, noise, seed)
    if dataset == "spirals":
        return data.make_spirals(n, noise, 3, seed)
    if dataset == "blobs":
        return data.make_blobs(n, noise, 4, seed)
    return data.load_digits()


def prepare(dataset, n, noise, val_frac, test_frac, seed):
    X, Y = load(dataset, n, noise, seed)
    (Xtr, Ytr), (Xva, Yva), (Xte, Yte) = data.train_val_test_split(
        X, Y, val_frac, test_frac, seed)
    if dataset == "digits":            # pixels already in [0, 1]
        mu, sd = np.zeros(X.shape[1]), np.ones(X.shape[1])
    else:                              # standardize with TRAIN statistics
        _, mu, sd = data.standardize(Xtr)
    return {"raw": (Xtr, Ytr, Xva, Yva, Xte, Yte), "mu": mu, "sd": sd}


@st.cache_data(show_spinner=False)
def run(dataset, n, noise, val_frac, test_frac, n_hidden, neurons, act,
        optimizer, lr, batch_size, epochs, early, patience, l2, dropout, seed):
    d = prepare(dataset, n, noise, val_frac, test_frac, seed)
    Xtr, Ytr, Xva, Yva, Xte, Yte = d["raw"]
    s = lambda X: (X - d["mu"]) / d["sd"]          # noqa: E731
    net = NeuralNetwork([Xtr.shape[1]] + [neurons] * n_hidden + [Ytr.shape[1]],
                        act, "softmax", seed)
    hist = net.fit(s(Xtr), Ytr, "cross_entropy", lr=lr, epochs=epochs,
                   batch_size=batch_size or None, optimizer=optimizer, l2=l2,
                   dropout=dropout, X_val=s(Xva), Y_val=Yva,
                   early_stopping=early, patience=patience, seed=seed)
    return hist, net


def confusion_matrix(y_true, y_pred, k):
    cm = np.zeros((k, k), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def class_names(dataset, k):
    return [str(i) for i in range(k)] if dataset == "digits" else [f"class {i}" for i in range(k)]


def boundary_fig(net, d, point=None):
    Xtr, Ytr, Xva, Yva, Xte, Yte = d["raw"]
    X = np.vstack([Xtr, Xva, Xte])
    gx, gy = np.meshgrid(np.linspace(X[:, 0].min() - 0.4, X[:, 0].max() + 0.4, 200),
                         np.linspace(X[:, 1].min() - 0.4, X[:, 1].max() + 0.4, 200))
    grid = (np.c_[gx.ravel(), gy.ravel()] - d["mu"]) / d["sd"]
    k = Ytr.shape[1]
    pred = net.predict(grid).argmax(axis=1).reshape(gx.shape)
    fig = go.Figure(class_heatmap(gx, gy, pred, k, opacity=0.3))
    for Xs, Ys, sym, lab in ((Xtr, Ytr, "circle", "train"), (Xva, Yva, "square", "validation"),
                             (Xte, Yte, "triangle-up", "test")):
        fig.add_trace(go.Scatter(
            x=Xs[:, 0], y=Xs[:, 1], mode="markers", name=lab,
            marker=dict(symbol=sym, size=8, color=[color_of(int(i)) for i in Ys.argmax(1)],
                        line=dict(color="white", width=0.8))))
    if point is not None:
        fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers", name="your point",
                                 marker=dict(symbol="star", size=24, color="#FDE047",
                                             line=dict(color="black", width=1.5))))
    return fig


def prob_fig(p, names):
    fig = go.Figure(go.Bar(x=names, y=p, text=[f"{v:.2f}" for v in p], textposition="outside",
                           marker_color=[color_of(i) for i in range(len(p))]))
    fig.update_yaxes(range=[0, 1.15], title="probability (softmax)")
    return fig


# ----------------------------------------------------------------------
def render(cfg=None):
    page_header("🎯", "Classification task",
                "Train / validation / test split, early stopping, confusion matrix and live prediction.")
    st.markdown("Our from-scratch NumPy network (softmax output + cross-entropy, "
                "trained with mini-batches) on a classification dataset that is "
                "split into **training / validation / test** sets. **Early stopping** "
                "watches the validation loss and keeps the best weights.")

    with st.sidebar.form("cls_form"):
        st.subheader("Dataset")
        dataset = st.selectbox("Dataset", list(DATASETS), format_func=DATASETS.get)
        n = st.slider("Number of examples (toy datasets)", 100, 1500, 600, 50)
        noise = st.slider("Noise (toy datasets)", 0.0, 1.0, 0.25, 0.05)
        val_frac = st.slider("Validation fraction", 0.1, 0.3, 0.15, 0.05)
        test_frac = st.slider("Test fraction", 0.1, 0.3, 0.15, 0.05)
        st.subheader("Model")
        n_hidden = st.slider("Hidden layers", 2, 4, 2)
        neurons = st.select_slider("Neurons per hidden layer", [4, 8, 16, 32, 64, 128], value=32)
        act = st.selectbox("Hidden activation", HIDDEN_ACTIVATIONS,
                           index=HIDDEN_ACTIVATIONS.index("relu"))
        st.subheader("Training")
        optimizer = st.radio("Optimizer", ["adam", "gd"], horizontal=True,
                             format_func={"adam": "Adam", "gd": "Gradient descent"}.get)
        lr = st.select_slider("Learning rate", [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
                              value=0.01)
        batch = st.select_slider("Batch size (0 = full batch)", [0, 16, 32, 64, 128], value=32)
        epochs = st.slider("Max epochs", 20, 1000, 300, 20)
        early = st.checkbox("Early stopping", value=True)
        patience = st.slider("Patience (epochs)", 5, 100, 20, 5)
        l2 = st.select_slider("L2 strength λ", [0.0, 0.01, 0.1, 0.3, 1.0, 3.0], value=0.0)
        dropout = st.slider("Dropout rate", 0.0, 0.6, 0.0, 0.05)
        seed = int(st.number_input("Random seed", 0, 9999, 0))
        st.form_submit_button("🚀 Train", type="primary")

    d = prepare(dataset, n, noise, val_frac, test_frac, seed)
    Xtr, Ytr, Xva, Yva, Xte, Yte = d["raw"]
    k = Ytr.shape[1]
    names = class_names(dataset, k)
    s = lambda X: (X - d["mu"]) / d["sd"]          # noqa: E731

    with st.spinner("Training..."):
        hist, net = run(dataset, n, noise, val_frac, test_frac, n_hidden, neurons,
                        act, optimizer, lr, batch, epochs, early, patience, l2,
                        dropout, seed)

    st.caption(f"Network {net.layer_sizes} · hidden: {act} · output: softmax · "
               f"train {len(Xtr)} / validation {len(Xva)} / test {len(Xte)} examples")

    if hist["diverged"]:
        st.error("Training diverged - lower the learning rate.")
        return

    A_te = net.predict(s(Xte))
    test_acc = losses.accuracy(A_te, Yte)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Train accuracy", f"{losses.accuracy(net.predict(s(Xtr)), Ytr):.1%}")
    m2.metric("Validation accuracy", f"{losses.accuracy(net.predict(s(Xva)), Yva):.1%}")
    m3.metric("Test accuracy", f"{test_acc:.1%}")
    ran = len(hist["train_loss"]) - 1
    m4.metric("Epochs run", f"{ran}",
              f"stopped early (best = {hist['best_epoch']})"
              if early and hist["stopped_epoch"] else None, delta_color="off")

    tab1, tab2, tab3 = st.tabs(["1. Training history", "2. Test results",
                                "3. Run a prediction"])

    # ------------------------------------------------------------------
    with tab1:
        p1, p2 = st.columns(2)
        for col, key, ylab in ((p1, "loss", "cross-entropy loss"), (p2, "acc", "accuracy")):
            with col:
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=hist[f"train_{key}"], mode="lines", name="train",
                                         line=dict(width=3, color=color_of(1))))
                fig.add_trace(go.Scatter(y=hist[f"val_{key}"], mode="lines", name="validation",
                                         line=dict(width=3, color=color_of(2))))
                if hist["best_epoch"] is not None:
                    fig.add_vline(x=hist["best_epoch"], line=dict(color=color_of(4), dash="dot", width=2),
                                  annotation_text=f"best ({hist['best_epoch']})",
                                  annotation_position="top left")
                if early and hist["stopped_epoch"]:
                    fig.add_vline(x=hist["stopped_epoch"], line=dict(color=color_of(5), dash="dash", width=2),
                                  annotation_text=f"stopped ({hist['stopped_epoch']})",
                                  annotation_position="top right")
                fig.update_xaxes(title="epoch")
                fig.update_yaxes(title=ylab)
                show(fig, title=ylab.capitalize())
        if early:
            if hist["stopped_epoch"]:
                st.info(f"The validation loss did not improve for {patience} epochs after "
                        f"epoch {hist['best_epoch']}, so training stopped at epoch "
                        f"{hist['stopped_epoch']} and the weights of epoch "
                        f"{hist['best_epoch']} were restored.")
            else:
                st.info("Early stopping was on but never triggered: the validation loss "
                        f"was still improving. The best epoch ({hist['best_epoch']}) "
                        "weights were kept.")
        else:
            st.info("Early stopping is off: the model of the last epoch is used. "
                    "Turn it on in the sidebar to stop when validation stops improving.")
        if dataset != "digits":
            show(boundary_fig(net, d), height=470,
                 title="Decision regions (● train, ■ validation, ▲ test)")

    # ------------------------------------------------------------------
    with tab2:
        y_true, y_pred = Yte.argmax(1), A_te.argmax(1)
        cm = confusion_matrix(y_true, y_pred, k)
        p1, p2 = st.columns([3, 2])
        with p1:
            fig = go.Figure(go.Heatmap(
                z=cm, x=names, y=names, text=cm, texttemplate="%{text}", textfont=dict(size=13),
                colorscale=[[0, "#131A33"], [1, "#8B6CFF"]], showscale=False,
                hovertemplate="true %{y}<br>predicted %{x}<br>count %{z}<extra></extra>"))
            fig.update_xaxes(title="predicted", side="bottom", type="category")
            fig.update_yaxes(title="true", autorange="reversed", type="category")
            show(fig, height=430, title=f"Confusion matrix (test set, accuracy {test_acc:.1%})",
                 legend=False)
        with p2:
            tp = np.diag(cm)
            rep = pd.DataFrame({
                "class": names,
                "precision": np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0),
                "recall": np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0),
                "support": cm.sum(1)})
            rep["F1"] = np.divide(2 * rep["precision"] * rep["recall"],
                                  rep["precision"] + rep["recall"],
                                  out=np.zeros(k), where=(rep["precision"] + rep["recall"]) > 0)
            st.dataframe(rep.style.format({"precision": "{:.2f}", "recall": "{:.2f}",
                                           "F1": "{:.2f}"}),
                         hide_index=True)
            st.caption("Rows of the matrix = true class, columns = predicted class. "
                       "The diagonal holds the correct predictions. The test set is "
                       "used only once, after training.")

    # ------------------------------------------------------------------
    with tab3:
        if dataset == "digits":
            st.markdown("Pick an image from the **test set** and let the network classify it.")
            c1, c2 = st.columns([1, 3])
            if c1.button("🎲 Random test image"):
                st.session_state["digit_idx"] = int(np.random.randint(len(Xte)))
            st.session_state.setdefault("digit_idx", 0)
            st.session_state["digit_idx"] = min(st.session_state["digit_idx"], len(Xte) - 1)
            idx = c2.slider("Test image index", 0, len(Xte) - 1, key="digit_idx")
            p = net.predict(s(Xte[[idx]]))[0]
            q1, q2 = st.columns([1, 2])
            with q1:
                img = go.Figure(go.Heatmap(z=Xte[idx].reshape(8, 8), colorscale="Greys",
                                           showscale=False, hoverinfo="skip"))
                img.update_xaxes(visible=False, scaleanchor="y")
                img.update_yaxes(visible=False, autorange="reversed")
                show(img, height=300, legend=False)
                ok = p.argmax() == Yte[idx].argmax()
                st.markdown(f"True: **{Yte[idx].argmax()}** · Predicted: **{p.argmax()}** "
                            + ("✅" if ok else "❌"))
            with q2:
                show(prob_fig(p, names), height=340, legend=False)
        else:
            st.markdown("Enter a point (in the original coordinates) and see which "
                        "class the network predicts.")
            X_all = np.vstack([Xtr, Xva, Xte])
            c1, c2 = st.columns(2)
            x1 = c1.number_input("x1", value=float(np.round(X_all[:, 0].mean(), 2)), step=0.1)
            x2 = c2.number_input("x2", value=float(np.round(X_all[:, 1].mean(), 2)), step=0.1)
            p = net.predict(s(np.array([[x1, x2]])))[0]
            q1, q2 = st.columns([3, 2])
            with q1:
                show(boundary_fig(net, d, point=(x1, x2)), height=470, title="Your point = ★")
            with q2:
                st.markdown(f"### Predicted: **{names[int(p.argmax())]}**")
                st.markdown(f"confidence {p.max():.1%}")
                show(prob_fig(p, names), height=300, legend=False)
                z = net.forward(s(np.array([[x1, x2]])))[1]["Z"][-1][0]
                st.caption("Output before softmax (logits): "
                           + ", ".join(f"{v:.2f}" for v in z))