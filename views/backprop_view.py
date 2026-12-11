"""Section 2: loss, backpropagation, gradient check, weight update."""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from nn.network import NeuralNetwork, relative_difference
from nn import losses, data
from nn.visualize import draw_network
from views.ui import page_header, show, color_of

TASKS = {"regression": "Regression (MSE)",
         "classification": "Classification (cross-entropy)"}
LEARNING_RATES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def make_problem(task, n, noise, n_hidden, neurons, act, seed):
    if task == "regression":
        X, Y = data.make_sine(n, noise, seed)
        loss, out_act, sizes = "mse", "linear", [1] + [neurons] * n_hidden + [1]
    else:
        X, Y = data.make_moons(n, noise, seed)
        loss, out_act, sizes = "cross_entropy", "softmax", [2] + [neurons] * n_hidden + [2]
    net = NeuralNetwork(sizes, act, out_act, seed)
    return X, Y, loss, net


@st.cache_data(show_spinner=False)
def run_training(task, n, noise, n_hidden, neurons, act, seed, lr, iterations):
    X, Y, loss, net = make_problem(task, n, noise, n_hidden, neurons, act, seed)
    history = net.train(X, Y, loss, lr, iterations)
    return history, net.W, net.b


def plot_costs(histories, logy=False):
    fig = go.Figure()
    for i, (label, h) in enumerate(histories.items()):
        fig.add_trace(go.Scatter(y=h, mode="lines", name=label,
                                 line=dict(width=3, color=color_of(i))))
    fig.update_xaxes(title="iteration")
    fig.update_yaxes(title="cost J", type="log" if logy else "linear")
    return fig


def plot_fit(net, X, Y, task):
    fig = go.Figure()
    with np.errstate(all="ignore"):
        if task == "regression":
            xs = np.linspace(X.min() - 0.2, X.max() + 0.2, 200)[:, None]
            fig.add_trace(go.Scatter(x=X[:, 0], y=Y[:, 0], mode="markers", name="data",
                                     marker=dict(size=7, color=color_of(1), opacity=0.75)))
            fig.add_trace(go.Scatter(x=xs[:, 0], y=np.nan_to_num(net.predict(xs)[:, 0]),
                                     mode="lines", name="network",
                                     line=dict(width=3.5, color=color_of(2))))
        else:
            gx, gy = np.meshgrid(
                np.linspace(X[:, 0].min() - 0.3, X[:, 0].max() + 0.3, 150),
                np.linspace(X[:, 1].min() - 0.3, X[:, 1].max() + 0.3, 150))
            p = np.nan_to_num(net.predict(np.c_[gx.ravel(), gy.ravel()])[:, 1])
            fig.add_trace(go.Heatmap(x=gx[0], y=gy[:, 0], z=p.reshape(gx.shape),
                                     colorscale=[[0, color_of(1)], [0.5, "#1E2742"], [1, color_of(2)]],
                                     opacity=0.55, showscale=False, hoverinfo="skip"))
            for c, name in ((0, "class 0"), (1, "class 1")):
                m = Y[:, 1] == c
                fig.add_trace(go.Scatter(x=X[m, 0], y=X[m, 1], mode="markers", name=name,
                                         marker=dict(size=8, color=color_of(1 + c),
                                                     line=dict(color="white", width=1))))
    return fig


# ----------------------------------------------------------------------
def render(cfg):
    page_header("⬅️", "Loss, backpropagation and weight update",
                "How wrong is the network, which weights are to blame, and how do we fix them.")
    n_hidden, neurons, act, seed = (cfg["n_hidden"], cfg["neurons"],
                                    cfg["act"], cfg["seed"])

    with st.sidebar:
        st.subheader("Problem (data)")
        task = st.radio("Task", list(TASKS), format_func=TASKS.get)
        n = st.slider("Number of examples", 20, 300, 100, step=10)
        noise = st.slider("Data noise", 0.0, 0.5,
                          0.1 if task == "regression" else 0.15, 0.01)

    X, Y, loss, net = make_problem(task, n, noise, n_hidden, neurons, act, seed)
    st.caption(f"Network {net.layer_sizes} · hidden: {act} · output: "
               f"{net.output_activation} · loss: {loss}")

    # ---- the same network drawing as the Forward section ----
    st.subheader("Network diagram")
    d1, d2 = st.columns([2, 1])
    view = d1.radio("Show on the diagram",
                    ["Forward: neuron values and weights W",
                     "Backward: errors dZ and gradients dW"], horizontal=True)
    ex = int(d2.slider("Example", 0, n - 1, 0))
    _, dcache = net.forward(X[[ex]])
    if view.startswith("Backward"):
        gW, _, gZ = net.backward(dcache, Y[[ex]], loss)
        fig = draw_network(net, dcache, mode="backward", dW=gW, dZs=gZ)
    else:
        fig = draw_network(net, dcache)
    show(fig, height=470, legend=False)

    tab1, tab2, tab3 = st.tabs(["1. Loss & cost", "2. Backprop & gradient check",
                                "3. Training & learning rates"])

    # ------------------------------------------------------------------
    with tab1:
        st.markdown("Untrained network (random weights). The **loss** is the "
                    "error on one example; the **cost** is the mean loss over "
                    "the whole dataset.")
        idx = int(st.number_input("Example index", 0, n - 1, 0))
        A, _ = net.forward(X[[idx]])
        a, t = A[0], Y[idx]
        L = losses.loss_per_example(A, Y[[idx]], loss, net.output_activation)[0]
        c1, c2, c3 = st.columns(3)
        c1.write("**input x**")
        c1.write(np.round(X[idx], 3))
        c2.write("**target y**")
        c2.write(np.round(t, 3))
        c3.write("**prediction ŷ**")
        c3.write(np.round(a, 3))

        if loss == "mse":
            terms = " + ".join(f"({ai:.3f} - ({ti:.3f}))^2" for ai, ti in zip(a, t))
            st.latex(r"L = \frac{1}{2}\sum_k (\hat y_k - y_k)^2 = \frac{1}{2}\left["
                     + terms + r"\right] = " + f"{L:.4f}")
        else:
            terms = " + ".join(f"{ti:.0f}\\cdot\\ln({ai:.3f})" for ai, ti in zip(a, t))
            st.latex(r"L = -\sum_k y_k \ln \hat y_k = -\left[" + terms
                     + r"\right] = " + f"{L:.4f}")

        A_all = net.predict(X)
        J = losses.cost(A_all, Y, loss, net.output_activation)
        st.latex(r"J = \frac{1}{m}\sum_{i=1}^{m} L_i")
        m1, m2 = st.columns(2)
        m1.metric("Cost J over the dataset", f"{J:.4f}")
        if loss == "cross_entropy":
            m2.metric("Accuracy (untrained)", f"{losses.accuracy(A_all, Y):.1%}")
        per = losses.loss_per_example(A_all, Y, loss, net.output_activation)
        table = pd.DataFrame(X[:10], columns=[f"x{i + 1}" for i in range(X.shape[1])])
        table["target"] = [np.round(y, 2).tolist() if len(y) > 1 else round(float(y[0]), 3) for y in Y[:10]]
        table["prediction"] = [np.round(p, 3).tolist() if len(p) > 1 else round(float(p[0]), 3) for p in A_all[:10]]
        table["loss L"] = per[:10]
        st.dataframe(table.style.format({"loss L": "{:.4f}"}))

    # ------------------------------------------------------------------
    with tab2:
        st.markdown("Backpropagation gives the gradient of the cost for every "
                    "weight. To be sure it is correct we compare it with the "
                    "**numerical gradient** "
                    r"$\frac{J(w+\varepsilon)-J(w-\varepsilon)}{2\varepsilon}$.")
        c1, c2 = st.columns(2)
        m_check = c1.slider("Examples used in the check", 1, min(n, 20), 5)
        eps = c2.select_slider("ε (step of the numerical gradient)",
                               options=[1e-3, 1e-4, 1e-5, 1e-6, 1e-7], value=1e-5,
                               format_func=lambda v: f"{v:.0e}")
        Xc, Yc = X[:m_check], Y[:m_check]
        _, cache = net.forward(Xc)
        dW, db, dZs = net.backward(cache, Yc, loss)
        nW, nb = net.numerical_gradients(Xc, Yc, loss, eps)

        rows, names = [], []
        for l in range(net.n_layers):
            for kind, ana, num in (("W", dW[l], nW[l]), ("b", db[l], nb[l])):
                rd = relative_difference(ana, num)
                names.append((f"{kind}{l + 1}", ana, num))
                rows.append({"parameter": f"{kind}{l + 1}", "shape": str(ana.shape),
                             "relative difference": rd,
                             "check": "✓" if rd < 1e-5 else "✗"})
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({"relative difference": "{:.2e}"}),
                     hide_index=True)
        if (df["check"] == "✓").all():
            st.success("Backpropagation matches the numerical gradient "
                       "(relative difference < 1e-5 for every parameter).")
        else:
            st.error("Some gradients do not match - there is a bug in backprop.")
        st.latex(r"\text{relative difference}=\frac{\|g_{bp}-g_{num}\|}"
                 r"{\|g_{bp}\|+\|g_{num}\|}")

        pick = st.selectbox("Look at the individual numbers of", [n_[0] for n_ in names])
        _, ana, num = next(x for x in names if x[0] == pick)
        detail = pd.DataFrame({"backprop": ana.ravel(), "numerical": num.ravel()})
        detail["abs. difference"] = (detail["backprop"] - detail["numerical"]).abs()
        st.dataframe(detail.head(15).style.format("{:.8f}", subset=["backprop", "numerical"])
                     .format("{:.2e}", subset=["abs. difference"]))

        with st.expander("Backprop step by step (first example)"):
            _, c1_ = net.forward(X[:1])
            _, _, dz1 = net.backward(c1_, Y[:1], loss)
            st.markdown("Output layer: "
                        + (r"$dZ_L = \hat y - y$" if loss == "cross_entropy"
                           else r"$dZ_L = (\hat y - y)\odot f'(Z_L)$")
                        + r" · hidden layers: $dZ_{l} = (dZ_{l+1}W_{l+1}^T)\odot f'(Z_l)$"
                        + r" · $dW_l = A_{l-1}^T\,dZ_l / m$ · $db_l = \mathrm{mean}(dZ_l)$")
            for l in range(net.n_layers - 1, -1, -1):
                st.write(f"**dZ of layer {l + 1}**" + (" (output)" if l == net.n_layers - 1 else ""),
                         np.round(dz1[l][0], 5))

    # ------------------------------------------------------------------
    with tab3:
        st.markdown(r"Update rule: $W \leftarrow W - \alpha\,\frac{\partial J}{\partial W}$"
                    " (full-batch gradient descent).")
        c1, c2 = st.columns(2)
        iterations = c1.slider("Iterations", 50, 3000, 500, step=50)
        lr = c2.select_slider("Learning rate α", options=LEARNING_RATES, value=0.1)

        hist, W_, b_ = run_training(task, n, noise, n_hidden, neurons, act, seed, lr, iterations)
        trained = net.copy()
        trained.W, trained.b = [w.copy() for w in W_], [b.copy() for b in b_]

        if np.isnan(hist[-1]):
            st.warning("Training diverged - the learning rate is too large.")
        k1, k2, k3 = st.columns(3)
        k1.metric("Initial cost", f"{hist[0]:.4f}")
        k2.metric("Final cost", "diverged" if np.isnan(hist[-1]) else f"{hist[-1]:.4f}")
        if loss == "cross_entropy":
            k3.metric("Training accuracy",
                      f"{losses.accuracy(trained.predict(X), Y):.1%}")
        p1, p2 = st.columns(2)
        with p1:
            show(plot_costs({f"α = {lr:g}": hist}), title="Cost vs iterations")
        with p2:
            show(plot_fit(trained, X, Y, task), title="What the network learned")

        st.divider()
        st.subheader("Compare learning rates")
        cols = st.columns(3)
        defaults = [0.01, 0.1, 1.0]
        lrs = [cols[i].number_input(f"Learning rate {i + 1}", min_value=0.0001,
                                    value=defaults[i], format="%.4f", step=0.01,
                                    key=f"cmp{i}") for i in range(3)]
        logy = st.checkbox("Log scale for the cost axis")
        histories, summary = {}, []
        for a_ in lrs:
            h, _, _ = run_training(task, n, noise, n_hidden, neurons, act, seed,
                                   float(a_), iterations)
            histories[f"α = {a_:g}"] = h
            summary.append({"learning rate": a_,
                            "final cost": h[-1] if not np.isnan(h[-1]) else None,
                            "result": "diverged" if np.isnan(h[-1]) else "ok"})
        show(plot_costs(histories, logy), height=400)
        st.dataframe(pd.DataFrame(summary).style.format({"final cost": "{:.4f}"}, na_rep="-"),
                     hide_index=True)
        st.caption("Too small: slow. Good: fast and smooth. Too large: "
                   "oscillates or diverges.")