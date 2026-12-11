"""Section 1: forward propagation view."""
import numpy as np
import pandas as pd
import streamlit as st

from nn.network import NeuralNetwork
from nn.activations import OUTPUT_ACTIVATIONS
from nn.visualize import draw_network
from views.ui import page_header, show


def render(cfg):
    page_header("➡️", "Forward propagation",
                "Follow one example through the network: multiply-add, activation, layer by layer.")

    # ---------------- section-specific controls ----------------
    with st.sidebar:
        st.subheader("Forward settings")
        n_in = st.slider("Number of inputs", 1, 8, 3)
        out_act = st.selectbox("Output activation", OUTPUT_ACTIVATIONS)
        n_out = st.slider("Number of outputs", 1, 6, 2)

    net = NeuralNetwork([n_in] + [cfg["neurons"]] * cfg["n_hidden"] + [n_out],
                        hidden_activation=cfg["act"], output_activation=out_act,
                        seed=cfg["seed"])

    # ---------------- inputs ----------------
    st.subheader("Input values")
    cols = st.columns(n_in)
    x = [cols[i].number_input(f"x{i + 1}", value=round(0.5 * (i + 1), 2),
                              step=0.1, key=f"x{i}") for i in range(n_in)]

    out, cache = net.forward(np.array(x))

    # ---------------- diagram ----------------
    st.subheader("Network diagram")
    show(draw_network(net, cache), height=470, legend=False)
    st.caption("Hover a neuron to see its value. Blue lines = positive weights, "
               "red lines = negative weights (thicker = larger).")

    # ---------------- layer values ----------------
    st.subheader("Values of each layer")
    for l in range(net.n_layers):
        name = (f"Hidden layer {l + 1}" if l < net.n_layers - 1 else "Output layer")
        with st.expander(f"{name}  -  z = a_prev·W + b   then   a = "
                         f"{net.activation_name(l)}(z)", expanded=(l == 0)):
            df = pd.DataFrame({"z (before activation)": cache["Z"][l][0],
                               "a (after activation)": cache["A"][l + 1][0]},
                              index=[f"n{j + 1}" for j in range(net.layer_sizes[l + 1])])
            st.dataframe(df.style.format("{:.4f}"))
            c1, c2 = st.columns(2)
            c1.markdown("**Weights W**")
            c1.dataframe(pd.DataFrame(net.W[l]).style.format("{:.3f}"))
            c2.markdown("**Bias b**")
            c2.dataframe(pd.DataFrame(net.b[l], columns=["b"]).style.format("{:.3f}"))

    # ---------------- multiply-add by hand ----------------
    st.subheader("Multiply-add for one neuron (check it by hand)")
    c1, c2 = st.columns(2)
    layer = c1.selectbox("Layer", list(range(1, net.n_layers + 1)),
                         format_func=lambda l: f"Layer {l}" + (" (output)" if l == net.n_layers else ""))
    neuron = c2.selectbox("Neuron", list(range(1, net.layer_sizes[layer] + 1)))
    l, j = layer - 1, neuron - 1
    a_prev = cache["A"][l][0]
    terms = " + ".join(f"({a:.3f} × {w:.3f})" for a, w in zip(a_prev, net.W[l][:, j]))
    z = cache["Z"][l][0][j]
    st.latex(rf"z = {terms} + ({net.b[l][j]:.3f}) = {z:.4f}")
    if net.activation_name(l) == "softmax":
        st.write(f"a = softmax(z) = {cache['A'][l + 1][0][j]:.4f}  (depends on all output neurons)")
    else:
        st.write(f"a = {net.activation_name(l)}({z:.4f}) = **{cache['A'][l + 1][0][j]:.4f}**")

    if out_act == "softmax":
        st.caption(f"Softmax outputs sum to {out.sum():.4f}")