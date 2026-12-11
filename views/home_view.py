"""Home page: introduction, what is inside, how a network learns, a live
mini demo and the conclusion."""
import numpy as np
import streamlit as st
import plotly.graph_objects as go

from nn.network import NeuralNetwork
from nn import data
from views.ui import hero_svg, show, color_of

SECTION_KEYS = {
    "forward": "1-2. Forward & Backpropagation",
    "reg": "3. Regularization",
    "cls": "4. Classification task",
}


def go_to(section, fb_mode=None):
    """Button callback: runs BEFORE the widgets are drawn, so it may set them."""
    st.session_state["section"] = section
    if fb_mode:
        st.session_state["fb_mode"] = fb_mode


def card(icon, title, body_html):
    st.markdown(f"<div class='card'><div class='icon'>{icon}</div>"
                f"<h4>{title}</h4>{body_html}</div>", unsafe_allow_html=True)


def sec(title, sub=""):
    st.markdown(f"<div class='sec-title'>{title}</div><div class='sec-sub'>{sub}</div>",
                unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def mini_demo(epochs):
    X, Y = data.make_moons(200, 0.18, 3)
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd
    net = NeuralNetwork([2, 16, 16, 2], "tanh", "softmax", 1)
    net.fit(Xs, Y, "cross_entropy", lr=0.03, epochs=epochs, optimizer="adam", seed=1)
    gx, gy = np.meshgrid(np.linspace(-2.3, 2.3, 120), np.linspace(-2.3, 2.3, 120))
    p = net.predict(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
    acc = float(np.mean(net.predict(Xs).argmax(1) == Y.argmax(1)))
    return Xs, Y, gx, gy, p, acc


def render():
    # ------------------------------------------------------------ hero
    st.markdown(
        "<div class='hero'><div>"
        "<span class='chip'>🧠 Built from scratch</span><span class='chip'>NumPy only</span>"
        "<span class='chip'>Interactive</span>"
        "<h1>Neural Networks,<br>one step at a time</h1>"
        "<p>An interactive playground where every number is computed by our own NumPy code - "
        "no PyTorch, no TensorFlow. Push data forward, send the error backward, "
        "fight overfitting and train a real classifier.</p>"
        "</div>" + hero_svg() + "</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------ intro
    sec("📖 Introduction",
        "Why build a neural network by hand?")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(
            "Libraries make deep learning look like magic: call `fit()` and something happens. "
            "In this project we open the box. Every piece of a **fully-connected neural network** "
            "is written from scratch with **NumPy** - the multiply-add of a neuron, the activation "
            "functions, the loss, **backpropagation**, the weight update, regularization and "
            "early stopping.\n\n"
            "Each step is paired with an interactive view, so you can change a number and "
            "immediately *see* what it does: watch a value travel through the layers, check the "
            "gradients against a numerical test, break a network with a huge learning rate, "
            "or watch it overfit and then cure it.")
    with c2:
        a, b = st.columns(2)
        a.metric("Activations", "5 + 3", help="5 hidden (sigmoid, tanh, ReLU, Leaky ReLU, ELU) "
                                              "+ 3 output (linear, softmax, sigmoid)")
        b.metric("Losses", "MSE · CE")
        a.metric("Regularizers", "4", help="L1, L2, weight decay, dropout")
        b.metric("Datasets", "6", help="sine, moons, circles, spirals, blobs, digits")

    # ------------------------------------------------------------ sections
    sec("🧭 What is inside", "Pick a section - each one is a small lab.")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        card("➡️", "Forward propagation",
             "<ul><li>multiply-add of a neuron</li><li>activation functions</li>"
             "<li>hidden layers, layer by layer</li></ul>")
        st.button("Open forward →", key="b_fw", use_container_width=True, on_click=go_to,
                  args=(SECTION_KEYS["forward"], "forward"))
    with k2:
        card("⬅️", "Backpropagation",
             "<ul><li>loss &amp; cost</li><li>gradient check</li>"
             "<li>weight update &amp; learning rates</li></ul>")
        st.button("Open backward →", key="b_bw", use_container_width=True, on_click=go_to,
                  args=(SECTION_KEYS["forward"], "backward"))
    with k3:
        card("🛡️", "Regularization",
             "<ul><li>overfitting, live</li><li>L1 / L2 and choosing λ</li>"
             "<li>weight decay &amp; dropout</li></ul>")
        st.button("Open regularization →", key="b_rg", use_container_width=True, on_click=go_to,
                  args=(SECTION_KEYS["reg"],))
    with k4:
        card("🎯", "Classification",
             "<ul><li>train / validation / test</li><li>early stopping</li>"
             "<li>confusion matrix &amp; predictions</li></ul>")
        st.button("Open classification →", key="b_cl", use_container_width=True, on_click=go_to,
                  args=(SECTION_KEYS["cls"],))

    # ------------------------------------------------------------ pipeline
    sec("🔁 How a network learns", "The same loop repeats thousands of times.")
    st.markdown(
        "<div class='pipe'>"
        "<div class='step'><div class='num'>1</div><b>Forward</b><span>z = a·W + b, then a = f(z)</span></div>"
        "<div class='arrow'>→</div>"
        "<div class='step'><div class='num'>2</div><b>Loss</b><span>how wrong is ŷ compared with y?</span></div>"
        "<div class='arrow'>→</div>"
        "<div class='step'><div class='num'>3</div><b>Backward</b><span>chain rule gives ∂J/∂W for every weight</span></div>"
        "<div class='arrow'>→</div>"
        "<div class='step'><div class='num'>4</div><b>Update</b><span>W ← W − α · ∂J/∂W</span></div>"
        "<div class='arrow'>↺</div>"
        "</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------ live demo
    sec("✨ Watch it learn", "A tiny network (2-16-16-2) separating two moons - drag the slider.")
    ep = st.select_slider("Training epochs", [0, 5, 15, 40, 100, 300], value=40, key="home_ep")
    Xs, Y, gx, gy, p, acc = mini_demo(ep)
    d1, d2 = st.columns([3, 1])
    fig = go.Figure(go.Heatmap(x=gx[0], y=gy[:, 0], z=p, zmin=0, zmax=1, opacity=0.55,
                               showscale=False, hoverinfo="skip",
                               colorscale=[[0, color_of(1)], [0.5, "#1E2742"], [1, color_of(2)]]))
    for c in (0, 1):
        m = Y[:, 1] == c
        fig.add_trace(go.Scatter(x=Xs[m, 0], y=Xs[m, 1], mode="markers", name=f"class {c}",
                                 marker=dict(size=9, color=color_of(1 + c),
                                             line=dict(color="white", width=1))))
    with d1:
        show(fig, height=400, title=f"Decision regions after {ep} epochs")
    with d2:
        st.metric("Epochs", ep)
        st.metric("Training accuracy", f"{acc:.1%}")
        st.caption("At epoch 0 the weights are random. A few updates later the "
                   "boundary bends around the data.")

    # ------------------------------------------------------------ conclusion
    sec("🏁 Conclusion", "What this project shows.")
    left, right = st.columns([3, 2])
    with left:
        takeaways = [
            "A neural network is just <b>matrix multiplications + non-linear activations</b> stacked in layers.",
            "<b>Backpropagation</b> is the chain rule applied layer by layer - and a numerical "
            "gradient check proves our implementation is correct.",
            "The <b>learning rate</b> matters: too small is slow, too large oscillates or diverges.",
            "Big models on little data <b>overfit</b>; <b>L1, L2, weight decay and dropout</b> "
            "trade a bit of training accuracy for better generalisation.",
            "Always judge a model on data it has never seen: <b>train / validation / test</b> "
            "splits and <b>early stopping</b> keep us honest.",
        ]
        for i, t in enumerate(takeaways, 1):
            st.markdown(f"<div class='take'><div class='n'>{i}</div><div>{t}</div></div>",
                        unsafe_allow_html=True)
    with right:
        st.markdown(
            "<div class='conclusion'>Building every piece by hand turns "
            "<i>“deep learning”</i> from a black box into a handful of simple, "
            "understandable ideas. Once you have seen a gradient flow backwards through "
            "your own code, frameworks such as PyTorch or TensorFlow stop being magic - "
            "they are the same ideas, only faster and bigger."
            "<br><br><b>Where next?</b> convolutional networks, recurrent networks and "
            "attention all reuse exactly this forward / backward / update loop."
            "</div>", unsafe_allow_html=True)

    st.markdown("<br><b>Built with</b><br>"
                "<span class='tag'>Python</span><span class='tag'>NumPy</span>"
                "<span class='tag'>Streamlit</span><span class='tag'>Plotly</span>"
                "<span class='tag'>pandas</span><span class='tag'>scikit-learn (digits only)</span>",
                unsafe_allow_html=True)
    st.markdown("<div class='footer'>Neural Networks Project · made with 🧠 and a lot of matrix multiplications</div>",
                unsafe_allow_html=True)