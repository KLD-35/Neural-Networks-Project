"""Settings shared by every section (kept in the sidebar)."""
import streamlit as st

from nn.activations import HIDDEN_ACTIVATIONS


def network_sidebar():
    """Hidden layers / neurons / activation / seed - the same network is
    used by Forward and Backward, so changing it in one section changes it
    in the other."""
    st.sidebar.subheader("Network (shared)")
    n_hidden = st.sidebar.slider("Hidden layers", 2, 5, 2, key="n_hidden")
    neurons = st.sidebar.slider("Neurons per hidden layer", 2, 12, 6, key="neurons")
    act = st.sidebar.selectbox("Hidden activation", HIDDEN_ACTIVATIONS,
                               index=3, key="act")
    seed = int(st.sidebar.number_input("Random seed", 0, 9999, 0, key="seed"))
    return {"n_hidden": n_hidden, "neurons": neurons, "act": act, "seed": seed}