"""Sections 1 + 2 together: the user chooses Forward or Backward."""
import streamlit as st

from views import forward_view, backprop_view

MODES = {
    "forward": "➡️ Forward propagation",
    "backward": "⬅️ Backpropagation (loss, gradients, weight update)",
}


def render(cfg):
    mode = st.radio("What do you want to see?", list(MODES),
                    format_func=MODES.get, horizontal=True, key="fb_mode")
    st.divider()
    if mode == "forward":
        forward_view.render(cfg)
    else:
        backprop_view.render(cfg)