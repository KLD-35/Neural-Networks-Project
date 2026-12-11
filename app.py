import streamlit as st

from views import (home_view, network_view, regularization_view,
                   classification_view)
from views.common import network_sidebar
from views.ui import inject_css

st.set_page_config(page_title="Neural Networks Project", page_icon="🧠",
                   layout="wide")
inject_css()

SECTIONS = {
    "Home": None,
    "1-2. Forward & Backpropagation": network_view,
    "3. Regularization": regularization_view,
    "4. Classification task": classification_view,
}

with st.sidebar:
    st.title("🧠 NN Project")
    section = st.radio("Section", list(SECTIONS), key="section")
    st.divider()

if section == "Home":
    home_view.render()
elif section == "1-2. Forward & Backpropagation":
    cfg = network_sidebar()
    SECTIONS[section].render(cfg)
else:
    SECTIONS[section].render()