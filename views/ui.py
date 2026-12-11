"""Look & feel shared by every page: CSS, native (Plotly) charts, small
HTML building blocks."""
import numpy as np
import streamlit as st
import plotly.graph_objects as go

PALETTE = ["#8B6CFF", "#22D3EE", "#F472B6", "#FBBF24", "#34D399", "#F87171",
           "#60A5FA", "#A3E635", "#FB923C", "#C084FC"]
GRID = "rgba(255,255,255,0.08)"
DIVERGING = [[0.0, "#3B82F6"], [0.5, "#1E2742"], [1.0, "#F59E0B"]]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Inter', sans-serif !important; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #151d3b 0%, #0b1020 100%);
    border-right: 1px solid rgba(255,255,255,.06);
}
section[data-testid="stSidebar"] h1 { font-weight: 800; letter-spacing: -.5px; }

/* ---------- hero ---------- */
.hero {
    display: flex; align-items: center; justify-content: space-between; gap: 2rem;
    background: linear-gradient(120deg, #5b3df5, #8b6cff 35%, #22d3ee 100%);
    background-size: 200% 200%; animation: shift 10s ease infinite;
    border-radius: 28px; padding: 2.6rem 3rem; color: #fff; overflow: hidden;
    box-shadow: 0 25px 70px rgba(91,61,245,.35);
    position: relative;
}
.hero::after { content: ""; position: absolute; width: 420px; height: 420px; right: -120px; top: -160px;
    background: radial-gradient(circle, rgba(255,255,255,.22), transparent 65%); }
.hero h1 { font-size: 3.1rem; font-weight: 800; line-height: 1.08; margin: .2rem 0 .8rem; letter-spacing: -1.2px; color:#fff; }
.hero p  { font-size: 1.12rem; opacity: .94; max-width: 640px; margin: 0 0 1.2rem; line-height: 1.6; color:#fff; }
.hero .chip { display: inline-block; background: rgba(255,255,255,.18); backdrop-filter: blur(6px);
    border: 1px solid rgba(255,255,255,.28); border-radius: 999px; padding: .28rem .9rem;
    margin: 0 .4rem .4rem 0; font-size: .85rem; font-weight: 600; }
.hero svg { flex: 0 0 auto; filter: drop-shadow(0 8px 24px rgba(0,0,0,.25)); }
@keyframes shift { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
@keyframes pulse { 0%,100%{opacity:.55; r:8} 50%{opacity:1; r:10.5} }
@keyframes flow  { to { stroke-dashoffset: -24; } }
.hero .node { animation: pulse 2.6s ease-in-out infinite; }
.hero .edge { stroke-dasharray: 4 8; animation: flow 1.6s linear infinite; }

/* ---------- section titles ---------- */
.sec-title { font-size: 1.7rem; font-weight: 800; letter-spacing: -.5px; margin: 2.4rem 0 .3rem; }
.sec-sub { opacity: .7; margin-bottom: 1.1rem; }
.pagehead { background: linear-gradient(90deg, rgba(139,108,255,.18), rgba(34,211,238,.06));
    border: 1px solid rgba(139,108,255,.25); border-radius: 20px; padding: 1.2rem 1.6rem; margin-bottom: 1.2rem; }
.pagehead h2 { margin: 0; font-size: 1.8rem; font-weight: 800; letter-spacing: -.5px; }
.pagehead p { margin: .3rem 0 0; opacity: .75; }

/* ---------- cards ---------- */
.card { background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.09); border-radius: 20px;
    padding: 1.4rem 1.4rem 1.2rem; height: 270px; transition: all .22s ease; }
.card:hover { transform: translateY(-5px); border-color: #8b6cff; box-shadow: 0 16px 40px rgba(139,108,255,.25); }
.card .icon { font-size: 2.1rem; width: 58px; height: 58px; display:flex; align-items:center; justify-content:center;
    border-radius: 16px; background: linear-gradient(135deg, rgba(139,108,255,.35), rgba(34,211,238,.25)); margin-bottom: .8rem; }
.card h4 { margin: 0 0 .4rem; font-size: 1.1rem; font-weight: 700; }
.card p, .card li { opacity: .78; font-size: .93rem; line-height: 1.5; }
.card ul { padding-left: 1.1rem; margin: .2rem 0 0; }

/* ---------- pipeline ---------- */
.pipe { display: flex; align-items: stretch; gap: .6rem; flex-wrap: wrap; }
.pipe .step { flex: 1 1 150px; background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.09);
    border-radius: 16px; padding: 1rem; text-align: center; position: relative; }
.pipe .step b { display:block; font-size: 1rem; margin: .3rem 0 .2rem; }
.pipe .step span { opacity: .7; font-size: .85rem; }
.pipe .num { width: 30px; height: 30px; border-radius: 50%; margin: 0 auto; display:flex; align-items:center;
    justify-content:center; font-weight:800; background: linear-gradient(135deg,#8b6cff,#22d3ee); color:#fff; }
.pipe .arrow { align-self: center; font-size: 1.5rem; opacity: .5; }

/* ---------- takeaways / conclusion ---------- */
.take { display:flex; gap:.9rem; align-items:flex-start; background: rgba(255,255,255,.04);
    border-left: 4px solid #8b6cff; border-radius: 12px; padding: .9rem 1.1rem; margin-bottom: .7rem; }
.take .n { font-weight: 800; font-size: 1.2rem; color: #22d3ee; min-width: 1.6rem; }
.take div { opacity: .9; line-height: 1.5; }
.conclusion { background: linear-gradient(135deg, rgba(139,108,255,.20), rgba(34,211,238,.10));
    border: 1px solid rgba(139,108,255,.35); border-radius: 24px; padding: 1.8rem 2rem; line-height: 1.75; font-size: 1.04rem; }
.tag { display:inline-block; background: rgba(139,108,255,.18); border:1px solid rgba(139,108,255,.4);
    border-radius: 999px; padding: .25rem .85rem; margin: .2rem .35rem .2rem 0; font-size:.85rem; font-weight:600; }
.footer { text-align:center; opacity:.55; margin: 2.5rem 0 .5rem; font-size:.9rem; }

/* ---------- native widgets ---------- */
div[data-testid="stMetric"] { background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.09);
    border-radius: 16px; padding: .9rem 1.1rem; }
div[data-testid="stMetricValue"] { font-weight: 800; }
.stTabs [data-baseweb="tab-list"] { gap: .4rem; }
.stTabs [data-baseweb="tab"] { border-radius: 12px 12px 0 0; padding: .55rem 1.1rem; background: rgba(255,255,255,.03); }
.stTabs [aria-selected="true"] { background: rgba(139,108,255,.22) !important; }
.stButton > button, .stFormSubmitButton > button { border-radius: 12px; font-weight: 600; transition: all .18s ease;
    border: 1px solid rgba(139,108,255,.55); }
.stButton > button:hover, .stFormSubmitButton > button:hover { transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(139,108,255,.45); border-color: #8b6cff; }
div[data-testid="stPlotlyChart"] { background: rgba(255,255,255,.03); border: 1px solid rgba(255,255,255,.07);
    border-radius: 18px; padding: .4rem; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
div[data-testid="stExpander"] { border-radius: 14px; border: 1px solid rgba(255,255,255,.09); }
hr { border-color: rgba(255,255,255,.08) !important; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(icon, title, subtitle=""):
    st.markdown(f"<div class='pagehead'><h2>{icon} {title}</h2>"
                f"<p>{subtitle}</p></div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# native charts
# ----------------------------------------------------------------------
def style(fig, height=380, title=None, legend=True):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=height, colorway=PALETTE, margin=dict(l=14, r=14, t=46 if title else 14, b=14),
        font=dict(family="Inter, sans-serif", size=12),
        title=dict(text=title, font=dict(size=14), x=0.02) if title else None,
        showlegend=legend,
        legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor="#1b2447", font_size=12))
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def show(fig, height=380, title=None, legend=True):
    st.plotly_chart(style(fig, height, title, legend), use_container_width=True,
                    config={"displayModeBar": False})


def color_of(i):
    return PALETTE[i % len(PALETTE)]


def hex_rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def class_heatmap(gx, gy, pred, k, opacity=0.35):
    """Decision regions as a discrete heatmap (one colour per class)."""
    scale = []
    for i in range(k):
        scale += [[i / k, color_of(i)], [(i + 1) / k, color_of(i)]]
    return go.Heatmap(x=gx[0], y=gy[:, 0], z=pred, zmin=-0.5, zmax=k - 0.5,
                      colorscale=scale, opacity=opacity, showscale=False,
                      hoverinfo="skip")


def hero_svg(sizes=(3, 5, 5, 2), w=330, h=250):
    """A small animated network drawn with inline SVG."""
    xs = np.linspace(40, w - 40, len(sizes))
    pts = []
    for x, n in zip(xs, sizes):
        ys = np.linspace(40, h - 40, n) if n > 1 else [h / 2]
        pts.append([(x, y) for y in ys])
    parts = [f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}'>"]
    for l in range(len(sizes) - 1):
        for (x0, y0) in pts[l]:
            for (x1, y1) in pts[l + 1]:
                parts.append(f"<line class='edge' x1='{x0:.0f}' y1='{y0:.0f}' x2='{x1:.0f}' "
                             f"y2='{y1:.0f}' stroke='rgba(255,255,255,.45)' stroke-width='1.2'/>")
    k = 0
    for layer in pts:
        for (x, y) in layer:
            parts.append(f"<circle class='node' cx='{x:.0f}' cy='{y:.0f}' r='9' fill='#fff' "
                         f"style='animation-delay:{(k % 7) * 0.35:.2f}s'/>")
            k += 1
    parts.append("</svg>")
    return "".join(parts)