"""TurbineIQ: predict a gas turbine's NOx and CO emissions from its operating conditions.

Run from the project root:
    streamlit run app.py
"""

from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from turbineiq import database as db
from turbineiq.config import DATABASE_PATH, FEATURE_COLUMNS, FEATURES, TARGETS
from turbineiq.modelling import load_model_bundle, predict_frame, predict_nox
from turbineiq.monitoring import flag_high_co, flag_high_nox

st.set_page_config(page_title="TurbineIQ", page_icon="⚙️", layout="wide",
                   initial_sidebar_state="collapsed")

AMBIENT = ["ambient_temperature", "ambient_pressure", "ambient_humidity"]
TURBINE = [c for c in FEATURE_COLUMNS if c not in AMBIENT]
FLAGGERS = {"nox": flag_high_nox, "co": flag_high_co}

# Light-mode steps of the validated reference palette (dataviz skill).
MEASURED = "#257de0"   # categorical slot 1
ESTIMATE = "#f47230"   # categorical slot 2
FLAG = "#dc3c3d"       # status: critical, always paired with a marker shape and label
INK, INK_2, LINE = "#172033", "#5b6475", "#e6e9f0"
# Interface accents for each emission (cards and chips, not chart data).
ACCENT = {"nox": "#6a4ce2", "co": "#00a888"}

# ===================================================================== style
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

#MainMenu, header[data-testid="stHeader"], footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"],
[data-testid="stAppDeployButton"] {{ display: none !important; }}

html, body, .stApp, .stMarkdown, button, input, label {{
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif !important; }}
.stApp {{ background:
  radial-gradient(1200px 500px at 100% -10%, rgba(36,87,214,.08), transparent 60%),
  radial-gradient(900px 400px at -10% 10%, rgba(0,168,136,.07), transparent 60%), #f5f7fb; }}
.block-container {{ max-width: 1200px; padding: clamp(.8rem, 3vw, 2.2rem) clamp(.8rem, 3vw, 2.2rem) 3rem; }}

/* ---------- animation ---------- */
@keyframes tiq-rise {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes tiq-pop {{ 0% {{ opacity: 0; transform: scale(.96); }} 100% {{ opacity: 1; transform: none; }} }}
@keyframes tiq-grow {{ from {{ width: 0; }} }}
@keyframes tiq-slide {{ from {{ left: 0; }} }}
@keyframes tiq-shift {{ 0% {{ background-position: 0% 50%; }} 50% {{ background-position: 100% 50%; }} 100% {{ background-position: 0% 50%; }} }}
@keyframes tiq-float {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-6px); }} }}

/* ---------- hero ---------- */
.tiq-hero {{ position: relative; overflow: hidden; border-radius: 22px; color: #fff;
  padding: clamp(1.4rem, 4vw, 2.6rem) clamp(1.2rem, 4vw, 2.6rem);
  background: linear-gradient(120deg, #0b2a5b, #2457d6, #0a9f8f, #2457d6);
  background-size: 300% 300%; animation: tiq-shift 16s ease infinite, tiq-rise .6s ease both;
  box-shadow: 0 18px 40px -18px rgba(36,87,214,.55); }}
.tiq-hero::after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
  border-radius: 50%; background: rgba(255,255,255,.08); animation: tiq-float 7s ease-in-out infinite; }}
.tiq-hero .tiq-title {{ font-size: clamp(2rem, 5.5vw, 3.2rem); font-weight: 800; letter-spacing: -.02em;
  margin: 0; padding: 0; color: #fff !important; line-height: 1.05; }}
.tiq-hero .tiq-title .iq {{ color: #ffd166 !important; }}
.tiq-hero p {{ font-size: clamp(1rem, 2.2vw, 1.2rem); margin: .6rem 0 1.1rem; color: rgba(255,255,255,.92);
  max-width: 40rem; }}
.tiq-chips {{ display: flex; flex-wrap: wrap; gap: .5rem; }}
.tiq-chip {{ background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); border-radius: 999px;
  padding: .3rem .8rem; font-size: .85rem; color: #fff; backdrop-filter: blur(4px); }}

/* ---------- section cards ---------- */
.st-key-card_predict, .st-key-card_history, .st-key-card_accuracy {{
  background: #fff; border: 1px solid {LINE}; border-radius: 20px;
  padding: clamp(1rem, 3vw, 1.8rem); margin-top: 1.4rem;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 12px 32px -12px rgba(16,24,40,.12);
  animation: tiq-rise .7s ease both; }}
.st-key-card_history {{ animation-delay: .08s; }}
.st-key-card_accuracy {{ animation-delay: .16s; }}
.tiq-h {{ display: flex; align-items: center; gap: .7rem; margin-bottom: .2rem; }}
.tiq-h .ico {{ width: 2.2rem; height: 2.2rem; border-radius: 12px; display: grid; place-items: center;
  font-size: 1.1rem; color: #fff; flex: none; }}
.tiq-h h2 {{ font-size: clamp(1.15rem, 2.6vw, 1.45rem); font-weight: 700; margin: 0; padding: 0; color: {INK}; }}
.tiq-sub {{ color: {INK_2}; font-size: .93rem; margin: .1rem 0 .9rem; }}
.tiq-group {{ display: flex; align-items: center; gap: .45rem; color: {INK}; font-weight: 600;
  font-size: .9rem; margin: .9rem 0 .15rem; }}
.tiq-group::before {{ content: ""; width: 8px; height: 8px; border-radius: 50%; background: #2457d6; }}
.tiq-group.turb::before {{ background: {ESTIMATE}; }}
div[data-testid="stNumberInput"] label p {{ font-size: .82rem; color: {INK_2}; }}

/* ---------- buttons ---------- */
div[data-testid="stFormSubmitButton"] button, .st-key-load_btn button {{
  border-radius: 12px; font-weight: 600; transition: transform .15s ease, box-shadow .15s ease; }}
div[data-testid="stFormSubmitButton"] button {{ min-height: 3rem; font-size: 1rem; border: none;
  background: linear-gradient(120deg, #2457d6, #0a9f8f); color: #fff;
  box-shadow: 0 10px 22px -10px rgba(36,87,214,.7); }}
div[data-testid="stFormSubmitButton"] button:hover {{ transform: translateY(-2px); color: #fff;
  box-shadow: 0 14px 26px -10px rgba(36,87,214,.8); }}
.st-key-load_btn button:hover {{ transform: translateY(-1px); }}

/* ---------- result ---------- */
.tiq-empty {{ border: 2px dashed {LINE}; border-radius: 18px; padding: 2.2rem 1.2rem; text-align: center;
  color: {INK_2}; animation: tiq-rise .5s ease both; }}
.tiq-empty .big {{ font-size: 2.4rem; animation: tiq-float 3s ease-in-out infinite; display: inline-block; }}
.tiq-result {{ border-radius: 18px; padding: 1.2rem 1.3rem; margin-bottom: 1rem; color: {INK};
  background: linear-gradient(180deg, var(--soft), #fff 70%); border: 1px solid {LINE};
  border-top: 4px solid var(--accent); animation: tiq-pop .45s ease both; }}
.tiq-result + .tiq-result {{ animation-delay: .12s; }}
.tiq-result .name {{ font-weight: 600; color: var(--accent); font-size: .9rem; letter-spacing: .02em; }}
.tiq-result .val {{ font-size: clamp(2.4rem, 7vw, 3.2rem); font-weight: 800; letter-spacing: -.02em;
  line-height: 1.1; animation: tiq-rise .6s .1s ease both; }}
.tiq-result .val small {{ font-size: 1rem; font-weight: 500; color: {INK_2}; margin-left: .3rem; }}
.tiq-result .hint {{ color: {INK_2}; font-size: .86rem; }}
.tiq-gauge {{ margin: .9rem 0 .2rem; }}
.tiq-track {{ position: relative; height: 10px; border-radius: 999px;
  background: linear-gradient(90deg, #d7f2ea, #fde7c9, #fbd3d3); }}
.tiq-marker {{ position: absolute; top: 50%; width: 18px; height: 18px; margin: -9px 0 0 -9px;
  border-radius: 50%; background: #fff; border: 4px solid var(--accent);
  box-shadow: 0 2px 6px rgba(16,24,40,.25); animation: tiq-slide 1s cubic-bezier(.2,.8,.2,1) both; }}
.tiq-scale {{ display: flex; justify-content: space-between; font-size: .75rem; color: {INK_2}; margin-top: .3rem; }}
.tiq-actual {{ display: flex; flex-wrap: wrap; gap: .4rem 1.4rem; margin-top: .9rem; padding-top: .8rem;
  border-top: 1px dashed {LINE}; font-size: .9rem; }}
.tiq-actual b {{ font-size: 1.15rem; }}
.tiq-pill {{ display: inline-block; border-radius: 999px; padding: .1rem .6rem; font-size: .78rem; font-weight: 600; }}

/* ---------- stat tiles ---------- */
.tiq-tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 190px), 1fr));
  gap: .8rem; margin: .4rem 0 1rem; }}
.tiq-tile {{ border-radius: 16px; padding: .9rem 1rem; background: #f8fafd; border: 1px solid {LINE};
  animation: tiq-rise .55s ease both; transition: transform .15s ease, box-shadow .15s ease; }}
.tiq-tile:hover {{ transform: translateY(-2px); box-shadow: 0 10px 20px -14px rgba(16,24,40,.35); }}
.tiq-tile:nth-child(2) {{ animation-delay: .07s; }}
.tiq-tile:nth-child(3) {{ animation-delay: .14s; }}
.tiq-tile .k {{ color: {INK_2}; font-size: .8rem; font-weight: 500; display: flex; align-items: center; gap: .4rem; }}
.tiq-tile .k i {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.tiq-tile .v {{ font-size: clamp(1.4rem, 3.4vw, 1.7rem); font-weight: 700; color: {INK}; margin-top: .15rem; }}
.tiq-tile .v small {{ font-size: .85rem; font-weight: 500; color: {INK_2}; margin-left: .2rem; }}
.tiq-legend {{ display: flex; flex-wrap: wrap; gap: .3rem 1.2rem; color: {INK_2}; font-size: .85rem; }}
.tiq-legend span::before {{ content: ""; display: inline-block; width: 14px; height: 3px; border-radius: 2px;
  background: var(--c); vertical-align: middle; margin-right: .4rem; }}
.tiq-legend span.tri::before {{ content: "▲"; width: auto; height: auto; background: none; color: {FLAG};
  font-size: .8rem; }}
.tiq-foot {{ text-align: center; color: {INK_2}; font-size: .8rem; margin-top: 2rem; }}

/* ---------- responsive ---------- */
@media (max-width: 1000px) {{
  .st-key-predict_row > div > div[data-testid="stHorizontalBlock"],
  .st-key-predict_row > div[data-testid="stHorizontalBlock"] {{ flex-direction: column; flex-wrap: wrap; }}
  .st-key-predict_row > div > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
  .st-key-predict_row > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
    width: 100% !important; min-width: 100% !important; flex: 1 1 100% !important; }}
}}
/* pills wrap onto new lines instead of running off small screens */
.st-key-history_year, .st-key-history_target, .st-key-accuracy_target {{ max-width: 100%; }}
div[data-testid="stButtonGroup"] > div {{ flex-wrap: wrap; row-gap: .4rem; }}
@media (max-width: 640px) {{
  .tiq-hero::after {{ display: none; }}
  .tiq-chip {{ font-size: .78rem; }}
}}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style>
""",
    unsafe_allow_html=True,
)


def section_header(icon: str, color: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="tiq-h"><div class="ico" style="background:{color}">{icon}</div><h2>{title}</h2></div>'
        f'<p class="tiq-sub">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def tiles(items: list[tuple[str, str, str, str]]) -> None:
    """items: (label, value, unit, dot colour)."""
    html = "".join(
        f'<div class="tiq-tile"><div class="k"><i style="background:{c}"></i>{k}</div>'
        f'<div class="v">{v}<small>{u}</small></div></div>'
        for k, v, u, c in items
    )
    st.markdown(f'<div class="tiq-tiles">{html}</div>', unsafe_allow_html=True)


def chart_theme(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="transparent", font="Inter")
        .configure_view(stroke=None)
        .configure_axis(gridColor="#eef1f6", domainColor=LINE, tickColor=LINE, labelColor=INK_2,
                        titleColor=INK_2, labelFontSize=11, titleFontSize=11, titleFontWeight="normal",
                        labelPadding=6)
        .configure_axisX(grid=False)
    )


def soft(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},.07)"


# ============================================================= data access
@st.cache_resource
def database_path() -> str:
    return str(db.ensure_database(DATABASE_PATH))


@st.cache_data
def observations() -> pd.DataFrame:
    conn = db.connect(database_path())
    try:
        df = db.fetch_observations(conn)
    finally:
        conn.close()
    for key, spec in TARGETS.items():
        flags = FLAGGERS[key](df[spec["column"]])
        df[f"{key}_baseline"] = flags["baseline_median"].to_numpy()
        df[f"{key}_flag"] = flags["flagged"].to_numpy()
    return df


@st.cache_resource
def models() -> dict:
    return {key: load_model_bundle(spec["model_path"]) for key, spec in TARGETS.items()}


@st.cache_data
def reports() -> dict:
    return {key: json.loads(spec["report_path"].read_text(encoding="utf-8")) for key, spec in TARGETS.items()}


@st.cache_data
def test_year() -> pd.DataFrame:
    bundles = models()
    obs = observations()
    year = bundles["nox"]["test_year"]
    test = obs[obs["year"] == year].copy()
    for key, b in bundles.items():
        assert b["test_year"] == year
        test[f"{key}_estimate"] = predict_frame(b, test)
    return test


@st.cache_data
def sorted_history(column: str) -> np.ndarray:
    return np.sort(observations()[column].to_numpy())


try:
    obs = observations()
    bundles = models()
    reps = reports()
except FileNotFoundError as exc:
    st.error(f"TurbineIQ is not set up yet: {exc}")
    st.stop()

examples = test_year()
label = {c: f"{FEATURES[c][0]} ({FEATURES[c][2]})" for c in FEATURE_COLUMNS}

# ===================================================================== hero
st.markdown(
    f"""<div class="tiq-hero">
<div class="tiq-title">Turbine<span class="iq">IQ</span></div>
<p>Predict a gas turbine's NOx and CO emissions from its operating conditions.</p>
<div class="tiq-chips">
  <span class="tiq-chip">{len(obs):,} hourly readings</span>
  <span class="tiq-chip">2011 – 2015</span>
  <span class="tiq-chip">Industrial gas turbine</span>
</div></div>""",
    unsafe_allow_html=True,
)

# ================================================================== predict
def load_example(hour: int) -> None:
    row = examples.loc[examples["hour_index"] == hour].iloc[0]
    st.session_state["example_hour"] = int(hour)
    st.session_state["example_values"] = {c: float(round(row[c], 2)) for c in FEATURE_COLUMNS}
    for c in FEATURE_COLUMNS:
        st.session_state[f"in_{c}"] = st.session_state["example_values"][c]
    st.session_state.pop("prediction", None)


def load_random_example() -> None:
    load_example(int(np.random.default_rng().choice(examples["hour_index"])))


if "example_hour" not in st.session_state:
    load_example(int(examples["hour_index"].iloc[len(examples) // 2]))

CHOICES = {"NOx": ["nox"], "CO": ["co"], "Both": ["nox", "co"]}

with st.container(key="card_predict"):
    section_header("⚡", "linear-gradient(135deg,#2457d6,#0a9f8f)", "Predict emissions",
                   "Enter the operating conditions, choose an emission and press Predict.")
    with st.container(key="predict_row"):
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.button("↻  Fill with a real reading", key="load_btn", on_click=load_random_example,
                      help="Loads conditions recorded in 2015, so you can compare the prediction "
                           "with what was actually measured.")
            with st.form("predict_form", border=False):
                choice = st.segmented_control("Emission to predict", list(CHOICES), default="Both",
                                              key="target_choice")
                for title, cols, css in (("Ambient conditions", AMBIENT, ""),
                                         ("Turbine operation", TURBINE, " turb")):
                    st.markdown(f'<div class="tiq-group{css}">{title}</div>', unsafe_allow_html=True)
                    grid = st.columns(3)
                    for i, c in enumerate(cols):
                        with grid[i % 3]:
                            st.number_input(label[c], min_value=float(obs[c].min()),
                                            max_value=float(obs[c].max()), key=f"in_{c}", format="%.2f")
                submitted = st.form_submit_button("Predict emissions", type="primary",
                                                  width="stretch", key="predict_btn")

        if submitted:
            values = {c: st.session_state[f"in_{c}"] for c in FEATURE_COLUMNS}
            keys = CHOICES.get(choice or "Both", CHOICES["Both"])
            real = all(abs(values[c] - st.session_state["example_values"][c]) < 1e-9 for c in FEATURE_COLUMNS)
            try:
                results = {k: predict_nox(bundles[k], values)[0] for k in keys}
            except ValueError as exc:
                st.session_state["prediction"] = {"error": str(exc)}
            else:
                st.session_state["prediction"] = {
                    "results": results, "values": values,
                    "hour": st.session_state["example_hour"] if real else None,
                }

        with right:
            pred = st.session_state.get("prediction")
            if pred is None:
                st.markdown(
                    '<div class="tiq-empty"><div class="big">🔮</div>'
                    "<p><b>Your prediction will appear here.</b><br>Adjust the conditions and press "
                    "<b>Predict emissions</b>.</p></div>",
                    unsafe_allow_html=True,
                )
            elif "error" in pred:
                st.error(f"Please check the inputs: {pred['error']}")
            else:
                row = (examples.loc[examples["hour_index"] == pred["hour"]].iloc[0]
                       if pred["hour"] is not None else None)
                for key, estimate in pred["results"].items():
                    spec, color = TARGETS[key], ACCENT[key]
                    mae = reps[key]["saved_model"]["test_metrics"]["mae"]
                    hist = sorted_history(spec["column"])
                    pct = float(np.searchsorted(hist, estimate) / len(hist) * 100)
                    p05, p95 = np.percentile(hist, [5, 95])
                    pos = float(np.clip((estimate - p05) / (p95 - p05) * 100, 0, 100))
                    html = (
                        f'<div class="tiq-result" style="--accent:{color};--soft:{soft(color)}">'
                        f'<div class="name">{spec["name"]} ({spec["label"]})</div>'
                        f'<div class="val">{estimate:.1f}<small>{spec["unit"]}</small></div>'
                        f'<div class="hint">Predicted · usually within about ±{mae:.1f} {spec["unit"]}</div>'
                        f'<div class="tiq-gauge"><div class="tiq-track">'
                        f'<div class="tiq-marker" style="left:{pos:.1f}%"></div></div>'
                        f'<div class="tiq-scale"><span>Low</span><span>High</span></div>'
                        f'<div class="hint">Higher than {pct:.0f}% of recorded hours</div></div>'
                    )
                    if row is not None:
                        measured = float(row[spec["column"]])
                        diff = estimate - measured
                        good = abs(diff) <= mae
                        badge = ("background:#d7f2ea;color:#05684f" if good
                                 else "background:#fde7c9;color:#8a4b00")
                        gap = f'{abs(diff):.1f} {spec["unit"]}'
                        side = "higher" if diff > 0 else "lower"
                        verdict = f"✓ Close: {gap} {side}" if good else f"Off by {gap} ({side})"
                        html += (
                            f'<div class="tiq-actual"><span>Actually measured <b>{measured:.1f}</b> '
                            f'{spec["unit"]}</span><span class="tiq-pill" style="{badge}">{verdict}'
                            f"</span></div>"
                        )
                    st.markdown(html + "</div>", unsafe_allow_html=True)

                outside = sorted({FEATURES[c][0].lower() for k in pred["results"] for c in FEATURE_COLUMNS
                                  if not bundles[k]["input_ranges"][c][0] <= pred["values"][c]
                                  <= bundles[k]["input_ranges"][c][1]})
                if outside:
                    st.warning(f"Unusual conditions ({', '.join(outside)}): the model has not seen "
                               "values like these before, so treat this prediction with caution.",
                               icon="⚠️")
                st.caption("Predictions are estimates, not instrument readings."
                           + ("" if row is not None else " You edited the inputs, so there is no "
                              "measured value to compare with."))

# ================================================================== history
with st.container(key="card_history"):
    section_header("📈", "linear-gradient(135deg,#6a4ce2,#2457d6)", "Emissions history",
                   "What the turbine actually emitted, day by day.")
    c1, c2 = st.columns([1, 2], gap="medium")
    with c1:
        h_target = st.pills("Emission", ["NOx", "CO"], default="NOx", key="history_target") or "NOx"
    with c2:
        years = sorted(obs["year"].unique().tolist())
        h_year = st.pills("Year", ["All years"] + years, default="All years", key="history_year") or "All years"
    hk = "nox" if h_target == "NOx" else "co"
    spec = TARGETS[hk]
    col = spec["column"]
    shown = obs if h_year == "All years" else obs[obs["year"] == h_year]
    flagged = shown[shown[f"{hk}_flag"]]
    tiles([
        (f"Average {spec['label']}", f"{shown[col].mean():.1f}", spec["unit"], MEASURED),
        ("Highest reading", f"{shown[col].max():.1f}", spec["unit"], ACCENT[hk]),
        ("Unusually high readings", f"{len(flagged):,}", f"of {len(shown):,} hours", FLAG),
    ])

    daily = shown.assign(day=shown["hour_index"] // 24).groupby("day", as_index=False).agg(
        hour_index=("hour_index", "first"), year=("year", "first"), value=(col, "mean"))
    x = alt.X("hour_index:Q", title=None, scale=alt.Scale(nice=False, zero=False),
              axis=alt.Axis(labels=False, ticks=False, domain=False))
    y_title = f"Daily average {spec['label']} ({spec['unit']})"
    lo = float(np.floor(daily["value"].min() * 0.9))
    area = alt.Chart(daily).mark_area(
        line={"color": MEASURED, "strokeWidth": 1.6}, interpolate="monotone",
        color=alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0,
                           stops=[alt.GradientStop(color="rgba(37,125,224,0.02)", offset=0),
                                  alt.GradientStop(color="rgba(37,125,224,0.35)", offset=1)]),
    ).encode(x=x, y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=False)), y2=alt.datum(lo))
    hover = alt.selection_point(nearest=True, on="pointerover", fields=["hour_index"], empty=False)
    rule = alt.Chart(daily).mark_rule(color=INK_2, strokeWidth=1).encode(
        x=x, opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
        tooltip=[alt.Tooltip("year:O", title="Year"),
                 alt.Tooltip("value:Q", title=y_title, format=".1f")],
    ).add_params(hover)
    marks = alt.Chart(flagged).mark_point(shape="triangle-up", filled=True, size=26, color=FLAG,
                                          opacity=0.8).encode(
        x=x, y=f"{col}:Q",
        tooltip=[alt.Tooltip("year:O", title="Year"),
                 alt.Tooltip(f"{col}:Q", title=f"{spec['label']} reading ({spec['unit']})", format=".1f"),
                 alt.Tooltip(f"{hk}_baseline:Q", title=f"Typical for the month before ({spec['unit']})",
                             format=".1f")])
    layers = [area, rule, marks]
    if h_year == "All years":
        bounds = daily.groupby("year", as_index=False)["hour_index"].min()
        layers = [alt.Chart(bounds).mark_rule(color=LINE).encode(x=x),
                  alt.Chart(bounds).mark_text(align="left", baseline="bottom", dx=5, dy=-4,
                                              color=INK_2, fontSize=11, fontWeight=600, font="Inter"
                                              ).encode(x=x, y=alt.value(300), text="year:O"),
                  *layers]
    st.altair_chart(chart_theme(alt.layer(*layers).properties(height=300)), width="stretch")
    st.markdown(
        f'<div class="tiq-legend"><span style="--c:{MEASURED}">Daily average (measured)</span>'
        f'<span class="tri">Unusually high compared with the month before: worth checking, '
        f"not a confirmed fault</span></div>",
        unsafe_allow_html=True,
    )

# ================================================================= accuracy
with st.container(key="card_accuracy"):
    section_header("🎯", "linear-gradient(135deg,#f47230,#e0457b)", "How accurate are the predictions?",
                   f"Predictions compared with real readings from {bundles['nox']['test_year']}, "
                   "a year the models never saw while they were built.")
    a_target = st.pills("Emission", ["NOx", "CO"], default="NOx", key="accuracy_target") or "NOx"
    ak = "nox" if a_target == "NOx" else "co"
    spec = TARGETS[ak]
    metrics = reps[ak]["saved_model"]["test_metrics"]
    detail = reps[ak]["selected_model_test_detail"]
    tiles([
        ("Typical error", f"±{metrics['mae']:.1f}", spec["unit"], ESTIMATE),
        (f"Within ±{detail['accuracy_band']} {spec['unit']}", f"{detail['share_within_band']:.0%}",
         "of predictions", ACCENT[ak]),
        ("Tested on", f"{len(examples):,}", "hourly readings", MEASURED),
    ])
    cmp_daily = examples.assign(day=examples["hour_index"] // 24).groupby("day", as_index=False).agg(
        hour_index=("hour_index", "first"), Measured=(spec["column"], "mean"),
        Predicted=(f"{ak}_estimate", "mean"))
    long = cmp_daily.melt(["hour_index"], ["Measured", "Predicted"], var_name="series", value_name="value")
    xs = alt.X("hour_index:Q", title=None, scale=alt.Scale(nice=False, zero=False),
               axis=alt.Axis(labels=False, ticks=False, domain=False))
    lines = alt.Chart(long).mark_line(strokeWidth=2, interpolate="monotone").encode(
        x=xs, y=alt.Y("value:Q", title=f"Daily average {spec['label']} ({spec['unit']})",
                      scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", legend=None,
                        scale=alt.Scale(domain=["Measured", "Predicted"], range=[MEASURED, ESTIMATE])))
    hover2 = alt.selection_point(nearest=True, on="pointerover", fields=["hour_index"], empty=False)
    rule2 = alt.Chart(cmp_daily).mark_rule(color=INK_2).encode(
        x=xs, opacity=alt.condition(hover2, alt.value(0.5), alt.value(0)),
        tooltip=[alt.Tooltip("Measured:Q", format=".1f"), alt.Tooltip("Predicted:Q", format=".1f")],
    ).add_params(hover2)
    st.markdown(
        f'<div class="tiq-legend"><span style="--c:{MEASURED}">Measured</span>'
        f'<span style="--c:{ESTIMATE}">Predicted</span></div>',
        unsafe_allow_html=True,
    )
    st.altair_chart(chart_theme((lines + rule2).properties(height=260)), width="stretch")
    direction = "higher" if metrics["bias"] > 0 else "lower"
    reason = ("emissions kept falling after the model was built" if metrics["bias"] > 0
              else "emissions rose in that year")
    st.caption(
        f"Predictions follow the real ups and downs, but run about {abs(metrics['bias']):.1f} "
        f"{spec['unit']} {direction} on average, because {reason}. "
        f"MAE {metrics['mae']:.2f} · RMSE {metrics['rmse']:.2f} {spec['unit']} · R² {metrics['r2']:.2f}"
    )

st.markdown(
    '<div class="tiq-foot">Data: Gas Turbine CO and NOx Emission Data Set, UCI Machine Learning '
    "Repository (CC BY 4.0). Predictions are estimates, not instrument readings.</div>",
    unsafe_allow_html=True,
)
