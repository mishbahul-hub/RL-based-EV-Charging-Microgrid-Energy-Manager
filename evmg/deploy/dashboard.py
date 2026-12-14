"""Streamlit dashboard: live demo view + offline results.

  streamlit run evmg/deploy/dashboard.py

Live demo: reads the SQLite log the controller writes (deploy_logs/demo.sqlite)
and refreshes every 2 s. Results: shows results/<config>/summary.md and figures.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB = ROOT / "deploy_logs" / "demo.sqlite"
COLORS = {"house load": "#9c9c9c", "EV charging": "#257de0", "battery (+ charge)": "#00b894",
          "PV output": "#f2a600", "grid import": "#191919"}
COST_COLORS = {"this controller": "#257de0", "uncontrolled (same day)": "#f47230"}

st.set_page_config(page_title="EV microgrid energy manager", layout="wide")


def load() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    if not DB.exists():
        return {}, pd.DataFrame(), pd.DataFrame()
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as db:
        meta = dict(db.execute("SELECT key, value FROM meta").fetchall())
        steps = pd.read_sql("SELECT * FROM steps ORDER BY step", db)
        slots = pd.read_sql("SELECT * FROM slots WHERE step = (SELECT MAX(step) FROM slots) ORDER BY slot", db)
    return meta, steps, slots


def clock(h: float) -> str:
    h = h % 24
    return f"{int(h):02d}:{int(round(h % 1 * 60)) % 60:02d}"


def line_chart(df: pd.DataFrame, x: str, series: dict[str, str], colors: dict, y_title: str,
               rule: float | None = None, height: int = 260) -> alt.Chart:
    long = df[[x] + list(series)].rename(columns=series).melt(x, var_name="series", value_name="value")
    base = alt.Chart(long).encode(
        x=alt.X(f"{x}:Q", title="simulated hours since start", scale=alt.Scale(nice=False)),
        y=alt.Y("value:Q", title=y_title),
        color=alt.Color("series:N", scale=alt.Scale(domain=list(colors), range=list(colors.values())),
                        legend=alt.Legend(orient="top", title=None)),
    )
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", empty=False)
    lines = base.mark_line(strokeWidth=2, interpolate="step-after")
    points = base.mark_point(size=40, filled=True).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip(f"{x}:Q", title="hour", format=".2f"), "series:N",
                 alt.Tooltip("value:Q", format=".2f")]).add_params(hover)
    layers = [lines, points]
    if rule is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [rule]})).mark_rule(strokeDash=[5, 4], color="#666666")
                      .encode(y="y:Q"))
    return alt.layer(*layers).properties(height=height)


@st.fragment(run_every="2s")
def live() -> None:
    meta, steps, slots = load()
    if steps.empty:
        st.info("No demo running yet. Start one with:\n\n"
                "`python -m evmg.deploy.controller --run runs/<run> --local`  (or `--policy rule --local`)")
        return
    dt = float(meta["dt_hours"])
    steps["t_h"] = steps["step"] * dt
    last = steps.iloc[-1]
    n_total = int(round(24 / dt))
    st.caption(f"Controller **{meta['policy']}** · demo day {meta['date']} · config {meta['config']} · "
               f"{float(meta['step_seconds']):g} s per {int(dt * 60)}-min step · step {int(last.step) + 1}/{n_total}")

    k = st.columns(6)
    k[0].metric("Simulated time", clock(float(last.hour)))
    k[1].metric("Price", f"Rs. {last.price:.2f}/kWh")
    k[2].metric("Transformer loading", f"{last.loading_pct:.0f} %",
                delta="over limit" if last.loading_pct > 100 else "within limit",
                delta_color="inverse" if last.loading_pct > 100 else "off")
    saving = last.ref_cum_cost - last.cum_cost
    k[3].metric("Cost so far", f"Rs. {last.cum_cost:,.0f}", delta=f"Rs. {saving:,.0f} vs uncontrolled",
                delta_color="normal")
    k[4].metric("EV energy missed", f"{steps.unmet_kwh.sum():.1f} kWh")
    sensors = "fail-safe!" if last.failsafe else ("no data" if last.n_msgs == 0 else "OK")
    k[5].metric("Hardware link", sensors, delta=f"{int(steps.safety.sum())} safety interventions",
                delta_color="off")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Power flows (kW)**")
        st.altair_chart(line_chart(steps, "t_h", {"house_kw": "house load", "meas_ev_kw": "EV charging",
                                                  "meas_bat_kw": "battery (+ charge)", "pv_kw": "PV output",
                                                  "p_grid_kw": "grid import"}, COLORS, "kW"),
                        width="stretch")
    with right:
        st.markdown("**Transformer loading (%)** - dashed line = rating")
        st.altair_chart(line_chart(steps, "t_h", {"loading_pct": "loading"}, {"loading": "#257de0"}, "%",
                                   rule=100.0), width="stretch")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Cumulative cost (Rs.)**")
        st.altair_chart(line_chart(steps, "t_h", {"cum_cost": "this controller",
                                                  "ref_cum_cost": "uncontrolled (same day)"},
                                   COST_COLORS, "Rs."), width="stretch")
    with right:
        st.markdown("**EV slots now**")
        if not slots.empty:
            view = pd.DataFrame({
                "slot": slots.slot + 1,
                "status": slots.connected.map({1: "connected", 0: "empty"}),
                "still needed (kWh)": slots.remaining_kwh.round(1),
                "hours to departure": slots.hours_left.round(2),
                "charging (kW)": slots.power_kw.round(2),
            })
            st.dataframe(view, hide_index=True, width="stretch")
        st.markdown(f"Home battery SoC: **{last.soc * 100:.0f} %**")
    with st.expander("Step log (table view)"):
        st.dataframe(steps.drop(columns=["wall_ts"]).round(3), hide_index=True, width="stretch")


def results() -> None:
    folders = sorted(p for p in (ROOT / "results").glob("*") if (p / "summary.md").exists())
    if not folders:
        st.info("No results yet. Run `python -m evmg.eval.evaluate --config configs/full.yaml`.")
        return
    folder = st.selectbox("Results folder", folders, format_func=lambda p: p.name)
    st.markdown((folder / "summary.md").read_text(encoding="utf-8"))
    for name in ["training_curves.png", "metrics_bars.png"]:
        if (folder / name).exists():
            st.image(str(folder / name))
    for pattern in ["day_*.png", "loading_*.png"]:
        for f in sorted(folder.glob(pattern)):
            st.image(str(f))


st.title("RL-based EV charging & microgrid energy manager")
page = st.sidebar.radio("View", ["Live demo", "Results"])
live() if page == "Live demo" else results()
