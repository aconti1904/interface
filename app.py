"""
Censere MVP - valuation of a company + scenarios.

Run with: streamlit run app.py

Uses the model in models/model.pkl (train it with `python -m pipeline.train`).
If the file is missing, the app falls back to a fake model.
The form works in $M; the model works in $: model_input() converts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from preproc.parameters.parameters import INDUSTRIES

st.set_page_config(page_title="Censere", page_icon="📈", layout="wide")

# Industry groups from the SIC code, as in training (preproc/parameters/parameters.py)
SECTORS = list(INDUSTRIES)

# Features of the FAKE model only (amounts in $M, shares in millions).
# The real model's features are saved with it, in models/model.pkl.
FAKE_FEATURES = [
    "revenue", "revenue_prev",
    "cost_of_sales", "opex", "rnd", "interest", "taxes",
    "operating_income", "net_income",
    "total_assets", "cash", "inventory", "ppe", "goodwill",
    "total_liabilities", "debt", "leases",
    "equity", "retained_earnings",
    "cfo", "cfi", "cff", "capex", "dividends", "buybacks",
    "shares_outstanding",
]

# Default values for the fields left empty, as share of revenue
# TODO: use the sector medians from the dataset
TYPICAL_RATIO = {
    "inventory": 0.05, "ppe": 0.25, "goodwill": 0.10, "leases": 0.04,
    "retained_earnings": 0.20, "cfi": -0.08, "cff": -0.02,
    "dividends": 0.01, "buybacks": 0.01,
}
TAX_RATE = 0.21

# --------------------------------------------------------------------------
# Scenario levers and their range (% change)
# TODO: take the ranges from the data with ranges_from_data()
# --------------------------------------------------------------------------
LEVERS = {
    "revenue": ("Revenue", -50, 50),
    "cost_of_sales": ("Cost of sales (efficiency)", -30, 30),
    "opex": ("Operating costs and R&D", -30, 50),
    "debt": ("Debt", -50, 100),
    "cash": ("Cash", -50, 100),
    "capex": ("Capex", -50, 100),
    "shares": ("New shares issued", 0, 30),
}

PRESETS = {
    "📉 Recession": {"revenue": -20, "cost_of_sales": 5, "cash": -20},
    "🚀 Growth push": {"revenue": 30, "opex": 25, "shares": 10, "cash": 20},
    "✂️ Cost cutting": {"opex": -20, "cost_of_sales": -10, "revenue": -5},
    "🏦 Debt-funded expansion": {"debt": 60, "capex": 80, "revenue": 15},
}


def ranges_from_data(hist: pd.DataFrame, cols=("revenue", "opex", "debt", "cash", "capex")) -> dict:
    """5th-95th percentile of the yearly changes in the dataset (one row per company and year)."""
    out = {}
    h = hist.sort_values(["company", "year"])
    for c in cols:
        chg = h.groupby("company")[c].pct_change().replace([np.inf, -np.inf], np.nan).dropna() * 100
        out[c] = (int(chg.quantile(0.05)), int(chg.quantile(0.95)))
    return out


# --------------------------------------------------------------------------
# 1. MODEL
# --------------------------------------------------------------------------
class FakeModel:
    """Fake model with the same interface as a sklearn regressor, returns valuation in $M."""

    SECTOR_MULTIPLE = {"software": 6.0, "pharma_biotech": 4.5, "healthcare": 4.0, "tech_hardware": 3.5,
                       "consumer": 1.8, "industrials": 1.5}

    def __init__(self, sector: str):
        self.mult = self.SECTOR_MULTIPLE.get(sector, 2.5)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        growth = (X["revenue"] / X["revenue_prev"] - 1).clip(-0.5, 1.0)
        fcf = X["cfo"] - X["capex"]
        v = (X["revenue"] * self.mult * (1 + 1.5 * growth)
             + 8 * X["operating_income"] + 4 * fcf + X["cash"] - 0.8 * X["debt"])
        return np.maximum(v, 0.3 * X["revenue"]).to_numpy()


MODEL_PATH = Path(__file__).parent / "models" / "model.pkl"


@st.cache_resource
def load_real_model():
    """The dict saved by pipeline/train.py (pipeline, features, metrics...), or None."""
    if MODEL_PATH.exists():
        import joblib
        return joblib.load(MODEL_PATH)
    return None


def get_model(sector: str):
    real = load_real_model()
    return (real, False) if real is not None else (FakeModel(sector), True)


def _ratio(a: float, b: float) -> float:
    return a / b if b else np.nan


def model_row(x: dict) -> dict:
    """
    The app's numbers ($M) -> the market-data CSV columns the app can fill ($, ratios as fractions).
    Columns the form doesn't ask for (employees, customers, TAM, funding, current ratio...)
    are left out: the model's imputer fills them with the training median.
    Market-price columns (market_cap, enterprise_value, pe_ratio, ev_to_ebitda, share_price)
    are never inputs: they are, or contain, the valuation we predict.
    """
    M = 1e6
    revenue = x["revenue"] * M
    gross_profit = (x["revenue"] - x["cost_of_sales"]) * M
    ebitda = (x["operating_income"] + x["non_cash_items"]) * M  # D&A ~ non-cash items
    net_income = x["net_income"] * M
    equity = x["equity"] * M
    total_assets = x["total_assets"] * M
    return {
        "annual_revenue": revenue,
        "revenue_growth": x["revenue"] / x["revenue_prev"] - 1,
        "gross_profit": gross_profit,
        "gross_profit_margin": _ratio(gross_profit, revenue),
        "ebitda": ebitda,
        "ebitda_margin": _ratio(ebitda, revenue),
        "operating_income": x["operating_income"] * M,
        "net_income": net_income,
        "free_cash_flow": (x["cfo"] - x["capex"]) * M,
        "operating_cash_flow": x["cfo"] * M,
        "total_assets": total_assets,
        "total_liabilities": x["total_liabilities"] * M,
        "total_debt": x["debt"] * M,
        "cash_and_equivalents": x["cash"] * M,
        "shareholders_equity": equity,
        "debt_to_equity": _ratio(x["debt"] * M, equity),
        "return_on_assets": _ratio(net_income, total_assets),
        "return_on_equity": _ratio(net_income, equity),
        "capex": x["capex"] * M,
        "shares_outstanding": x["shares_outstanding"] * M,
        "industry": x["industry"],
    }


def model_input(x: dict, features: list) -> pd.DataFrame:
    """One row with exactly the model's features; the ones the app can't fill are NaN."""
    return pd.DataFrame([model_row(x)]).reindex(columns=features)


def predict(model, x: dict) -> float:
    """Valuation in $M."""
    if isinstance(model, FakeModel):
        return float(model.predict(pd.DataFrame([x])[FAKE_FEATURES])[0])
    log10_usd = float(model["pipeline"].predict(model_input(x, model["features"]))[0])
    return 10 ** log10_usd / 1e6


# --------------------------------------------------------------------------
# 2. DERIVED FEATURES (recomputed so the numbers stay consistent)
# --------------------------------------------------------------------------
def complete(x: dict) -> dict:
    """Fills the missing features and recomputes the derived ones."""
    x = dict(x)
    for k, r in TYPICAL_RATIO.items():
        if x.get(k) is None:
            x[k] = r * x["revenue"]
    x["operating_income"] = x["revenue"] - x["cost_of_sales"] - x["opex"] - x["rnd"]
    x["interest"] = x["debt"] * x["interest_rate"]
    x["taxes"] = max(0.0, (x["operating_income"] - x["interest"]) * TAX_RATE)
    x["net_income"] = x["operating_income"] - x["interest"] - x["taxes"]
    x["cfo"] = x["net_income"] + x["non_cash_items"]  # net income + D&A and other non-cash items
    x["total_liabilities"] = x["debt"] + x["other_liabilities"]
    x["total_assets"] = x["equity"] + x["total_liabilities"]
    return x


def apply_scenario(x: dict, lv: dict) -> dict:
    """Applies the levers (in %) and recomputes the derived features."""
    s = dict(x)
    g = lambda k: 1 + lv.get(k, 0) / 100  # noqa: E731
    s["revenue"] = x["revenue"] * g("revenue")
    s["cost_of_sales"] = x["cost_of_sales"] * g("revenue") * g("cost_of_sales")  # moves with revenue
    s["opex"] = x["opex"] * g("opex")
    s["rnd"] = x["rnd"] * g("opex")
    s["debt"] = x["debt"] * g("debt")
    s["cash"] = x["cash"] * g("cash")
    s["capex"] = x["capex"] * g("capex")
    s["shares_outstanding"] = x["shares_outstanding"] * g("shares")
    s = complete(s)
    # equity changes with net income and with cash not coming from debt
    s["equity"] = x["equity"] + (s["net_income"] - x["net_income"]) \
        + (s["cash"] - x["cash"]) - (s["debt"] - x["debt"])
    s["total_assets"] = s["equity"] + s["total_liabilities"]
    return s


def money(v: float) -> str:
    return f"${v / 1000:,.2f}B" if abs(v) >= 1000 else f"${v:,.0f}M"


# --------------------------------------------------------------------------
# 3. UI
# --------------------------------------------------------------------------
st.title("📈 Censere")
st.caption("Enter a few numbers from the latest annual report: the model estimates the company's valuation. "
           "Then play with the scenarios.")

col_in, col_out = st.columns([1, 2], gap="large")

with col_in:
    with st.form("inputs"):
        st.subheader("Your company")
        sector = st.selectbox("Industry", SECTORS, format_func=lambda k: INDUSTRIES[k]["label"])

        st.markdown("**Revenues** ($M)")
        a, b = st.columns(2)
        revenue = a.number_input("This year", min_value=1.0, value=820.0, step=10.0)
        revenue_prev = b.number_input("Last year", min_value=1.0, value=640.0, step=10.0)

        st.markdown("**Costs** ($M)")
        a, b = st.columns(2)
        cost_of_sales = a.number_input("Cost of sales", min_value=0.0, value=330.0, step=10.0)
        opex = b.number_input("Operating expenses", min_value=0.0, value=300.0, step=10.0)
        rnd = a.number_input("R&D", min_value=0.0, value=120.0, step=10.0)

        st.markdown("**Balance sheet** ($M)")
        a, b = st.columns(2)
        cash = a.number_input("Cash", min_value=0.0, value=210.0, step=10.0)
        debt = b.number_input("Debt", min_value=0.0, value=300.0, step=10.0)
        equity = a.number_input("Shareholders' equity", value=520.0, step=10.0)

        st.markdown("**Cash flow and shares**")
        a, b = st.columns(2)
        capex = a.number_input("Capex ($M)", min_value=0.0, value=40.0, step=5.0)
        shares = b.number_input("Shares outstanding (M)", min_value=0.1, value=150.0, step=1.0)

        advanced = {}
        with st.expander("Advanced data (optional)"):
            st.caption("Leave empty and the app uses typical values.")
            interest_rate = st.number_input("Interest rate on debt (%)", 0.0, 30.0, 5.0, 0.5) / 100
            non_cash = st.number_input("Depreciation and other non-cash items ($M)", value=40.0, step=5.0)
            other_liab = st.number_input("Other liabilities, excl. debt ($M)", min_value=0.0,
                                         value=250.0, step=10.0)
            for k, label in [("inventory", "Inventory"), ("ppe", "Plants and equipment"),
                             ("goodwill", "Goodwill"), ("leases", "Leases"),
                             ("retained_earnings", "Retained earnings"),
                             ("cfi", "Cash from investing"), ("cff", "Cash from financing"),
                             ("dividends", "Dividends"), ("buybacks", "Buybacks")]:
                advanced[k] = st.number_input(f"{label} ($M)", value=None, placeholder="auto", step=5.0)

        submitted = st.form_submit_button("Calculate valuation", type="primary", width="stretch")

if submitted:
    st.session_state["ran"] = True

with col_out:
    if not st.session_state.get("ran"):
        st.info("👈 Fill in the company's numbers and press **Calculate valuation**.")
        st.stop()

    model, is_fake = get_model(sector)
    if is_fake:
        st.warning("Demo mode: the real model isn't loaded yet, numbers are fake.", icon="🧪")
    else:
        err = next(m["typical_error_factor"] for m in model["metrics"] if m["model"] == model["model"])
        st.caption(f"Model: {model['model']}, trained on {model['rows']:,} public-company years. "
                   f"On companies it never saw, the estimate is typically within ×{err:.1f} of the real value.")
    base = complete({
        "revenue": revenue, "revenue_prev": revenue_prev, "cost_of_sales": cost_of_sales,
        "opex": opex, "rnd": rnd, "cash": cash, "debt": debt, "equity": equity,
        "capex": capex, "shares_outstanding": shares, "interest_rate": interest_rate,
        "non_cash_items": non_cash, "other_liabilities": other_liab, "industry": sector, **advanced,
    })
    v0 = predict(model, base)
    if not is_fake:
        not_asked = [f for f in model["features"] if f not in model_row(base)]
        if not_asked:
            st.caption("Not asked by the form, filled with the training median: " + ", ".join(not_asked))

    # ---- Result ----
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated valuation", money(v0))
    m2.metric("Value per share", f"${v0 / base['shares_outstanding']:,.2f}")
    m3.metric("Valuation / revenue", f"{v0 / base['revenue']:.1f}x")
    with st.expander("What the app computed from your numbers"):
        st.markdown(
            f"- Revenue growth: **{revenue / revenue_prev - 1:+.0%}**\n"
            f"- Operating income: **{money(base['operating_income'])}** "
            f"(margin {base['operating_income'] / revenue:.0%})\n"
            f"- Net income: **{money(base['net_income'])}**\n"
            f"- Cash from operations: **{money(base['cfo'])}**"
        )

    st.divider()
    st.subheader("🎛️ Scenarios")

    # levers in session_state, so the preset buttons can change them
    for k in LEVERS:
        st.session_state.setdefault(f"lv_{k}", 0)

    def set_preset(values: dict):
        for k in LEVERS:
            st.session_state[f"lv_{k}"] = values.get(k, 0)

    cols = st.columns(len(PRESETS) + 1)
    cols[0].button("↺ Reset", on_click=set_preset, args=({},), width="stretch")
    for c, (name, vals) in zip(cols[1:], PRESETS.items()):
        c.button(name, on_click=set_preset, args=(vals,), width="stretch")

    a, b = st.columns(2)
    for i, (k, (label, lo, hi)) in enumerate(LEVERS.items()):
        (a if i % 2 == 0 else b).slider(label, lo, hi, step=1, format="%+d%%", key=f"lv_{k}")
    levers = {k: st.session_state[f"lv_{k}"] for k in LEVERS}

    scen = apply_scenario(base, levers)
    v1 = predict(model, scen)

    m1, m2, m3 = st.columns(3)
    m1.metric("Today", money(v0))
    m2.metric("In this scenario", money(v1), delta=f"{(v1 / v0 - 1):+.0%}")
    m3.metric("Value per share in scenario", f"${v1 / scen['shares_outstanding']:,.2f}",
              delta=f"{(v1 / scen['shares_outstanding']) / (v0 / base['shares_outstanding']) - 1:+.0%}")

    tab_curve, tab_tornado, tab_compare = st.tabs(
        ["📈 Sensitivity", "🌪️ Which lever matters most", "📊 Compare scenarios"])

    # ---- Sensitivity ----
    with tab_curve:
        lever = st.selectbox("Move this lever (everything else stays as in the scenario)",
                             list(LEVERS), format_func=lambda k: LEVERS[k][0])
        _, lo, hi = LEVERS[lever]
        xs = np.linspace(lo, hi, 41)
        ys = [predict(model, apply_scenario(base, {**levers, lever: float(xv)})) for xv in xs]
        fig = go.Figure()
        fig.add_scatter(x=xs, y=np.array(ys) / 1000, mode="lines", line=dict(color="#378ADD", width=3),
                        name="Valuation")
        fig.add_scatter(x=[levers[lever]], y=[v1 / 1000], mode="markers",
                        marker=dict(size=13, color="#D85A30"), name="Your scenario")
        fig.add_hline(y=v0 / 1000, line_dash="dot", annotation_text="today")
        fig.update_layout(height=340, margin=dict(t=10, b=10), showlegend=False,
                          xaxis_title=f"{LEVERS[lever][0]} (% change)", yaxis_title="Valuation ($B)",
                          xaxis_ticksuffix="%")
        st.plotly_chart(fig, width="stretch")

    # ---- Tornado: each lever +/-20%, one at a time ----
    with tab_tornado:
        st.caption("Each lever moved by ±20% on its own, starting from today. Longest bars = most important levers.")
        rows = []
        for k, (label, lo, hi) in LEVERS.items():
            down, up = max(lo, -20), min(hi, 20)
            v_down = predict(model, apply_scenario(base, {k: down}))
            v_up = predict(model, apply_scenario(base, {k: up}))
            rows.append({"lever": label, "low": (v_down / v0 - 1) * 100, "high": (v_up / v0 - 1) * 100,
                         "lo_lbl": f"{down:+d}%", "hi_lbl": f"{up:+d}%"})
        tor = pd.DataFrame(rows)
        tor["span"] = (tor["high"] - tor["low"]).abs()
        tor = tor.sort_values("span")
        fig = go.Figure()
        fig.add_bar(y=tor["lever"], x=tor["low"], orientation="h", name="Lever down",
                    marker_color="#E24B4A", text=tor["lo_lbl"], textposition="auto")
        fig.add_bar(y=tor["lever"], x=tor["high"], orientation="h", name="Lever up",
                    marker_color="#1D9E75", text=tor["hi_lbl"], textposition="auto")
        fig.update_layout(barmode="overlay", height=360, margin=dict(t=10, b=10),
                          xaxis_title="Change in valuation (%)", xaxis_ticksuffix="%",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")

    # ---- Saved scenarios ----
    with tab_compare:
        st.session_state.setdefault("saved", [])
        a, b = st.columns([3, 1])
        name = a.text_input("Scenario name", value=f"Scenario {len(st.session_state['saved']) + 1}")
        if b.button("💾 Save current", width="stretch"):
            st.session_state["saved"].append({"Scenario": name, "valuation": v1,
                                              "per_share": v1 / scen["shares_outstanding"]})
        data = [{"Scenario": "Today", "valuation": v0, "per_share": v0 / base["shares_outstanding"]}] \
            + st.session_state["saved"]
        comp = pd.DataFrame(data)
        fig = px.bar(comp, x="Scenario", y=comp["valuation"] / 1000, text=comp["valuation"].map(money),
                     labels={"y": "Valuation ($B)"}, color_discrete_sequence=["#378ADD"])
        fig.update_layout(height=320, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        if st.session_state["saved"] and st.button("Clear saved scenarios"):
            st.session_state["saved"] = []
            st.rerun()
