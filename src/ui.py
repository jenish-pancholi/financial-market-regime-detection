"""Shared Streamlit sidebar and page views."""
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.prediction import infer
from src.preprocessing import add_features, download, load_config, slug
from src.training import NAMES

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#2dd4bf", "#38bdf8", "#f6b73c", "#f87171", "#a78bfa", "#94a3b8"]


@st.cache_data(ttl=3600, show_spinner="Loading history")
def history(ticker, start):
    return add_features(download(ticker, start))


def plot(figure):
    figure.update_layout(template="plotly_dark", paper_bgcolor="#0f1f3a",
                         plot_bgcolor="#0f1f3a", colorway=COLORS,
                         margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(figure, width="stretch", theme=None)


def show(page):
    st.set_page_config(page_title=page, layout="wide")
    st.title(page)
    config = load_config(ROOT / "config/config.yaml")
    saved = {joblib.load(p)["ticker"]: p for p in (ROOT / "models").glob("*.joblib")}
    if not saved:
        st.info("No trained model yet. Run `python main.py`, then reload.")
        st.stop()
    ticker = st.sidebar.selectbox("Instrument", sorted(saved))
    name = st.sidebar.selectbox("Model", NAMES)
    if st.sidebar.button("Refresh historical data"):
        history.clear()
    bundle = joblib.load(saved[ticker])
    try:
        data = history(ticker, config["start"])
    except Exception as error:
        st.error(f"Data source failed: {error}. Try refreshing later.")
        st.stop()
    # infer on the full history first so filtering does not reset the HMM
    states, regime, proba = infer(bundle, name, data)
    data = data.assign(state=states, regime=regime)
    first, last = data.index[0].date(), data.index[-1].date()
    dates = st.sidebar.date_input("Date range", (first, last), first, last)
    if len(dates) != 2:
        st.stop()
    chosen = st.sidebar.multiselect("Regimes", sorted(regime.unique()), sorted(regime.unique()))
    window = data.loc[str(dates[0]):str(dates[1])]
    view = window[window["regime"].isin(chosen)]
    if view.empty:
        st.warning("No observations match. Widen the dates or add a regime.")
        st.stop()
    st.caption(f"Historical daily data, latest observation {last}. Not real-time. "
               f"Model fitted through {bundle['train_end'].date()}; earlier dates are in-sample. "
               "Research and education only, not investment advice.")

    def line(column, title):
        plot(px.line(window, y=column, title=title))

    def timeline():
        plot(px.scatter(view, y="Close", color="regime", title="Price by regime",
                        color_discrete_sequence=COLORS))

    if page == "Home":
        row = data.iloc[-1]
        for column, (label, value) in zip(st.columns(5), [
                ("Close", f"{row['Close']:,.2f}"), ("Regime", row["regime"]),
                ("Volatility, 21d", f"{row['vol_21']:.1%}"),
                ("Momentum, 63d", f"{row['momentum_63']:.1%}"),
                ("Drawdown", f"{row['drawdown']:.1%}")]):
            column.metric(label, value)
        plot(px.bar(proba.iloc[-1], orientation="h", title="Latest state probabilities"))
        timeline()
    elif page == "Market Overview":
        growth = window["Close"].iloc[-1] / window["Close"].iloc[0] - 1
        st.metric("Price change over selected dates", f"{growth:.1%}")
        for column, title in [("Close", "Price"), ("return", "Daily return"),
                              ("vol_21", "Volatility"), ("momentum_63", "Momentum"),
                              ("drawdown", "Drawdown")]:
            line(column, title)
    elif page == "Regime Detection":
        timeline()
        plot(px.area(proba.loc[window.index], title=f"{name} state probabilities"))
        st.subheader("State characteristics, selected dates")
        runs = (window["state"] != window["state"].shift()).cumsum()
        table = window.groupby(["state", "regime"]).agg(
            days=("Close", "size"), daily_return=("log_return", "mean"),
            volatility=("vol_21", "mean"), momentum=("momentum_63", "mean"),
            drawdown=("drawdown", "mean"))
        table["average_run_days"] = window.groupby(["state", runs]).size().groupby("state").mean(
            ).reindex(table.index.get_level_values("state")).values
        st.dataframe(table)
    elif page == "Volatility Analysis":
        line("vol_21", "Rolling 21-day volatility")
        plot(px.histogram(view, x="vol_21", color="regime", title="Volatility distribution"))
        plot(px.scatter(view, x="vol_21", y="return", color="regime", title="Return vs volatility"))
    elif page == "Regime Transitions":
        following = window["state"].shift(-1)
        counts = pd.crosstab(window["state"][:-1], following[:-1].astype(int))
        st.caption("Observed day-to-day transitions. Rows: from. Columns: to.")
        plot(px.imshow(counts.div(counts.sum(axis=1), axis=0), text_auto=".2f",
                       title="Transition probability"))
        st.dataframe(counts)
        plot(px.imshow(bundle["HMM"].transmat_, text_auto=".2f",
                       title="Fitted HMM transition matrix (state numbers)"))
        plot(px.line(proba.loc[window.index].diff(), title="Daily change in state probability"))
    elif page == "Model Comparison":
        rows = []
        for model in NAMES:
            s = pd.Series(infer(bundle, model, data)[0], index=data.index).loc[window.index]
            rows.append({"model": model, "states": len(bundle["labels"][model]),
                         "switch_rate": (s.diff().dropna() != 0).mean()})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown("HMM: Gaussian states with diagonal covariance and Markov persistence.\n\n"
                    "GMM: Gaussian components, no time dependence.\n\n"
                    "K-Means: distance-based hard clusters, same state count as the HMM.")
    else:
        stem = ROOT / "outputs/reports" / slug(ticker)
        folds = pd.read_csv(f"{stem}_folds.csv")
        oos = pd.read_csv(f"{stem}_oos.csv", index_col=0, parse_dates=True)
        st.caption("Out-of-sample: every block was scored by models fitted only on earlier data. "
                   "This page covers all folds, whatever the date filter.")
        plot(px.line(folds, x="test_end", y="switch_rate", color="model", title="Switch rate"))
        plot(px.scatter(oos, y=oos["log_return"].cumsum(), color=name,
                        title="Cumulative log return by out-of-sample regime"))
        st.dataframe(folds, hide_index=True)
