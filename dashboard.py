"""Analytics dashboard — charts on top of screenings.db"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DB_PATH = Path("screenings.db")


def _load() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    con = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT ts, candidate, role, match_pct, skill_pct, semantic_pct, "
        "years, education FROM screenings", con)
    con.close()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = df["ts"].dt.date
    df["bucket"] = pd.cut(
        df["match_pct"],
        bins=[0, 45, 65, 80, 100],
        labels=["Weak", "Partial", "Good", "Strong"],
    )
    return df


def render():
    st.subheader("📊 Screening Analytics")
    df = _load()
    if df.empty:
        st.info("No screenings yet. Run a few candidates first.")
        return

    # ---------- KPI row ----------
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total screenings", len(df))
    k2.metric("Avg match %", f"{df['match_pct'].mean():.1f}%")
    k3.metric("Strong fits", int((df["match_pct"] >= 80).sum()))
    k4.metric("Roles screened", df["role"].nunique())

    st.divider()

    # ---------- Time series ----------
    c1, c2 = st.columns(2)
    with c1:
        daily = df.groupby("date").size().reset_index(name="count")
        fig = px.bar(daily, x="date", y="count",
                     title="Screenings per day",
                     template="plotly_dark")
        fig.update_traces(marker_color="#0ea5e9")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        counts = df["bucket"].value_counts().reindex(
            ["Strong", "Good", "Partial", "Weak"]).reset_index()
        counts.columns = ["Bucket", "Count"]
        fig = px.pie(counts, names="Bucket", values="Count",
                     title="Fit distribution",
                     color="Bucket",
                     color_discrete_map={
                         "Strong": "#34d399", "Good": "#60a5fa",
                         "Partial": "#fbbf24", "Weak": "#f87171",
                     },
                     template="plotly_dark", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    # ---------- Roles + Education ----------
    c3, c4 = st.columns(2)
    with c3:
        top_roles = (df.groupby("role")["match_pct"].agg(["mean", "count"])
                     .sort_values("count", ascending=False).head(10)
                     .reset_index())
        top_roles.columns = ["Role", "Avg Match", "Screened"]
        fig = px.bar(top_roles, x="Screened", y="Role",
                     orientation="h", color="Avg Match",
                     color_continuous_scale="Viridis",
                     title="Most-screened roles",
                     template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        edu = df["education"].value_counts().reset_index()
        edu.columns = ["Education", "Count"]
        fig = px.bar(edu, x="Education", y="Count",
                     title="Candidate education level",
                     template="plotly_dark")
        fig.update_traces(marker_color="#a78bfa")
        st.plotly_chart(fig, use_container_width=True)

    # ---------- Experience vs Match scatter ----------
    st.markdown("### Experience vs Match")
    fig = px.scatter(df, x="years", y="match_pct",
                     color="bucket", hover_data=["candidate", "role"],
                     color_discrete_map={
                         "Strong": "#34d399", "Good": "#60a5fa",
                         "Partial": "#fbbf24", "Weak": "#f87171",
                     },
                     labels={"years": "Years of experience",
                             "match_pct": "Match %"},
                     template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    # ---------- Raw data ----------
    with st.expander("Raw screening log"):
        st.dataframe(df.sort_values("ts", ascending=False),
                     use_container_width=True, hide_index=True)