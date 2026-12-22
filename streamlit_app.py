import pandas as pd
import plotly.express as px
import streamlit as st

from pipeline import generate_sample_feedback, run_echorank_pipeline


st.set_page_config(
    page_title="EchoRank — Feedback Intelligence",
    page_icon="📊",
    layout="wide",
)

SENTIMENT_COLORS = {
    "Positive": "#16a34a",
    "Neutral": "#64748b",
    "Negative": "#dc2626",
}

TIER_COLORS = {
    "P0 - Critical": "#dc2626",
    "P1 - High": "#ea580c",
    "P2 - Medium": "#ca8a04",
    "P3 - Low": "#2563eb",
}


@st.cache_data
def load_sample_data() -> pd.DataFrame:
    return generate_sample_feedback()


def detect_column(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


# Header
st.title("📊 EchoRank")
st.caption(
    "Multi-channel customer feedback analysis, root-cause extraction, "
    "and weighted issue prioritization."
)

# Sidebar controls
with st.sidebar:
    st.header("1. Feedback Source")
    source_mode = st.radio(
        "Choose dataset",
        ["Built-in sample dataset", "Upload your own CSV"],
    )

    sample_df = load_sample_data()
    st.download_button(
        label="Download sample CSV template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="echorank_sample_feedback.csv",
        mime="text/csv",
        width="stretch",
    )

    text_col = "text"
    channel_col: str | None = "channel"
    date_col: str | None = "date"
    tier_col: str | None = "customer_tier"

    if source_mode == "Built-in sample dataset":
        raw_df = sample_df.copy()
    else:
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded_file is None:
            st.info("Upload a CSV with at least one feedback text column, or switch to the sample dataset.")
            st.stop()

        raw_df = pd.read_csv(uploaded_file)
        cols = list(raw_df.columns)
        none_opt = "(None)"

        default_text = detect_column(cols, ["text", "feedback", "review", "comment", "message", "body"])
        text_col = st.selectbox(
            "Feedback text column",
            options=cols,
            index=cols.index(default_text) if default_text else 0,
        )

        default_chan = detect_column(cols, ["channel", "source", "platform"])
        chan_choice = st.selectbox(
            "Channel column (optional)",
            options=[none_opt] + cols,
            index=(cols.index(default_chan) + 1) if default_chan else 0,
        )
        channel_col = None if chan_choice == none_opt else chan_choice

        default_date = detect_column(cols, ["date", "timestamp", "created_at"])
        date_choice = st.selectbox(
            "Date column (optional)",
            options=[none_opt] + cols,
            index=(cols.index(default_date) + 1) if default_date else 0,
        )
        date_col = None if date_choice == none_opt else date_choice

        default_tier = detect_column(cols, ["customer_tier", "tier", "plan", "segment"])
        tier_choice = st.selectbox(
            "Customer tier column (optional)",
            options=[none_opt] + cols,
            index=(cols.index(default_tier) + 1) if default_tier else 0,
        )
        tier_col = None if tier_choice == none_opt else tier_choice

    # Channel filter
    if channel_col and channel_col in raw_df.columns:
        all_channels = sorted(raw_df[channel_col].fillna("Unknown").astype(str).unique().tolist())
        selected_channels = st.multiselect(
            "Filter channels",
            options=all_channels,
            default=all_channels,
        )
        if not selected_channels:
            st.warning("Select at least one channel to continue.")
            st.stop()
        filtered_raw = raw_df[
            raw_df[channel_col].fillna("Unknown").astype(str).isin(selected_channels)
        ].copy()
    else:
        filtered_raw = raw_df.copy()

    st.divider()
    st.header("2. NLP & Clustering")
    n_clusters = st.slider("Number of issue clusters (K)", min_value=3, max_value=8, value=6)
    include_neutral = st.checkbox("Include Neutral feedback in clustering", value=True)

    st.divider()
    st.header("3. Prioritization Weights")
    st.caption("Adjust weights live to re-rank issues.")
    w_freq = st.slider("Frequency weight", 0, 100, 25, step=5)
    w_severity = st.slider("Sentiment severity weight", 0, 100, 30, step=5)
    w_business = st.slider("Business impact weight", 0, 100, 45, step=5)


# Run NLP pipeline
analyzed_df, issue_summary = run_echorank_pipeline(
    df=filtered_raw,
    text_col=text_col,
    channel_col=channel_col,
    date_col=date_col,
    tier_col=tier_col,
    n_clusters=n_clusters,
    include_neutral=include_neutral,
    w_freq=float(w_freq),
    w_severity=float(w_severity),
    w_business=float(w_business),
)

if analyzed_df.empty:
    st.warning("No non-empty feedback rows remain after filtering.")
    st.stop()

# Top KPI Cards
total_rows = len(analyzed_df)
neg_count = int((analyzed_df["sentiment_label"] == "Negative").sum())
neg_pct = (neg_count / total_rows) * 100.0
avg_compound = float(analyzed_df["compound_score"].mean())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Feedback", f"{total_rows:,}", border=True)
k2.metric("Negative Share", f"{neg_pct:.1f}%", f"{neg_count} negative", delta_color="inverse", border=True)
k3.metric("Avg Sentiment", f"{avg_compound:+.2f}", "Range: -1 to +1", delta_color="off", border=True)
if not issue_summary.empty:
    top_issue = issue_summary.iloc[0]
    k4.metric(
        "Top Priority Issue",
        f"Score {top_issue['priority_score']:.1f}",
        f"{top_issue['priority_tier']}",
        delta_color="off",
        border=True,
    )
else:
    k4.metric("Top Priority Issue", "None", "All positive", delta_color="off", border=True)

st.write("")

# Main Tabs
tab_priority, tab_trends, tab_explorer = st.tabs(
    ["Ranked Priority Queue", "Sentiment Trends & Channels", "Feedback Explorer"]
)

# ---------------- TAB 1: PRIORITY QUEUE ----------------
with tab_priority:
    if issue_summary.empty:
        st.info("No negative or neutral issues found under the current filters.")
    else:
        c_left, c_right = st.columns(2)

        with c_left:
            st.subheader("EchoRank Priority Score by Issue")
            bar_fig = px.bar(
                issue_summary.sort_values("priority_score", ascending=True),
                x="priority_score",
                y="issue_label",
                color="priority_tier",
                orientation="h",
                color_discrete_map=TIER_COLORS,
                text="priority_score",
                labels={
                    "priority_score": "Priority Score (0–100)",
                    "issue_label": "",
                    "priority_tier": "Tier",
                },
            )
            bar_fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
            bar_fig.update_layout(
                height=380,
                margin=dict(l=10, r=40, t=20, b=20),
                xaxis=dict(range=[0, 112]),
                legend_title_text="",
            )
            st.plotly_chart(bar_fig, width="stretch")

        with c_right:
            st.subheader("Volume vs. Business Impact")
            quad_fig = px.scatter(
                issue_summary,
                x="mentions",
                y="business_impact",
                size="severity_score",
                color="priority_tier",
                color_discrete_map=TIER_COLORS,
                hover_name="issue_label",
                hover_data={
                    "priority_score": ":.1f",
                    "mentions": True,
                    "business_impact": ":.1f",
                    "severity_score": ":.1f",
                    "count_rank": True,
                    "priority_rank": True,
                },
                labels={
                    "mentions": "Mention Count (Raw Volume)",
                    "business_impact": "Business Impact Score (0–100)",
                    "priority_tier": "Tier",
                },
            )
            quad_fig.update_layout(
                height=380,
                margin=dict(l=10, r=20, t=20, b=20),
                yaxis=dict(range=[0, 105]),
                legend_title_text="",
            )
            st.plotly_chart(quad_fig, width="stretch")

        st.subheader("Ranked Action Table")
        st.caption(
            "Positive Rank Shift means EchoRank promoted a high-impact issue above "
            "higher-volume cosmetic complaints."
        )
        display_df = issue_summary[
            [
                "priority_rank", "count_rank", "rank_shift", "issue_label",
                "priority_tier", "priority_score", "mentions",
                "severity_score", "business_impact", "top_channel", "root_cause_signals",
            ]
        ].copy()
        display_df["rank_shift"] = display_df["rank_shift"].map(lambda x: f"{int(x):+d}")

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True,
            column_config={
                "priority_rank": st.column_config.NumberColumn("EchoRank #", format="%d"),
                "count_rank": st.column_config.NumberColumn("Count #", format="%d"),
                "rank_shift": st.column_config.TextColumn("Rank Shift"),
                "issue_label": st.column_config.TextColumn("Issue Cluster"),
                "priority_tier": st.column_config.TextColumn("Tier"),
                "priority_score": st.column_config.ProgressColumn(
                    "Priority Score",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                ),
                "mentions": st.column_config.NumberColumn("Mentions", format="%d"),
                "severity_score": st.column_config.NumberColumn("Severity", format="%.1f"),
                "business_impact": st.column_config.NumberColumn("Biz Impact", format="%.1f"),
                "top_channel": st.column_config.TextColumn("Top Channel"),
                "root_cause_signals": st.column_config.TextColumn("Root-Cause Signals"),
            },
        )

        st.subheader("Root-Cause Drilldown & Recommendations")
        for _, row in issue_summary.iterrows():
            title = (
                f"#{int(row['priority_rank'])} [{row['priority_tier']}] "
                f"{row['issue_label']} — Score {row['priority_score']:.1f} "
                f"({int(row['mentions'])} mentions)"
            )
            with st.expander(title, expanded=(int(row["priority_rank"]) == 1)):
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Frequency Score", f"{row['freq_score']:.1f}")
                m2.metric("Severity Score", f"{row['severity_score']:.1f}")
                m3.metric("Business Impact", f"{row['business_impact']:.1f}")
                m4.metric(
                    "vs. Naive Count Rank",
                    f"#{int(row['priority_rank'])}",
                    f"{int(row['rank_shift']):+d} spots (was #{int(row['count_rank'])})",
                    delta_color="off",
                )
                st.markdown(f"**Top Root-Cause Signals:** `{row['root_cause_signals']}`")
                st.markdown(f"**Primary Channel:** {row['top_channel']}")
                st.markdown(f"**Recommended Action:** {row['recommended_action']}")
                st.markdown("**Most Severe Representative Feedback:**")
                for quote in row["sample_quotes"]:
                    st.write(f"- *\"{quote}\"*")


# ---------------- TAB 2: SENTIMENT TRENDS & CHANNELS ----------------
with tab_trends:
    valid_dates = analyzed_df.dropna(subset=["date"]).copy()
    if valid_dates.empty:
        st.info("No valid date column detected — trend charts are skipped for this dataset.")
    else:
        daily_avg = (
            valid_dates.assign(day=valid_dates["date"].dt.floor("D"))
            .groupby("day", as_index=False)["compound_score"]
            .mean()
            .sort_values("day")
        )
        st.subheader("Average Sentiment Score Over Time")
        trend_fig = px.line(
            daily_avg,
            x="day",
            y="compound_score",
            markers=True,
            labels={"day": "Date", "compound_score": "Avg VADER Compound Score"},
        )
        trend_fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
        trend_fig.update_layout(height=340, margin=dict(l=10, r=20, t=20, b=20), yaxis=dict(range=[-1, 1]))
        st.plotly_chart(trend_fig, width="stretch")

        daily_counts = (
            valid_dates.assign(day=valid_dates["date"].dt.floor("D"))
            .groupby(["day", "sentiment_label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        st.subheader("Daily Feedback Volume by Sentiment")
        vol_fig = px.bar(
            daily_counts,
            x="day",
            y="count",
            color="sentiment_label",
            color_discrete_map=SENTIMENT_COLORS,
            labels={"day": "Date", "count": "Messages", "sentiment_label": "Sentiment"},
        )
        vol_fig.update_layout(height=320, margin=dict(l=10, r=20, t=20, b=20), barmode="stack")
        st.plotly_chart(vol_fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Sentiment Breakdown by Channel")
        chan_counts = (
            analyzed_df.groupby(["channel", "sentiment_label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        chan_fig = px.bar(
            chan_counts,
            x="channel",
            y="count",
            color="sentiment_label",
            color_discrete_map=SENTIMENT_COLORS,
            barmode="stack",
            labels={"channel": "Channel", "count": "Feedback Count", "sentiment_label": "Sentiment"},
        )
        chan_fig.update_layout(height=340, margin=dict(l=10, r=20, t=20, b=20))
        st.plotly_chart(chan_fig, width="stretch")

    with c2:
        st.subheader("Overall Sentiment Share")
        sent_counts = (
            analyzed_df["sentiment_label"]
            .value_counts()
            .reset_index()
        )
        sent_counts.columns = ["sentiment_label", "count"]
        pie_fig = px.pie(
            sent_counts,
            names="sentiment_label",
            values="count",
            hole=0.45,
            color="sentiment_label",
            color_discrete_map=SENTIMENT_COLORS,
        )
        pie_fig.update_layout(height=340, margin=dict(l=10, r=20, t=20, b=20))
        st.plotly_chart(pie_fig, width="stretch")


# ---------------- TAB 3: FEEDBACK EXPLORER ----------------
with tab_explorer:
    st.subheader("Search & Export Analyzed Feedback")
    f1, f2, f3 = st.columns([2, 1, 1])
    search_query = f1.text_input("Search feedback text", placeholder="e.g., checkout, crash, OTP...")
    sent_filter = f2.multiselect(
        "Sentiment",
        options=["Negative", "Neutral", "Positive"],
        default=["Negative", "Neutral", "Positive"],
    )
    all_issues = sorted(analyzed_df["issue_label"].unique().tolist())
    issue_filter = f3.multiselect(
        "Issue cluster",
        options=all_issues,
        default=all_issues,
    )

    view_df = analyzed_df[
        analyzed_df["sentiment_label"].isin(sent_filter)
        & analyzed_df["issue_label"].isin(issue_filter)
    ].copy()

    if search_query.strip():
        view_df = view_df[
            view_df["text"].str.contains(search_query.strip(), case=False, na=False)
        ]

    st.caption(f"Showing {len(view_df)} of {len(analyzed_df)} analyzed entries")
    st.dataframe(
        view_df[
            [
                "id", "date", "channel", "customer_tier",
                "sentiment_label", "compound_score", "business_risk",
                "issue_label", "text",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            "compound_score": st.column_config.NumberColumn("Sentiment Score", format="%+.3f"),
            "business_risk": st.column_config.NumberColumn("Biz Risk", format="%.1f"),
            "issue_label": st.column_config.TextColumn("Assigned Issue"),
            "sentiment_label": st.column_config.TextColumn("Sentiment"),
        },
    )

    export_cols = [
        "id", "date", "channel", "customer_tier", "text",
        "sentiment_label", "compound_score", "business_risk", "issue_label",
    ]
    st.download_button(
        label="Export analyzed feedback (CSV)",
        data=view_df[export_cols].to_csv(index=False).encode("utf-8"),
        file_name="echorank_analyzed_feedback.csv",
        mime="text/csv",
    ) 