import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# Extra domain filler words removed during clustering/root-cause extraction
EXTRA_STOP_WORDS = {
    "app", "apps", "really", "just", "still", "even", "much", "make",
    "getting", "using", "issue", "issues", "problem", "problems",
    "please", "fix", "need", "needs", "want", "good", "great", "bad",
    "like", "time", "times", "day", "days", "week", "today", "every",
    "ve", "don", "doesn", "didn", "can", "cant", "won", "wont", "im",
    "also", "very", "bit", "lot", "tried", "trying", "keeps", "keep",
}
CUSTOM_STOP_WORDS = sorted(ENGLISH_STOP_WORDS | EXTRA_STOP_WORDS)

# Tier weights used in Business Impact scoring
TIER_WEIGHTS = {
    "enterprise": 100.0,
    "pro": 70.0,
    "free": 35.0,
}

# Business criticality rules (checked high -> medium -> low)
HIGH_RISK_KEYWORDS = (
    "payment", "checkout", "charged", "charge", "billing", "refund",
    "upi", "card", "declined", "transaction", "crash", "crashes",
    "crashed", "crashing", "freeze", "freezes", "freezing",
    "force close", "login", "otp", "password", "reset link",
    "locked out", "sso", "logged out", "outage", "data loss", "security",
)
MEDIUM_RISK_KEYWORDS = (
    "slow", "lag", "lagging", "loading", "latency", "spinner",
    "timeout", "delay", "delayed", "notification", "notifications",
    "alert", "alerts", "push", "digest", "sync", "export", "search",
)
LOW_RISK_KEYWORDS = (
    "dark mode", "theme", "contrast", "font", "color", "button",
    "sidebar", "alignment", "layout", "spacing", "icon", "cosmetic",
)

# Engineering recommendation templates mapped to root-cause keywords
ACTION_PLAYBOOKS = [
    (
        ("payment", "checkout", "charged", "billing", "upi", "card", "refund", "transaction"),
        "Audit payment gateway timeouts, add idempotency keys to stop duplicate charges, and alert on failed checkout spikes.",
    ),
    (
        ("crash", "freeze", "force close", "startup", "unresponsive", "update"),
        "Inspect crash stack traces from the latest release, reproduce on affected OS versions, and prepare a hotfix rollback gate.",
    ),
    (
        ("login", "otp", "password", "reset", "sso", "logged out"),
        "Check auth token expiry rules, SMS/OTP provider delivery latency, and password-reset link TTL configuration.",
    ),
    (
        ("slow", "lag", "loading", "latency", "spinner", "search", "freeze"),
        "Profile slow API endpoints and database queries, add response caching, and check dashboard payload sizes.",
    ),
    (
        ("notification", "alert", "push", "digest"),
        "Verify notification deduplication logic, webhook/queue retry rules, and user delivery preferences.",
    ),
    (
        ("dark mode", "font", "contrast", "theme", "sidebar", "button", "alignment", "layout"),
        "Queue a UI polish pass in the next design sprint—verify contrast ratios, responsive spacing, and typography tokens.",
    ),
]


def clean_text(text: str) -> str:
    """Normalize text for TF-IDF vectorization (lowercasing, URL/noise removal)."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def classify_sentiment(compound_score: float) -> str:
    """Standard VADER polarity thresholds."""
    if compound_score <= -0.05:
        return "Negative"
    if compound_score >= 0.05:
        return "Positive"
    return "Neutral"


def estimate_criticality(text_lower: str) -> float:
    """Rule-based business criticality score (0-100) from operational risk keywords."""
    if any(kw in text_lower for kw in HIGH_RISK_KEYWORDS):
        return 90.0
    if any(kw in text_lower for kw in MEDIUM_RISK_KEYWORDS):
        return 60.0
    if any(kw in text_lower for kw in LOW_RISK_KEYWORDS):
        return 30.0
    return 50.0


def build_readable_label(terms: list[str], max_parts: int = 3) -> str:
    """Pick distinct, non-overlapping top terms to create a readable cluster label."""
    chosen: list[str] = []
    seen_words: set[str] = set()

    for term in terms:
        words = term.split()
        # Skip single words already included in a chosen bigram (and vice versa)
        if any(w in seen_words for w in words):
            continue
        chosen.append(term.title())
        seen_words.update(words)
        if len(chosen) >= max_parts:
            break

    if not chosen:
        return "General Feedback"
    return " / ".join(chosen)


def extract_root_cause_signals(texts: list[str], top_n: int = 4) -> list[str]:
    """Extract distinctive keyphrases inside a single issue cluster using TF-IDF."""
    if not texts:
        return []
    try:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words=CUSTOM_STOP_WORDS,
            max_features=40,
            min_df=1,
        )
        matrix = vec.fit_transform(texts)
        scores = np.asarray(matrix.sum(axis=0)).ravel()
        features = vec.get_feature_names_out()
        ranked_terms = [features[i] for i in scores.argsort()[::-1]]
    except ValueError:
        return []

    signals: list[str] = []
    seen_words: set[str] = set()
    for term in ranked_terms:
        words = set(term.split())
        if words.issubset(seen_words):
            continue
        signals.append(term)
        seen_words.update(words)
        if len(signals) >= top_n:
            break
    return signals


def suggest_action(cluster_text_blob: str, signals: list[str], top_channel: str) -> str:
    """Map root-cause signals to an actionable engineering/product recommendation."""
    for keywords, recommendation in ACTION_PLAYBOOKS:
        if any(kw in cluster_text_blob for kw in keywords):
            return recommendation

    signal_preview = ", ".join(signals[:3]) if signals else "reported complaints"
    return (
        f"Review recurring reports mentioning {signal_preview}—start with "
        f"{top_channel} where volume is highest—and assign an owner to triage root causes."
    )


def assign_priority_tier(score: float) -> str:
    if score >= 75.0:
        return "P0 - Critical"
    if score >= 55.0:
        return "P1 - High"
    if score >= 38.0:
        return "P2 - Medium"
    return "P3 - Low"


def run_echorank_pipeline(
    df: pd.DataFrame,
    text_col: str = "text",
    channel_col: str | None = "channel",
    date_col: str | None = "date",
    tier_col: str | None = "customer_tier",
    n_clusters: int = 6,
    include_neutral: bool = True,
    w_freq: float = 25.0,
    w_severity: float = 30.0,
    w_business: float = 45.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the full EchoRank NLP pipeline:
    1) Standardize columns & clean text
    2) VADER sentiment scoring on raw text
    3) TF-IDF + K-Means clustering on non-positive feedback
    4) Root-cause signal extraction
    5) Weighted customer/business impact prioritization
    """
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Build a clean copy with canonical column names (avoids pandas 3.x CoW warnings)
    out = pd.DataFrame(index=df.index)
    out["id"] = df["id"].values if "id" in df.columns else np.arange(1, len(df) + 1)
    out["text"] = df[text_col].fillna("").astype(str).str.strip()

    if channel_col and channel_col in df.columns:
        out["channel"] = df[channel_col].fillna("Unknown").astype(str).str.strip()
    else:
        out["channel"] = "Unspecified"

    if date_col and date_col in df.columns:
        out["date"] = pd.to_datetime(df[date_col], errors="coerce")
    else:
        out["date"] = pd.NaT

    if tier_col and tier_col in df.columns:
        out["customer_tier"] = df[tier_col].fillna("Unknown").astype(str).str.strip()
    else:
        out["customer_tier"] = "Unknown"

    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    if out.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Step 1: Text preprocessing for clustering/keywords
    out["clean_text"] = out["text"].map(clean_text)

    # Step 2: Sentiment analysis on raw text (preserves caps, punctuation, negations)
    analyzer = SentimentIntensityAnalyzer()
    out["compound_score"] = out["text"].map(
        lambda s: round(float(analyzer.polarity_scores(s)["compound"]), 4)
    )
    out["sentiment_label"] = out["compound_score"].map(classify_sentiment)

    # Row-level business risk: 70% issue criticality + 30% customer tier weight
    criticality = out["clean_text"].map(estimate_criticality)
    tier_score = out["customer_tier"].str.lower().map(lambda t: TIER_WEIGHTS.get(t, 50.0))
    out["business_risk"] = np.round(0.70 * criticality + 0.30 * tier_score, 2)

    # Step 3: Select feedback to cluster into recurring issues
    target_labels = {"Negative", "Neutral"} if include_neutral else {"Negative"}
    issue_mask = out["sentiment_label"].isin(target_labels) & (out["clean_text"].str.len() > 0)

    out["cluster_id"] = -1
    out["issue_label"] = np.where(out["sentiment_label"] == "Positive", "Positive Feedback", "Unclustered")

    issue_df = out[issue_mask]
    if issue_df.empty:
        return out, pd.DataFrame()

    unique_clean = issue_df["clean_text"].nunique()
    k = min(int(n_clusters), max(1, unique_clean))

    cluster_labels_map: dict[int, str] = {}
    if k == 1:
        assigned_ids = np.zeros(len(issue_df), dtype=int)
        signals = extract_root_cause_signals(issue_df["clean_text"].tolist(), top_n=3)
        cluster_labels_map[0] = build_readable_label(signals)
    else:
        try:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words=CUSTOM_STOP_WORDS,
                max_features=600,
                min_df=1,
            )
            X = vectorizer.fit_transform(issue_df["clean_text"].tolist())
            feature_names = vectorizer.get_feature_names_out()

            model = KMeans(n_clusters=k, random_state=42, n_init=10)
            assigned_ids = model.fit_predict(X)

            for cid in range(k):
                top_idx = model.cluster_centers_[cid].argsort()[::-1][:10]
                top_terms = [feature_names[i] for i in top_idx]
                cluster_labels_map[cid] = build_readable_label(top_terms, max_parts=3)
        except ValueError:
            assigned_ids = np.zeros(len(issue_df), dtype=int)
            cluster_labels_map[0] = "General Feedback"

    out.loc[issue_mask, "cluster_id"] = assigned_ids
    out.loc[issue_mask, "issue_label"] = [cluster_labels_map[int(c)] for c in assigned_ids]

    # Step 4 & 5: Aggregate, extract root causes, and compute Priority Score
    total_issues = int(issue_mask.sum())
    clustered_df = out[issue_mask]
    max_cluster_count = int(clustered_df["cluster_id"].value_counts().max())

    weight_sum = w_freq + w_severity + w_business
    if weight_sum <= 0:
        wf, ws, wb = 1 / 3, 1 / 3, 1 / 3
    else:
        wf, ws, wb = w_freq / weight_sum, w_severity / weight_sum, w_business / weight_sum

    summary_rows = []
    for cid in sorted(clustered_df["cluster_id"].unique()):
        grp = clustered_df[clustered_df["cluster_id"] == cid]
        mentions = int(len(grp))
        avg_compound = float(grp["compound_score"].mean())

        # Normalized 0-100 sub-scores
        freq_score = (mentions / max_cluster_count) * 100.0
        severity_score = ((1.0 - avg_compound) / 2.0) * 100.0
        business_impact = float(grp["business_risk"].mean())

        priority_score = wf * freq_score + ws * severity_score + wb * business_impact

        top_channel = str(grp["channel"].value_counts().index[0])
        signals = extract_root_cause_signals(grp["clean_text"].tolist(), top_n=4)
        blob = " ".join(grp["clean_text"].tolist())
        action = suggest_action(blob, signals, top_channel)

        # Pick up to 3 most negative raw quotes for fast triage
        sample_quotes = (
            grp.sort_values("compound_score", ascending=True)["text"].head(3).tolist()
        )

        summary_rows.append(
            {
                "cluster_id": int(cid),
                "issue_label": cluster_labels_map[int(cid)],
                "mentions": mentions,
                "share_pct": round((mentions / total_issues) * 100.0, 1),
                "avg_compound": round(avg_compound, 3),
                "freq_score": round(freq_score, 1),
                "severity_score": round(severity_score, 1),
                "business_impact": round(business_impact, 1),
                "priority_score": round(priority_score, 1),
                "priority_tier": assign_priority_tier(priority_score),
                "top_channel": top_channel,
                "root_cause_signals": ", ".join(signals) if signals else "N/A",
                "recommended_action": action,
                "sample_quotes": sample_quotes,
            }
        )

    issue_summary = pd.DataFrame(summary_rows)
    issue_summary["count_rank"] = (
        issue_summary["mentions"].rank(method="min", ascending=False).astype(int)
    )
    issue_summary = issue_summary.sort_values(
        by=["priority_score", "mentions"], ascending=[False, False]
    ).reset_index(drop=True)
    issue_summary["priority_rank"] = np.arange(1, len(issue_summary) + 1)
    issue_summary["rank_shift"] = issue_summary["count_rank"] - issue_summary["priority_rank"]

    ordered_cols = [
        "priority_rank", "count_rank", "rank_shift", "cluster_id",
        "issue_label", "mentions", "share_pct", "avg_compound",
        "freq_score", "severity_score", "business_impact",
        "priority_score", "priority_tier", "top_channel",
        "root_cause_signals", "recommended_action", "sample_quotes",
    ]
    return out, issue_summary[ordered_cols]


def generate_sample_feedback() -> pd.DataFrame:
    """
    Generate 106 realistic multi-channel customer feedback entries spanning 30 days.
    Designed so high-frequency cosmetic issues rank below critical payment/crash bugs
    once weighted impact scoring is applied.
    """
    rng = np.random.default_rng(42)
    base_date = datetime(2026, 12, 22)

    groups = [
        # 18 mild UI/Dark Mode items (highest raw count, low business impact)
        (
            [
                "Dark mode sidebar font looks small and slightly dim to read.",
                "The dark mode theme contrast on secondary buttons feels flat.",
                "Sidebar icon alignment shifts slightly in dark mode view.",
                "Font size on the dark mode settings layout looks cramped.",
                "Dark mode color contrast makes table headers hard to spot.",
                "Button spacing on the profile layout needs minor visual alignment.",
                "Sidebar theme color in dark mode looks dull on laptop screens.",
                "Typography font weight in dark mode labels feels too thin.",
                "Cosmetic layout spacing between menu icons looks slightly uneven.",
                "Dark mode contrast on disabled buttons appears too faint.",
                "The sidebar navigation layout feels slightly cluttered on smaller monitors.",
                "Small font styling in footer notes is hard to scan in dark mode.",
                "Theme color toggle in dark mode does not adjust border contrast.",
                "Minor button alignment issue in the top toolbar layout.",
                "Dark mode background color feels harsh compared to soft charcoal themes.",
                "Icon spacing inside the collapsed sidebar looks slightly misaligned.",
                "Table row font padding in the compact layout looks tight.",
                "Dark mode tooltip contrast could be sharper for readability.",
            ],
            ["Survey", "Social Media", "App Store"],
            ["Free", "Free", "Pro"],
            (0, 29),
        ),
        # 16 slow loading & performance items
        (
            [
                "Dashboard loading takes over 10 seconds every morning.",
                "Search results lag badly when filtering large report lists.",
                "Infinite loading spinner shows up whenever I open analytics.",
                "Noticeable lag and high latency while switching workspace tabs.",
                "Exporting monthly CSV reports gets stuck on a slow loading screen.",
                "Home dashboard page feels sluggish and slow to render charts.",
                "High latency during peak hours makes search filters painfully slow.",
                "Analytics charts freeze for seconds with a loading spinner.",
                "Report generation lags badly compared to last month.",
                "Loading time on mobile search takes forever on normal Wi-Fi.",
                "Dashboard filter dropdown lags whenever date range exceeds two weeks.",
                "Slow backend response latency slows down our daily standup checks.",
                "Table scrolling shows heavy lag with more than 200 rows.",
                "Search suggestions delay several seconds before appearing.",
                "Initial page loading is painfully slow after signing in.",
                "Export preview spinner keeps running with high latency delays.",
            ],
            ["Support Ticket", "Survey", "Email", "App Store"],
            ["Pro", "Enterprise", "Free"],
            (0, 24),
        ),
        # 14 severe crash & freeze items (skewed recent to mimic a bad release)
        (
            [
                "App crashes immediately on startup after the latest v2.4 update!!",
                "Screen completely freezes and force closes during report save!",
                "Android app keeps crashing randomly right after updating to v2.4.",
                "Horrible v2.4 update — app force closes every single time I open settings.",
                "Constant crash on launch makes the app completely unusable today.",
                "Dashboard freezes and crashes whenever I upload a file!",
                "Terrible crash after update, lost unsaved edits twice already.",
                "App freezes completely on startup and forces me to kill the process.",
                "Force close crash happens nonstop on my phone since v2.4 rolled out.",
                "Software crashed three times in one hour during a client demo!",
                "Broken update! App freezes on the splash screen every morning.",
                "Unexpected crash whenever switching accounts on mobile!",
                "Serious crash bug after v2.4 update causes total screen freeze.",
                "App force closes mid-session with zero error message!",
            ],
            ["App Store", "Support Ticket", "Social Media"],
            ["Enterprise", "Pro", "Pro"],
            (0, 11),
        ),
        # 13 login / OTP / auth items
        (
            [
                "OTP verification code never arrived and login timed out again!",
                "Password reset link expired immediately before I could click it.",
                "Locked out of my account because OTP SMS keeps failing.",
                "SSO login loop sends me back to the sign-in screen nonstop.",
                "Session randomly logged out while I was editing a project!",
                "Login OTP arrives ten minutes late after the code expires.",
                "Broken password reset email link fails every time I retry.",
                "Unable to login today due to repeated SSO authentication errors.",
                "Getting logged out unexpectedly every 15 minutes during work.",
                "OTP login timeout blocked our entire team from signing in!",
                "Password reset link redirects to an error page — locked out.",
                "SSO login fails with invalid token message on Safari.",
                "Verification OTP delayed badly during morning login rush.",
            ],
            ["Support Ticket", "Email", "App Store"],
            ["Enterprise", "Pro", "Free"],
            (0, 19),
        ),
        # 12 notification & alert bugs
        (
            [
                "Receiving duplicate push notifications for the same comment three times.",
                "Missing order update alerts even though notifications are turned on.",
                "Daily email digest stopped arriving since last Tuesday.",
                "Duplicate alert badges keep reappearing after I clear notifications.",
                "Push notifications fire hours late after the task already closed.",
                "Weekly email digest sends empty alert summaries with zero details.",
                "Missing critical push alerts on mobile during daytime shifts.",
                "Duplicate notification emails spam my inbox every morning.",
                "Order status alert toggles reset themselves and stop push messages.",
                "Email digest notification link opens an outdated summary.",
                "Push notifications stay muted despite enabling all alert channels.",
                "Getting duplicate sound alerts for every single status update.",
            ],
            ["Email", "Survey", "App Store"],
            ["Free", "Pro", "Free"],
            (2, 28),
        ),
        # 11 critical payment & checkout failures (lowest count, highest business impact!)
        (
            [
                "Payment failed at checkout and my card was DOUBLE CHARGED!! Urgent refund needed!",
                "UPI payment failed twice on checkout while money got deducted from bank!",
                "Checkout payment gateway timeout caused a duplicate billing charge!",
                "Terrible! Card payment declined wrongly and invoice billing is broken!",
                "Double charged on annual Enterprise renewal — checkout error and zero refund yet!",
                "Payment gateway crashes at checkout step, blocking subscription upgrade!",
                "UPI checkout transaction failed after debiting Rs 4999! Worst billing bug!",
                "Card charged twice during checkout timeout and support gave no refund ETA!",
                "Critical checkout failure prevents customers from completing monthly payment!",
                "Billing error double charged our corporate card after payment timeout!",
                "Subscription payment failed repeatedly at checkout with gateway error 502!",
            ],
            ["Support Ticket", "Email", "App Store"],
            ["Enterprise", "Enterprise", "Pro"],
            (0, 10),
        ),
        # 22 positive feedback items (tests sentiment separation & dashboard trends)
        (
            [
                "Love the smooth onboarding checklist — our whole team got started in minutes!",
                "Customer support resolved our setup question quickly and clearly. Awesome service!",
                "Clean, intuitive interface and fast report exports saved me hours this week.",
                "Fantastic analytics overview — easy to share progress with leadership.",
                "Super reliable workflow automation, genuinely worth the Pro plan!",
                "Onboarding tutorial was crystal clear and super helpful for new interns.",
                "Exporting clean summary reports works brilliantly every single time.",
                "Really happy with how responsive the support engineer was on chat!",
                "Simple and thoughtful workflow makes daily standup reviews effortless.",
                "Best dashboard tool we have used for tracking weekly metrics.",
                "Smooth mobile experience for quick approvals while traveling.",
                "Setup took less than ten minutes and everything synced beautifully!",
                "Great value for small teams — clean charts and zero confusion.",
                "Appreciate the helpful documentation and fast answers from support.",
                "Impressive export formatting that drops cleanly into client decks.",
                "Love how straightforward the workspace permissions are to manage.",
                "Very pleasant experience overall, reliable and easy to recommend.",
                "Kudos to the team for the fast CSV import wizard!",
                "Reports look polished and professional right out of the box.",
                "Our team genuinely enjoys using this workspace every morning.",
                "Support agent went above and beyond to walk us through setup.",
                "Clean design and dependable core tracking features — five stars!",
            ],
            ["App Store", "Survey", "Social Media", "Email"],
            ["Free", "Pro", "Enterprise"],
            (0, 29),
        ),
    ]

    rows = []
    idx = 1
    for texts, channels, tiers, (min_d, max_d) in groups:
        for text in texts:
            day_offset = int(rng.integers(min_d, max_d + 1))
            dt = (base_date - timedelta(days=day_offset)).strftime("%Y-%m-%d")
            rows.append(
                {
                    "id": f"FB-{idx:03d}",
                    "date": dt,
                    "channel": str(rng.choice(channels)),
                    "customer_tier": str(rng.choice(tiers)),
                    "text": text,
                }
            )
            idx += 1

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df