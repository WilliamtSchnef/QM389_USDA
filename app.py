"""
USDA.gov Web Engagement Explorer - QM 389 final project app.

Views
  1. System overview     - traffic trends and visitor characteristics, all USDA pages in the export
  2. Bot filtering       - how much traffic is automated and which rules caught it
  3. Engagement drivers  - predictive model, ranked drivers, validation, what-if tool
  4. User profiles       - profiles built from the drivers, self-service likelihood, recommendations
  5. Friction map        - where underserved profiles struggle across the six named pages
  6. AI strategy assistant - Claude-powered chatbot grounded in the results above

Data files (./data) are produced by clean_usda.py (cleaning + bot rules) and build_model.py (model).
Run locally:  streamlit run app.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))   # make build_model importable on any host
from build_model import SIX, prepare  # noqa: E402

DATA = Path(__file__).parent / "data"

# ------------------------------------------------------------------ look & feel
# Categorical slots in fixed order (validated palette); colour follows the entity, never its rank.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PAGE_ORDER = ["Homepage", "Press Releases", "Radio", "Product of USA", "Loans & Grants", "Veterans", "Disaster Resources"]
PAGE_COLOR = dict(zip(PAGE_ORDER, SERIES))
DEVICE_COLOR = {"desktop": SERIES[0], "mobile": SERIES[1], "tablet": SERIES[2], "smart tv": SERIES[3]}
FLAG_COLOR = {"human": SERIES[0], "suspect": "#9c9c9c", "likely_bot": SERIES[1]}
STATUS = {"Underserved": ("#dc3c3d", "▼"), "At risk": ("#f18a59", "●"), "Well served": ("#0aac23", "▲")}
STATUS_SYMBOL = {"Underserved": "triangle-down", "At risk": "circle", "Well served": "triangle-up"}
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

st.set_page_config(page_title="USDA.gov Engagement Explorer", page_icon="🌾", layout="wide")


def style(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=80, b=10), plot_bgcolor="white",
                      title=dict(y=0.98, yanchor="top", x=0, xanchor="left"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None),
                      font=dict(color="#191919"), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=False, linecolor="#d0d0d0")
    fig.update_yaxes(gridcolor="#ececec", zeroline=False)
    for ax in ("page", "label", "country", "rule", "profile", "geo_group", "device"):
        fig.for_each_yaxis(lambda a: a.update(title=None) if a.title.text == ax else None)
    return fig


def secret(name, default=None):
    """Read a Streamlit secret or environment variable; works with no secrets file."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name, default)


def pct(x):
    return f"{x:.0%}"


# ------------------------------------------------------------------ data
@st.cache_data
def load_rows():
    return prepare(pd.read_csv(DATA / "usda_traffic_clean.csv", low_memory=False))


@st.cache_data
def load_scored():
    return pd.read_csv(DATA / "scored_rows.csv", parse_dates=["date"])


@st.cache_data
def load_json(name):
    return json.loads((DATA / name).read_text())


@st.cache_resource(show_spinner="Training the engagement model (first load only)...")
def load_model():
    """Train the model at startup from the scored rows (a few seconds, cached).
    Avoids loading a pickled model, which breaks when the server's scikit-learn version differs."""
    from build_model import CAT, NUM, gbm
    d = load_scored()
    y = (d["engagement_rate"] >= 0.5).astype(int)
    return gbm().fit(d[CAT + NUM], y, clf__sample_weight=np.sqrt(d["sessions"]))


rows = load_rows()
scored = load_scored()
results = load_json("model_results.json")
profiles = load_json("profiles.json")

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🌾 USDA.gov Engagement Explorer")
view = st.sidebar.radio("View", ["System overview", "Bot filtering", "Engagement drivers",
                                 "User profiles", "Friction map", "AI strategy assistant"])
st.sidebar.divider()
st.sidebar.caption("Filters (overview and bot views)")
f_pages = st.sidebar.multiselect("Pages", PAGE_ORDER, default=PAGE_ORDER)
f_devices = st.sidebar.multiselect("Devices", list(DEVICE_COLOR), default=list(DEVICE_COLOR))
dmin, dmax = rows["date"].min().date(), rows["date"].max().date()
f_dates = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
f_traffic = st.sidebar.radio("Traffic shown", ["Human only", "Human + suspect", "All traffic"], index=0)
st.sidebar.divider()
st.sidebar.caption("Data: GA4 export, USDA.gov, 8 Sep 2025 - 8 Sep 2026. QM 389 final project.")

start, end = (f_dates if isinstance(f_dates, tuple) and len(f_dates) == 2 else (dmin, dmax))
base = rows[rows.page.isin(f_pages) & rows.device.isin(f_devices) &
            rows.date.between(pd.Timestamp(start), pd.Timestamp(end))]
keep_flags = {"Human only": ["human"], "Human + suspect": ["human", "suspect"],
              "All traffic": ["human", "suspect", "likely_bot"]}[f_traffic]
filt = base[base.bot_flag.isin(keep_flags)]


def rate(df, num="engaged_sessions", den="sessions"):
    return df[num].sum() / df[den].sum() if df[den].sum() else np.nan


# ================================================================== 1. OVERVIEW
if view == "System overview":
    st.title("System-wide overview")
    st.caption(f"{f_traffic.lower()} · {len(f_pages)} pages · {start} to {end}")
    if filt.empty:
        st.warning("No traffic matches these filters.")
        st.stop()
    c = st.columns(5)
    c[0].metric("Sessions", f"{filt.sessions.sum():,.0f}")
    c[1].metric("Active users (sum of daily)", f"{filt.active_users.sum():,.0f}")
    c[2].metric("Engagement rate", pct(rate(filt)))
    c[3].metric("Returning-user share", pct(filt.returning_users.sum() / filt.active_users.sum()))
    c[4].metric("Bot share of all sessions", pct(base[base.bot_flag == "likely_bot"].sessions.sum() / base.sessions.sum()))

    weekly = (filt.set_index("date").groupby("page").resample("W")["sessions"].sum().reset_index())
    fig = px.line(weekly, x="date", y="sessions", color="page", color_discrete_map=PAGE_COLOR,
                  category_orders={"page": PAGE_ORDER}, title="Weekly sessions by page")
    fig.update_traces(line_width=2, hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f} sessions")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style(fig), width="stretch")

    l, r = st.columns(2)
    bypage = filt.groupby("page").apply(lambda d: pd.Series({"sessions": d.sessions.sum(), "engagement": rate(d)}),
                                        include_groups=False).reset_index().sort_values("sessions")
    fig = px.bar(bypage, x="sessions", y="page", orientation="h", color="page", color_discrete_map=PAGE_COLOR,
                 title="Sessions by page", text=bypage.sessions.map(lambda v: f"{v:,.0f}"))
    fig.update_traces(textposition="outside", marker_line_width=0, hovertemplate="%{y}: %{x:,.0f}")
    l.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")

    fig = px.bar(bypage.sort_values("engagement"), x="engagement", y="page", orientation="h", color="page",
                 color_discrete_map=PAGE_COLOR, title="Engagement rate by page",
                 text=bypage.sort_values("engagement").engagement.map(pct))
    fig.update_traces(textposition="outside", hovertemplate="%{y}: %{x:.1%}")
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    r.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")

    l, m, r = st.columns(3)
    dev = filt.groupby("device").apply(lambda d: pd.Series({"sessions": d.sessions.sum(), "engagement": rate(d)}),
                                       include_groups=False).reset_index()
    fig = px.bar(dev, x="device", y="sessions", color="device", color_discrete_map=DEVICE_COLOR,
                 title="Sessions by device", hover_data={"engagement": ":.1%"})
    l.plotly_chart(style(fig, 320).update_layout(showlegend=False), width="stretch")

    top = filt.groupby("country").sessions.sum().nlargest(10).sort_values().reset_index()
    fig = px.bar(top, x="sessions", y="country", orientation="h", title="Top 10 countries")
    fig.update_traces(marker_color=SERIES[0])
    m.plotly_chart(style(fig, 320), width="stretch")

    wd = filt.assign(wd=filt.date.dt.day_of_week).groupby(["wd", "weekday"]).apply(
        lambda d: pd.Series({"sessions": d.sessions.sum() / d.date.nunique(), "engagement": rate(d)}),
        include_groups=False).reset_index()
    fig = px.bar(wd, x="weekday", y="sessions", title="Average daily sessions by weekday",
                 hover_data={"engagement": ":.1%"})
    fig.update_traces(marker_color=SERIES[0])
    r.plotly_chart(style(fig, 320), width="stretch")

    with st.expander("Data table (page x device)"):
        t = filt.groupby(["page", "device"]).agg(sessions=("sessions", "sum"), engaged=("engaged_sessions", "sum"),
                                                 users=("active_users", "sum")).reset_index()
        t["engagement_rate"] = (t.engaged / t.sessions).round(3)
        st.dataframe(t, width="stretch", hide_index=True)

# ================================================================== 2. BOTS
elif view == "Bot filtering":
    st.title("Separating people from bots")
    st.markdown(
        "Each page x country x device segment (over the year) and each daily row is scored on behavioural rules: "
        "**traffic spikes**, **sessions under 10 seconds**, **engagement under 15%**, **almost no returning users**, "
        "**too few GA4 events per session**, and **'Access denied' pages**. Rows breaking 2+ rules, or belonging to a bot "
        "segment, are labelled *likely bot*; borderline rows are *suspect*. Only *human* rows feed the model.")
    split = base.groupby(["page", "bot_flag"]).sessions.sum().reset_index()
    split["share"] = split.sessions / split.groupby("page").sessions.transform("sum")
    fig = px.bar(split, x="share", y="page", color="bot_flag", orientation="h", color_discrete_map=FLAG_COLOR,
                 category_orders={"bot_flag": ["human", "suspect", "likely_bot"], "page": PAGE_ORDER},
                 title="Share of sessions by traffic type", hover_data={"sessions": ":,.0f", "share": ":.1%"})
    fig.update_xaxes(tickformat=".0%")
    fig.update_traces(marker_line_color="white", marker_line_width=2)
    st.plotly_chart(style(fig), width="stretch")

    daily = base.groupby(["date", "bot_flag"]).sessions.sum().reset_index()
    fig = px.area(daily, x="date", y="sessions", color="bot_flag", color_discrete_map=FLAG_COLOR,
                  category_orders={"bot_flag": ["human", "suspect", "likely_bot"]}, title="Daily sessions by traffic type")
    fig.update_traces(line_width=1)
    st.plotly_chart(style(fig), width="stretch")

    rule_cols = [c for c in base.columns if c[:2] in ("R1", "R2", "R3", "R4", "R5", "R6", "S1", "S2", "S3", "S4", "S5")
                 and c[2] == "_"]
    if rule_cols:
        rc = pd.DataFrame({"rule": rule_cols,
                           "sessions caught": [base.loc[base[c].astype(bool), "sessions"].sum() for c in rule_cols]})
        fig = px.bar(rc.sort_values("sessions caught"), x="sessions caught", y="rule", orientation="h",
                     title="Sessions caught by each rule (rules overlap)")
        fig.update_traces(marker_color=SERIES[1])
        st.plotly_chart(style(fig, 420), width="stretch")

    top_bots = (base[base.bot_flag == "likely_bot"].groupby(["page", "country", "device"]).sessions.sum()
                .nlargest(10).reset_index())
    st.subheader("Largest bot segments")
    st.dataframe(top_bots, width="stretch", hide_index=True)

# ================================================================== 3. DRIVERS
elif view == "Engagement drivers":
    st.title("What drives engagement and self-service?")
    v = results["validation"]
    st.markdown(
        f"**Target:** a page x day x country x device segment is *well served* when its engagement rate is ≥ 50% "
        f"(GA4: 10s+, 2+ views, or a key event). **Model:** gradient-boosted trees on human traffic for the six named "
        f"pages, weighted by sessions. Bounce, duration, views and events are excluded because they define engagement.")
    c = st.columns(4)
    c[0].metric("Hold-out AUC", f"{v['gradient_boosting']['auc']:.2f}", help=v["split"])
    c[1].metric("Hold-out accuracy", pct(v["gradient_boosting"]["accuracy"]),
                delta=f"{v['gradient_boosting']['accuracy'] - v['majority_class_accuracy']:+.0%} vs. always-yes baseline")
    c[2].metric("5-fold CV AUC", f"{v['cv5_auc_mean']:.2f} ± {v['cv5_auc_sd']:.2f}")
    c[3].metric("Logistic baseline AUC", f"{v['logistic_regression']['auc']:.2f}")

    drv = pd.DataFrame(results["drivers"])
    drv = drv[drv.importance > 0.001].sort_values("importance")
    fig = px.bar(drv, x="importance", y="label", orientation="h", error_x="sd",
                 title="Ranked drivers (drop in hold-out AUC when the factor is shuffled)")
    fig.update_traces(marker_color=SERIES[0])
    st.plotly_chart(style(fig, 360), width="stretch")

    st.subheader("How each driver plays out")
    tabs = st.tabs(["Page", "Geography", "Device", "Returning visitors", "Odds ratios"])
    for tab, key in zip(tabs[:3], ["page", "geo_group", "device"]):
        e = pd.DataFrame(results["effects"][key]).sort_values("engagement_rate")
        fig = px.bar(e, x="engagement_rate", y=key, orientation="h", text=e.engagement_rate.map(pct),
                     hover_data={"sessions": ":,.0f", "p_well_served": ":.0%"})
        fig.update_traces(marker_color=SERIES[0], textposition="outside")
        fig.update_xaxes(tickformat=".0%", range=[0, 1], title="engagement rate (human sessions)")
        tab.plotly_chart(style(fig, 320), width="stretch")
    s = scored.copy()
    s["returning band"] = pd.cut(s.returning_share, [-0.01, 0.1, 0.2, 0.3, 0.5, 1.0],
                                 labels=["0-10%", "10-20%", "20-30%", "30-50%", "50%+"])
    rb = s.groupby("returning band", observed=True).apply(
        lambda d: pd.Series({"engagement_rate": rate(d), "sessions": d.sessions.sum()}), include_groups=False).reset_index()
    fig = px.bar(rb, x="returning band", y="engagement_rate", text=rb.engagement_rate.map(pct),
                 hover_data={"sessions": ":,.0f"})
    fig.update_traces(marker_color=SERIES[0], textposition="outside")
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    tabs[3].plotly_chart(style(fig, 320), width="stretch")
    tabs[4].dataframe(pd.DataFrame(results["logit_odds_ratios"]), width="stretch", hide_index=True)
    tabs[4].caption("Logistic regression on standardised inputs; >1 raises the odds of a well-served segment.")

    st.subheader("What-if: predict self-service likelihood for a visitor segment")
    model = load_model()
    a, b, c3 = st.columns(3)
    w_page = a.selectbox("Page", SIX)
    w_dev = a.selectbox("Device", ["desktop", "mobile", "tablet"])
    w_geo = b.selectbox("Geography", ["United States", "US territories", "Other English-speaking",
                                      "Data-centre hubs", "Rest of world"])
    w_wd = b.selectbox("Day of week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    w_ret = c3.slider("Returning-visitor share", 0.0, 1.0, 0.2, 0.05)
    w_sess = c3.select_slider("Daily sessions in segment", [14, 50, 100, 500, 1000, 5000, 20000], value=100)
    X = pd.DataFrame([{"page": w_page, "device": w_dev, "geo_group": w_geo, "weekday": w_wd, "month": 3,
                       "is_weekend": int(w_wd in ("Saturday", "Sunday")),
                       "datacenter_country": int(w_geo == "Data-centre hubs"), "returning_share": w_ret,
                       "sessions_per_user": 1.1, "log_sessions": np.log1p(w_sess)}])
    p = model.predict_proba(X)[0, 1]
    st.metric("Predicted probability this segment is well served", pct(p))

# ================================================================== 4. PROFILES
elif view == "User profiles":
    st.title("User profiles and service recommendations")
    st.markdown("Profiles are built from the top drivers (page intent, returning share, geography, device). "
                "**Self-service likelihood** = the model's predicted chance that the profile's traffic lands in a "
                "well-served segment, weighted by sessions.")
    pf = pd.DataFrame(profiles)
    fig = go.Figure()
    for status, (col, sym) in STATUS.items():
        d = pf[pf.status == status]
        fig.add_trace(go.Scatter(x=d.session_share, y=d.self_service_likelihood, mode="markers+text",
                                 name=status, text=d.profile, textposition="top center",
                                 marker=dict(size=16, color=col, symbol=STATUS_SYMBOL[status],
                                             line=dict(color="white", width=2)),
                                 hovertemplate="%{text}<br>share of traffic %{x:.0%}<br>likelihood %{y:.0%}<extra></extra>"))
    fig.update_xaxes(title="Share of human sessions (six pages)", tickformat=".0%",
                     range=[-0.04, pf.session_share.max() + 0.05])
    fig.update_yaxes(title="Self-service likelihood", tickformat=".0%", range=[0, 1.1])
    st.plotly_chart(style(fig, 440), width="stretch")

    for r in profiles:
        col, sym = STATUS[r["status"]]
        with st.container(border=True):
            h, m1, m2, m3 = st.columns([3, 1, 1, 1])
            h.markdown(f"#### {r['profile']}  \n<span style='color:{col}'>{sym} {r['status']}</span> · "
                       f"main pages: {', '.join(r['main_pages'])} · mostly {r['main_device']}", unsafe_allow_html=True)
            m1.metric("Traffic share", pct(r["session_share"]))
            m2.metric("Engagement rate", pct(r["engagement_rate"]))
            m3.metric("Self-service likelihood", pct(r["self_service_likelihood"]))
            st.markdown(f"{r['description']}  \n**Recommended action:** {r['recommendation']}")

# ================================================================== 5. FRICTION
elif view == "Friction map":
    st.title("Content friction map")
    st.markdown("Engagement rate of human traffic for each profile on each of the six pages. Pale cells with "
                "meaningful traffic are friction points.")
    metric = st.radio("Measure", ["Engagement rate", "Bounce rate", "Avg. session (s)"], horizontal=True)
    agg = scored.groupby(["profile", "page"]).apply(lambda d: pd.Series({
        "Engagement rate": rate(d), "Bounce rate": np.average(d.bounce_rate, weights=d.sessions),
        "Avg. session (s)": np.average(d.avg_session_duration, weights=d.sessions), "sessions": d.sessions.sum()}),
        include_groups=False).reset_index()
    agg = agg[agg.sessions >= 200]
    order = [p["profile"] for p in profiles]
    piv = agg.pivot(index="profile", columns="page", values=metric).reindex(index=order, columns=SIX)
    ses = agg.pivot(index="profile", columns="page", values="sessions").reindex(index=order, columns=SIX)
    fmt = (lambda v: f"{v:.0%}") if "rate" in metric else (lambda v: f"{v:.0f}")
    text = piv.map(lambda v: "" if pd.isna(v) else fmt(v))
    scale = BLUES[::-1] if metric == "Bounce rate" else BLUES
    fig = go.Figure(go.Heatmap(z=piv.values, x=SIX, y=order, text=text.values, texttemplate="%{text}",
                               customdata=ses.values, colorscale=scale, xgap=2, ygap=2,
                               colorbar=dict(tickformat=".0%" if "rate" in metric else ".0f"),
                               hovertemplate="%{y} on %{x}<br>" + metric + ": %{text}<br>sessions: %{customdata:,.0f}<extra></extra>"))
    st.plotly_chart(style(fig, 460), width="stretch")
    st.caption("Blank = fewer than 200 human sessions. Bounce colour scale is reversed so darker is always better.")

    pd_ = scored.groupby(["page", "device"]).apply(lambda d: pd.Series({"engagement": rate(d), "sessions": d.sessions.sum()}),
                                                   include_groups=False).reset_index()
    pd_ = pd_[pd_.sessions >= 200]
    fig = px.bar(pd_, x="page", y="engagement", color="device", barmode="group", color_discrete_map=DEVICE_COLOR,
                 category_orders={"page": SIX}, title="Engagement by page and device", hover_data={"sessions": ":,.0f"})
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    fig.update_traces(marker_line_color="white", marker_line_width=2)
    st.plotly_chart(style(fig), width="stretch")

    st.subheader("Biggest content gaps (high traffic x low engagement)")
    agg["lost_sessions"] = agg.sessions * (1 - agg["Engagement rate"])
    gaps = agg.sort_values("lost_sessions", ascending=False).head(8)[["profile", "page", "sessions", "Engagement rate", "lost_sessions"]]
    st.dataframe(gaps.round(3), width="stretch", hide_index=True)

# ================================================================== 6. CHATBOT
elif view == "AI strategy assistant":
    st.title("AI strategy assistant")
    st.caption("Ask about the findings, the method, or what USDA should do for a given user profile.")

    def context_brief():
        v = results["validation"]
        page_eng = {e["page"]: e["engagement_rate"] for e in results["effects"]["page"]}
        bot = rows.groupby("page").apply(lambda d: d[d.bot_flag == "likely_bot"].sessions.sum() / d.sessions.sum(),
                                         include_groups=False).round(3).to_dict()
        return json.dumps({
            "data": "GA4 export for 7 USDA.gov pages, 8 Sep 2025 - 8 Sep 2026, by day x country x device",
            "bot_share_of_sessions_by_page": bot,
            "human_engagement_rate_by_page": page_eng,
            "model": {"type": "gradient-boosted trees, target engagement rate >= 50%", **v},
            "ranked_drivers": [(d["label"], d["importance"]) for d in results["drivers"]],
            "odds_ratios": results["logit_odds_ratios"][:12],
            "profiles": profiles,
        }, default=str)

    SYSTEM = (
        "You are the strategy assistant inside the USDA.gov Engagement Explorer, an analytics app built by a student "
        "team for USDA digital executives. Answer from the analysis results below. Be concise and concrete: lead with "
        "the answer, cite the numbers you use, and when asked what to do, name the user profile, the page, the "
        "recommended service or AI tool, and why (which driver supports it). If the data can't answer something, "
        "say so plainly. Keep answers under about 200 words unless asked for more.\n\n"
        "Method notes: bots were separated with behavioural rules (spikes, <10s sessions, <15% engagement, near-zero "
        "returning users, few GA4 events, 'Access denied' pages) at segment and daily-row level. The model only uses "
        "human traffic for the six named pages (Homepage, Press Releases, Radio, Product of USA, Loans & Grants, "
        "Veterans). Self-service likelihood = predicted chance the profile's traffic lands in a well-served segment.\n\n"
        "ANALYSIS RESULTS (JSON):\n" + context_brief())

    def offline_answer(q):
        """Rule-based fallback so the demo still works without an API key."""
        ql = q.lower()
        for r in profiles:
            if any(w in ql for w in r["profile"].lower().split() if len(w) > 4):
                return (f"**{r['profile']}** ({r['status']}, {pct(r['session_share'])} of human traffic, "
                        f"self-service likelihood {pct(r['self_service_likelihood'])}).\n\n{r['description']}\n\n"
                        f"**Recommended action:** {r['recommendation']}")
        if "driver" in ql or "factor" in ql or "model" in ql:
            d = results["drivers"][:5]
            return "Top drivers of engagement: " + "; ".join(f"{i+1}. {x['label']}" for i, x in enumerate(d)) + "."
        if "bot" in ql:
            return "Radio is dominated by automated traffic (Singapore/China spikes); bots were removed with behavioural rules before modelling."
        under = [r["profile"] for r in profiles if r["status"] == "Underserved"]
        return ("Offline mode (no API key set). Priority profiles: " + ", ".join(under) +
                ". Ask about a profile by name, the drivers, or bots.")

    if "chat" not in st.session_state:
        st.session_state.chat = []
    suggestions = ["Which user profiles are most underserved, and what should USDA do first?",
                   "How did you separate bots from real users?",
                   "What AI tool would help first-time mobile visitors on the homepage?",
                   "Rank the AI roadmap by strength of the predictive drivers."]
    cols = st.columns(len(suggestions))
    clicked = next((s for c, s in zip(cols, suggestions) if c.button(s, width="stretch")), None)
    for m in st.session_state.chat:
        st.chat_message(m["role"]).markdown(m["content"])
    q = st.chat_input("Ask the assistant...") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        st.chat_message("user").markdown(q)
        key = secret("ANTHROPIC_API_KEY")
        with st.chat_message("assistant"):
            if not key:
                answer = offline_answer(q)
                st.markdown(answer)
            else:
                import anthropic
                client = anthropic.Anthropic(api_key=key)
                model_id = secret("CLAUDE_MODEL", "claude-opus-5-5")
                msgs = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]

                def ask():
                    try:   # newest SDK: low effort + server-side refusal fallback
                        return client.beta.messages.stream(
                            model=model_id, max_tokens=16000, system=SYSTEM, messages=msgs,
                            output_config={"effort": "low"},
                            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
                    except TypeError:   # older SDK installed: plain streaming request
                        return client.messages.stream(model=model_id, max_tokens=16000, system=SYSTEM, messages=msgs)

                try:
                    with ask() as stream:
                        answer = st.write_stream(stream.text_stream)
                        final = stream.get_final_message()
                    if final.stop_reason == "refusal":
                        answer = "I can't help with that request. Try asking about the USDA findings or profiles."
                        st.markdown(answer)
                except anthropic.AuthenticationError:
                    answer = "The API key was rejected. Check ANTHROPIC_API_KEY in the app secrets.\n\n" + offline_answer(q)
                    st.markdown(answer)
                except anthropic.RateLimitError:
                    answer = "The assistant is busy (rate limit). Here is the offline answer:\n\n" + offline_answer(q)
                    st.markdown(answer)
                except anthropic.APIError as e:
                    answer = f"The AI service returned an error ({type(e).__name__}). Offline answer:\n\n" + offline_answer(q)
                    st.markdown(answer)
        st.session_state.chat.append({"role": "assistant", "content": answer if isinstance(answer, str) else str(answer)})
    if not secret("ANTHROPIC_API_KEY"):
        st.info("Running in offline mode. Add ANTHROPIC_API_KEY to the app's secrets to enable the Claude assistant.")
