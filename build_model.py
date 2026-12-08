"""
build_model.py - predictive model of engagement drivers on the six named USDA.gov pages.

Input            : data/usda_traffic_clean.csv - the team's shared clean table (built by clean_usda.py,
                   bot rules documented in the README). Copied from /clean_data.
Unit of analysis : one page x date x country x device row of HUMAN traffic (bot_flag == "human").
Target           : well_served = 1 if the row's engagement rate (engaged sessions / sessions) >= 0.5.
                   GA4 counts a session as engaged if it lasts 10s+, has 2+ page views, or a key event,
                   so "engaged" is our proxy for a visitor who found something useful (self-service).
Features         : page, device, geography group, country is a data-centre hub, month, day of week,
                   weekend, returning-visitor share, sessions per user, traffic volume (log sessions).
                   Bounce rate, duration, views and events are NOT used: they are part of GA4's
                   engagement definition (bounce rate = 1 - engagement rate) and would leak the target.
Model            : gradient-boosted trees (HistGradientBoostingClassifier), sessions as sample weight,
                   plus a logistic regression baseline for direction of effects.
Validation       : time-based hold-out (train Sep 2025-May 2026, test Jun-Sep 2026) and 5-fold CV.

Run: python build_model.py      -> writes data/model_results.json and data/scored_rows.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

HERE = Path(__file__).parent
DATA = HERE / "data"
SIX = ["Homepage", "Press Releases", "Radio", "Product of USA", "Loans & Grants", "Veterans"]
CAT = ["page", "device", "geo_group", "weekday"]
NUM = ["month", "is_weekend", "datacenter_country", "returning_share", "sessions_per_user", "log_sessions"]
LABELS = {
    "page": "Page visited", "device": "Device type", "geo_group": "Visitor geography",
    "weekday": "Day of week", "month": "Month / season", "is_weekend": "Weekend vs weekday",
    "datacenter_country": "From a data-centre hub country", "returning_share": "Share of returning visitors",
    "sessions_per_user": "Repeat sessions per user", "log_sessions": "Traffic volume (spike days)",
}
THRESHOLD = 0.5


PAGE_LABELS = {"homepage": "Homepage", "press_releases": "Press Releases", "radio": "Radio",
               "product_of_usa": "Product of USA", "grants_and_loans": "Loans & Grants", "veterans": "Veterans",
               "disaster_resources": "Disaster Resources"}
DATACENTER = {"Singapore", "China", "Hong Kong", "Ireland", "Netherlands"}
ENGLISH = {"United Kingdom", "Canada", "Australia", "New Zealand"}
US_TERR = {"Puerto Rico", "Guam", "U.S. Virgin Islands", "American Samoa", "Northern Mariana Islands"}


def geo_group(c):
    if c == "United States":
        return "United States"
    if c in US_TERR:
        return "US territories"
    if c in ENGLISH:
        return "Other English-speaking"
    if c in DATACENTER:
        return "Data-centre hubs"
    return "Rest of world"


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Add app/model fields to the shared clean table (clean_data/usda_traffic_clean.csv)."""
    d = raw.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["page"] = d["page"].map(PAGE_LABELS)
    d["geo_group"] = d["country"].map(geo_group)
    d["weekday"] = d["date"].dt.day_name()
    d["is_weekend"] = (d["date"].dt.dayofweek >= 5).astype(int)
    d["avg_session_duration"] = d["avg_session_duration_s"]
    d["sessions_per_user"] = (d["sessions"] / d["active_users"].replace(0, np.nan)).fillna(1).clip(0, 5)
    d["exit_rate"] = (d["exits"] / d["sessions"]).clip(0, 1)
    d["returning_share"] = d["returning_share"].fillna(0).clip(0, 1)
    return d


def load():
    d = prepare(pd.read_csv(DATA / "usda_traffic_clean.csv", low_memory=False))
    d = d[(d["bot_flag"] == "human") & d["page"].isin(SIX)].copy()   # 'suspect' and 'likely_bot' excluded
    d["datacenter_country"] = (d["geo_group"] == "Data-centre hubs").astype(int)
    d["log_sessions"] = np.log1p(d["sessions"])
    d["sessions_per_user"] = d["sessions_per_user"].fillna(1).clip(0, 5)
    d["well_served"] = (d["engagement_rate"] >= THRESHOLD).astype(int)
    return d


# ---------------------------------------------------------------- user profiles
# Profiles are rules built from the top drivers (page intent, returning share, geography, device).
# Rows are assigned to the first profile whose rule matches. Recommendations are the team's judgement.
PROFILES = [
    ("Audio & media listeners", lambda d: d.page == "Radio",
     "Visitors to the Radio page: short visits, low engagement, mostly desktop, heavy international share.",
     "Embed a playable episode list with transcripts and podcast/RSS links on the page; offer an AI summary of each segment."),
    ("Label & product checkers", lambda d: d.page == "Product of USA",
     "Consumers and producers checking the voluntary 'Product of USA' label rule.",
     "Add a plain-language FAQ and a label-eligibility checker (chatbot flow) answering 'can my product use this claim?'."),
    ("Program seekers", lambda d: d.page.isin(["Loans & Grants", "Veterans"]) & d.us,
     "US farmers, ranchers and veterans looking for financial or program help - the best-served group.",
     "Keep the clear task structure; add an AI eligibility finder that routes to the right FSA/RD program and local office."),
    ("Returning US regulars", lambda d: d.us & (d.returning_share >= 0.3),
     "US visitors who come back often to the homepage and press releases (stakeholders, staff, press).",
     "Offer 'what's new for you' modules, email/RSS alerts and saved topics; low priority for new AI support."),
    ("First-time US mobile visitors", lambda d: d.us & (d.device == "mobile"),
     "New US visitors on phones, mostly landing on the homepage - the largest underserved group.",
     "Mobile-first task navigation (top 5 tasks above the fold) and an AI search / chat entry point on the homepage."),
    ("First-time US desktop visitors", lambda d: d.us,
     "New US visitors on desktop or tablet, often arriving on news spikes.",
     "Surface timely 'trending topics' panels during news spikes and link them to the matching program pages."),
    ("International browsers", lambda d: ~d.us,
     "Visitors outside the US reading the homepage, press releases or program pages.",
     "Machine-translated summaries and a trade/export FAQ assistant; route agricultural-trade questions to FAS."),
]


def assign_profiles(d):
    d = d.copy()
    d["us"] = d["geo_group"].isin(["United States", "US territories"])
    d["profile"] = None
    for name, rule, *_ in PROFILES:
        m = d["profile"].isna() & rule(d)
        d.loc[m, "profile"] = name
    return d.drop(columns="us")


def gbm():
    pre = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                             ("num", "passthrough", NUM)])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         categorical_features=list(range(len(CAT))), random_state=42)
    return Pipeline([("pre", pre), ("clf", clf)])


def logit():
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CAT),
                             ("num", StandardScaler(), NUM)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])


def metrics(y, p, w):
    return {"auc": round(roc_auc_score(y, p, sample_weight=w), 3),
            "accuracy": round(accuracy_score(y, p >= 0.5, sample_weight=w), 3),
            "balanced_accuracy": round(balanced_accuracy_score(y, p >= 0.5, sample_weight=w), 3)}


def main():
    d = load()
    X, y, w = d[CAT + NUM], d["well_served"], d["sessions"]
    w_fit = np.sqrt(w)  # damp the huge US-homepage rows so the model still learns from small segments

    train = d["date"] < "2026-06-01"
    test = ~train
    g, lr = gbm(), logit()
    g.fit(X[train], y[train], clf__sample_weight=w_fit[train])
    lr.fit(X[train], y[train], clf__sample_weight=w_fit[train])
    pg, pl = g.predict_proba(X[test])[:, 1], lr.predict_proba(X[test])[:, 1]
    base_rate = float(np.average(y[train], weights=w[train]))
    validation = {
        "split": "train Sep 2025-May 2026, test Jun-Sep 2026",
        "n_train_rows": int(train.sum()), "n_test_rows": int(test.sum()),
        "gradient_boosting": metrics(y[test], pg, w[test]),
        "logistic_regression": metrics(y[test], pl, w[test]),
        "majority_class_accuracy": round(float(max(np.average(y[test], weights=w[test]),
                                                   1 - np.average(y[test], weights=w[test]))), 3),
    }
    cv = cross_val_score(gbm(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="roc_auc")
    validation["cv5_auc_mean"], validation["cv5_auc_sd"] = round(cv.mean(), 3), round(cv.std(), 3)

    # Ranked drivers: permutation importance (drop in AUC when a feature is shuffled) on the hold-out set
    pi = permutation_importance(g, X[test], y[test], scoring="roc_auc", n_repeats=10, random_state=42)
    drivers = sorted(({"feature": f, "label": LABELS[f], "importance": round(float(m), 4), "sd": round(float(s), 4)}
                      for f, m, s in zip(CAT + NUM, pi.importances_mean, pi.importances_std)),
                     key=lambda r: -r["importance"])

    # Direction of effects from the logistic regression (refit on all data)
    lr_all = logit().fit(X, y, clf__sample_weight=w_fit)
    names = lr_all.named_steps["pre"].get_feature_names_out()
    coefs = sorted(({"term": n.replace("cat__", "").replace("num__", ""), "odds_ratio": round(float(np.exp(c)), 3)}
                    for n, c in zip(names, lr_all.named_steps["clf"].coef_[0])), key=lambda r: -abs(np.log(r["odds_ratio"])))

    # Final model on all data -> score every row (used by the app for profiles and the what-if tool)
    final = gbm().fit(X, y, clf__sample_weight=w_fit)
    d["p_well_served"] = final.predict_proba(X)[:, 1]

    d = assign_profiles(d)
    prof = []
    total = d.sessions.sum()
    for name, _, desc, rec in PROFILES:
        s_ = d[d.profile == name]
        top_dev = s_.groupby("device").sessions.sum().idxmax()
        prof.append({"profile": name, "description": desc, "recommendation": rec,
                     "sessions": int(s_.sessions.sum()), "session_share": round(float(s_.sessions.sum() / total), 3),
                     "engagement_rate": round(float(s_.engaged_sessions.sum() / s_.sessions.sum()), 3),
                     "self_service_likelihood": round(float(np.average(s_.p_well_served, weights=s_.sessions)), 3),
                     "returning_share": round(float(np.average(s_.returning_share, weights=s_.sessions)), 3),
                     "main_device": top_dev,
                     "main_pages": s_.groupby("page").sessions.sum().sort_values(ascending=False).head(3).index.tolist()})
    prof.sort(key=lambda r: r["self_service_likelihood"])
    for i, r in enumerate(prof):
        r["status"] = "Underserved" if r["self_service_likelihood"] < 0.6 else ("At risk" if r["self_service_likelihood"] < 0.8 else "Well served")
    (DATA / "profiles.json").write_text(json.dumps(prof, indent=2))

    # Category-level effect: weighted engagement and model probability per level of each categorical driver
    effects = {}
    for f in ["page", "device", "geo_group", "weekday"]:
        t = d.groupby(f).apply(lambda s: pd.Series({
            "sessions": int(s.sessions.sum()),
            "engagement_rate": float(s.engaged_sessions.sum() / s.sessions.sum()),
            "p_well_served": float(np.average(s.p_well_served, weights=s.sessions))}), include_groups=False)
        effects[f] = t.reset_index().round(3).to_dict("records")

    out = {"target": f"engagement rate >= {THRESHOLD}", "train_base_rate": round(base_rate, 3),
           "validation": validation, "drivers": drivers, "logit_odds_ratios": coefs[:25], "effects": effects}
    (DATA / "model_results.json").write_text(json.dumps(out, indent=2))
    keep = ["page", "date", "country", "geo_group", "device", "weekday", "month", "is_weekend", "sessions",
            "engaged_sessions", "active_users", "returning_share", "sessions_per_user", "engagement_rate",
            "bounce_rate", "avg_session_duration", "exit_rate", "views_per_session", "p_well_served",
            "datacenter_country", "log_sessions", "profile"]
    d[keep].to_csv(DATA / "scored_rows.csv", index=False)
    import joblib
    joblib.dump(final, DATA / "engagement_model.joblib")
    print(json.dumps(validation, indent=2))
    for r in drivers:
        print(f"{r['importance']:.4f}  {r['label']}")
    print(coefs[:15])


if __name__ == "__main__":
    main()
