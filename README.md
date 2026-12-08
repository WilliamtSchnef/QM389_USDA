# USDA.gov Engagement Explorer (QM 389 final project)

Interactive Streamlit app and AI strategy assistant for USDA executives. It shows system-wide traffic on
seven USDA.gov pages, separates genuine visitors from bot traffic, models which factors drive engagement
and self-service on the six priority pages (homepage, press releases, radio, Product of USA, loans and
grants, veterans), turns those drivers into user profiles with service recommendations, and maps where
underserved profiles struggle.

## Deployed app

- **URL:** `TODO: add the Streamlit Community Cloud URL after deploying`
- **Credentials:** none (public app). The AI assistant uses the team's Anthropic API key stored in the app's
  Streamlit secrets; viewers do not need one.

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app (6 views, see below) |
| `clean_usda.py` | Cleans the raw GA4 export and applies the bot rules -> `data/usda_traffic_clean.csv` |
| `build_model.py` | Trains and validates the engagement model, builds profiles -> the other files in `data/` |
| `data/usda_traffic_clean.csv` | Final clean dataset: one row per page x date x country x device, with bot flags |
| `data/scored_rows.csv` | Human rows of the six pages with model probability and profile |
| `data/model_results.json` | Validation metrics, ranked drivers, odds ratios, per-category effects |
| `data/profiles.json` | The seven user profiles with metrics and recommendations |
| `data/engagement_model.joblib` | The fitted model (used by the what-if tool) |
| `requirements.txt` | Pinned Python packages |
| `.streamlit/secrets.toml.example` | Template for the API key secret |

## Run it

```bash
pip install -r requirements.txt
python clean_usda.py "USDA _Dataset_Raw.xlsx" data/      # only if rebuilding from the raw export
python build_model.py                                     # only if rebuilding the model
streamlit run app.py
```

The data files are already in `data/`, so `streamlit run app.py` is enough. Without an API key the assistant
runs in an offline, rule-based mode so the demo never breaks.

**Deploy (Streamlit Community Cloud):** push this folder to a GitHub repo, create an app at
share.streamlit.io pointing to `app.py` (Python 3.11 or newer), and paste `ANTHROPIC_API_KEY = "..."` into
*App settings > Secrets*.

## App views

1. **System overview** - KPIs, weekly sessions by page, sessions and engagement by page, device, country and
   weekday. Sidebar filters: pages, devices, date range, and traffic type (human / human + suspect / all).
2. **Bot filtering** - human vs. suspect vs. likely-bot share per page, daily traffic by type, sessions caught
   by each rule, largest bot segments.
3. **Engagement drivers** - validation metrics, ranked drivers, how each driver plays out, odds ratios, and a
   what-if tool that predicts the self-service likelihood of any visitor segment.
4. **User profiles** - seven profiles plotted by traffic share and self-service likelihood, each with a
   recommended service or action.
5. **Friction map** - profile x page heatmap (engagement, bounce or session length), page x device chart,
   and the biggest content gaps ranked by "lost" (non-engaged) sessions.
6. **AI strategy assistant** - chatbot that explains the analysis and recommends actions per profile.

## Data cleaning

Source: GA4 free-form export `USDA _Dataset_Raw.xlsx`, 7 sheets (one per page), 8 Sep 2025 to 8 Sep 2026,
broken down by page title, month, day, country and device. `clean_usda.py`:

1. Drops the metadata lines and grand-total row, combines the two-row header, reshapes device columns to
   long form (read by name, because device order differs by sheet), drops GA "Totals" columns and all-zero
   device rows (111k -> 36.6k rows).
2. Builds a real date. There is no year column, so Sep 8-30 and Oct-Dec are 2025 and Jan-Sep 7 are 2026.
   Sep 8 exists in both years and GA merged it; it is filed under 2025 and flagged `date_ambiguous`.
3. Keeps garbled non-English page titles (flagged) and uses the page path as the page key.
4. Derives engagement rate, events per session, returning share, and a `low_volume` flag (< 42 sessions;
   GA values come in steps of about 14, so these rows are thin).

## How bot traffic was separated

Rules are behavioural; no country is flagged just for being that country.

**Segment level** (page x country x device over the year, 280+ sessions). A bot segment breaks 2+ of: returning
users < 2%, engagement < 15%, average session < 10 s, < 1.5 events per session; or has 5,000+ sessions with
< 0.5% returning users (automated monitors).

**Row level** (one day, 42+ sessions): R1 spike (500+ sessions and > 10x the segment's typical day),
R2 average session < 5 s, R3 engagement < 10%, R4 returning share < 2%, R5 < 1.5 events per session,
R6 "Access denied" page.

A row is **likely bot** if its segment is a bot segment, it breaks 2+ row rules, or it is an "Access denied"
page. **Suspect** = exactly one quality rule. A spike alone stays human: the October 2025 homepage spikes have
4-6 minute sessions and normal returning share (shutdown and SNAP news).

Result: 44.2% of sessions are human, 1.8% suspect, 54.0% likely bot. The Radio page is 90.6% bot (Singapore
desktop alone is 3.1M three-second visits); press releases are 23% bot; other pages are under 4%. Thresholds were
set by inspection, not tuned on labelled data, and rows are daily aggregates, so the split is an estimate.

## Predictive model

- **Question:** which visitor and session factors are associated with engaged, self-served visits?
- **Unit:** one human page x date x country x device row on the six priority pages (26,826 rows).
- **Target:** `well_served` = engagement rate >= 50%. GA4 counts a session as engaged when it lasts 10+ seconds,
  has 2+ page views or a key event, so this is the best available proxy for successful self-service.
- **Candidate predictors:** page, device, geography group (US, US territories, other English-speaking,
  data-centre hub countries, rest of world), month, day of week, weekend, returning-visitor share, sessions per
  user, traffic volume (log sessions). Bounce rate, session duration, views and events are excluded because they
  are part of the engagement definition (bounce rate = 1 - engagement rate) and would leak the target.
- **Model:** gradient-boosted trees (`HistGradientBoostingClassifier`, 300 iterations, learning rate 0.05),
  weighted by the square root of sessions so large US rows count more without drowning out small segments.
  A logistic regression is fitted alongside for the direction of effects (odds ratios).
- **Validation:**

| Check | Gradient boosting | Logistic regression |
|---|---|---|
| Time hold-out AUC (train Sep 2025-May 2026, test Jun-Sep 2026) | **0.94** | 0.88 |
| Hold-out accuracy (majority-class baseline 0.81) | 0.90 | 0.89 |
| Hold-out balanced accuracy | 0.82 | 0.75 |
| 5-fold stratified CV AUC | 0.81 ± 0.01 | - |

  The hold-out score is higher than cross-validation partly because summer traffic is more homogeneous; we
  report CV AUC 0.81 as the conservative figure. Veterans data only exists from June 2026, so that page is
  seen only in the test period.

- **Ranked drivers** (permutation importance, drop in hold-out AUC): 1. page visited (0.14), 2. share of
  returning visitors (0.12), 3. visitor geography (0.05), 4. traffic volume / spike days (0.03), 5. device (0.01),
  6. repeat sessions per user (0.01). Day of week, month and weekend add almost nothing.
- **Direction** (odds ratios vs. the reference level): US visitors have about 7x the odds of a well-served segment
  compared with visitors from data-centre hub countries; Loans & Grants 2.5x the homepage, while Radio (0.06x),
  Product of USA (0.13x) and Press Releases (0.40x) are much lower; each standard-deviation rise in returning
  share 2.4x; mobile 0.78x desktop; spike days lower.

## User profiles

Built as rules from the top drivers (page intent, returning share, geography, device); each human row is assigned
to the first matching profile. Self-service likelihood = sessions-weighted mean model probability.

| Profile | Share of human sessions | Engagement | Self-service likelihood | Status |
|---|---|---|---|---|
| Audio & media listeners (Radio) | 9% | 28% | 10% | Underserved |
| First-time US mobile visitors | 32% | 51% | 47% | Underserved |
| Label & product checkers (Product of USA) | 0.3% | 53% | 55% | Underserved |
| International browsers | 10% | 58% | 61% | At risk |
| First-time US desktop visitors | 17% | 61% | 75% | At risk |
| Returning US regulars | 26% | 67% | 97% | Well served |
| Program seekers (Loans & Grants, Veterans) | 6% | 76% | 98% | Well served |

Recommendations for each profile are in the app and `data/profiles.json` (they are the team's judgement,
informed by the drivers).

## AI strategy assistant

The assistant calls Claude (`claude-opus-5-5` by default, set `CLAUDE_MODEL` to change) through the official
`anthropic` Python SDK with streaming. Every request carries a system prompt holding the analysis results as JSON
(bot shares, engagement by page, validation metrics, ranked drivers, odds ratios, all profiles and
recommendations), so answers are grounded in this project's numbers rather than general knowledge. The
conversation history is sent each turn so follow-up questions work. Server-side refusal fallback is enabled.
If no API key is configured or the API fails, a rule-based fallback answers questions about profiles, drivers
and bots from the same files.
