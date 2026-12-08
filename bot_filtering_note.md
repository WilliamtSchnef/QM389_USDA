# USDA traffic data: cleaning and bot filtering (first version)

Source: `USDA _Dataset_Raw.xlsx` (GA4 free-form export, 7 sheets, 2025-09-08 to 2026-09-08).
Script: `clean_usda.py` (re-runs everything: `python clean_usda.py "USDA _Dataset_Raw.xlsx" out/`).

## Outputs
| File | What it is |
|---|---|
| `usda_traffic_clean.csv` | Main tidy table. One row = page x date x country x device (36,630 rows). All metrics, derived rates, bot flag, and every rule as a True/False column. |
| `segment_bot_scores.csv` | Year-level stats and rule results for every page x country x device segment. |
| `daily_sessions_by_page_and_flag.csv` | Sessions per page per day split into human / suspect / likely_bot. Handy for trend charts. |

## Cleaning steps
1. Dropped the 7 metadata lines, combined the 2-row header (device row + metric row), dropped the grand-total row.
2. Reshaped device columns to long form (`device` = desktop / mobile / tablet / smart tv). Read by name, so the different device order on Grants and Loans, Veterans and Disaster Resources is handled.
3. Dropped the GA "Totals" columns. Users are not additive across devices, so recompute totals from the device rows (sessions, events, exits sum cleanly).
4. Dropped device rows that are all zero (a sheet lists every device for every day/country, even when nothing happened). 111k device rows down to 36.6k.
5. Added `page` (short key per sheet: homepage, radio, press_releases, product_of_usa, grants_and_loans, veterans, disaster_resources).
6. Built a real `date`. There is no year column, so Oct–Dec and Sep 8–30 are 2025, Jan–Aug and Sep 1–7 are 2026. **Guess:** Sep 8 appears in both years and GA merges them into one row; it is assigned to 2025 and marked `date_ambiguous` (130 rows).
7. Kept the raw `page_title` and added `page_title_garbled` for the 70 rows with broken non-English characters (path is the reliable page key anyway).
8. Derived: `engagement_rate`, `events_per_session`, `returning_share`, `new_users_est`, `views_est`.
9. `low_volume` = fewer than 42 sessions. GA values come in steps of about 14 (so 14 = one real visit, scaled), meaning those rows are too thin to judge alone. That is 59% of rows but a small share of traffic.

## Bot rules
Two levels. A row is **likely_bot** if its segment is a bot segment, or the row itself breaks 2+ row rules, or the page shown was "Access denied".

**Segment level** (page x country x device over the whole year, at least 280 sessions). Bot segment if 2+ of:
- S1 returning users under 2% of active users
- S2 engagement rate under 15%
- S3 average session under 10 seconds
- S4 under 1.5 events per session (real GA4 visits log about 3+: session_start, page_view, user_engagement)

or S5: 5,000+ sessions in a year with under 0.5% returning users (catches automated monitors that sit on the page, e.g. Ireland desktop on press releases: 29k sessions, 19-minute average, 14 returning users).

**Row level** (one day, at least 42 sessions):
- R1 spike: 500+ sessions and over 10x that segment's typical day
- R2 average session under 5 seconds
- R3 engagement rate under 10%
- R4 returning share under 2% (only with 280+ users)
- R5 under 1.5 events per session
- R6 page title "Access denied" (served a block page)

**suspect** = exactly one quality rule (R2–R5) fired and nothing else. Kept separate so you can include or drop it.
A spike on its own (R1 only) stays **human**: the big homepage spikes on Oct 1–7 and Oct 26–31, 2025 look like real visitors (high engagement, 4–6 min sessions, normal returning share), which fits the shutdown and SNAP news.

## Result (sessions)
| | Sessions | Share |
|---|---|---|
| Human | 6,723,484 | 44.2% |
| Suspect | 277,800 | 1.8% |
| Likely bot | 8,217,134 | 54.0% |

| Page | Human % | Bot % |
|---|---|---|
| Homepage | 95.5 | 3.6 |
| Radio | 6.9 | 90.6 |
| Press releases | 73.4 | 23.1 |
| Grants and loans | 99.5 | 0.4 |
| Product of USA | 95.7 | 1.3 |
| Veterans | 98.1 | 1.9 |
| Disaster resources | 95.4 | 3.2 |

Main bot sources: Radio page desktop traffic from Singapore (3.1M sessions, 3-second visits), China (spikes Apr–Jul 2026, ~4% engaged), the US (Aug 14–20, 2026, sub-second visits), and a long tail of countries (Vietnam, Brazil, Bangladesh, Pakistan, Mexico...) whose visits log only ~1 event and almost no returning users. Also Netherlands desktop on the homepage and Hong Kong and Ireland desktop on press releases.

## Caveats (judgment calls)
- All thresholds are chosen by inspection, not tuned against labelled data. Change them at the top of `clean()`.
- Rows are daily aggregates, so a flagged row can still contain some humans (and vice versa). The split is an estimate.
- No country is flagged just for being that country; every flag comes from behaviour.
- Disaster Resources is an extra sheet not named in the brief; kept, easy to filter out.
