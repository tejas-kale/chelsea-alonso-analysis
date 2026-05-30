# Xabi Alonso at Chelsea — Tactical Analytics

A football-analytics dashboard tracking Xabi Alonso's coaching fingerprint across
**Bayer Leverkusen (2020–2025)**, **Real Madrid (2025–26)** and **Chelsea
(2026–27 →)**. It quantifies how his 3-box-3 system reshapes a club's underlying
numbers — pressing, build-up, set pieces, wing-back output, squad stability — and
projects what to expect at Chelsea against the Leverkusen 2023-24 benchmark.

## Project layout

```
chelsea-alonso-analysis/
├── data/
│   ├── raw/          # soccerdata cache output (gitignored)
│   └── processed/    # cleaned parquet tables (gitignored)
├── src/
│   ├── config.py        # seasons / clubs / leagues / benchmarks / paths
│   ├── collect.py       # data collection via soccerdata (FBref + SoFIFA)
│   ├── metrics.py       # pure metric-computation functions
│   ├── player.py        # FIFA attribute role-fit scoring
│   ├── viz.py           # Streamlit-free Plotly chart factories + loaders
│   ├── dashboard_ui.py  # shared Streamlit sidebar / filtering helpers
│   ├── process.py       # raw -> processed table builder (sample fallback)
│   └── sample_data.py   # synthetic demo dataset generator
├── app.py            # Streamlit landing page
├── pages/            # 7 dashboard pages (Pressing … Player Roles)
└── tests/            # pytest suite (metrics, player, collect, dashboard)
```

## Setup

```bash
uv sync                      # install all dependencies (incl. dev)
```

## Running

```bash
# 1. Collect raw data (FBref + SoFIFA). Failures per-table are isolated.
uv run python -m src.collect

# 2. Build processed tables. Falls back to a synthetic demo dataset when no
#    raw data is present, so the dashboard always has something to show.
uv run python -m src.process        # or: python -m src.sample_data

# 3. Launch the dashboard.
uv run streamlit run app.py
```

If SoFIFA scraping is blocked (it needs a headless Chrome), download the
`stefanoleone992` FIFA dataset CSV from Kaggle and place it at
`data/raw/kaggle_players.csv`; `collect_sofifa_ratings` will use it automatically.

## Key reference points

All tracked constants live in `src/config.py`. The headline target is Alonso's
unbeaten **Leverkusen 2023-24** season (PPDA 7.5, 57% possession, 18% long-balls,
52 progressive passes/90, combined wing-back G+A of 39), drawn as a gold benchmark
line on every relevant chart.

## Tests

```bash
uv run python -m pytest tests/ -v
```

Covers metric maths (PPDA, press zones, build-up, asymmetry, settled-XI), role-fit
scoring, mocked data collection, and a no-crash smoke test of every dashboard page.
