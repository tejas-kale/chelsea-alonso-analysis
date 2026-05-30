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

# 2. Build processed tables. Generates a synthetic demo dataset as a baseline,
#    then overwrites individual tables with LIVE data wherever the required raw
#    files exist, so the dashboard is always populated.
uv run python -m src.process        # or: python -m src.sample_data (demo only)

# 3. Launch the dashboard.
uv run streamlit run app.py
```

### Live FBref column mapping

`src/mapping.py` translates raw, *flattened* soccerdata frames into the processed
schema. It handles three live-data realities:

- **Season codes** come back as `2324`; `fbref_season_to_display` normalises them
  to `2023-2024`.
- **Team names** are FBref short forms (`Leverkusen`, or `vs Chelsea` for
  opponent rows); `normalise_team` maps them to display names.
- **Columns** are group-prefixed after flattening (`Performance_Int`,
  `Total_Att`, `Carries_PrgDist`). They are resolved through *alias lists*
  (`resolve_column`) rather than one hardcoded spelling, so minor FBref naming
  drift does not silently zero-out a metric.

`src/process.py` wires `buildup`, `set_pieces`, `player_fits` and a `pressing`
proxy to live data; player-lineup–dependent tables (`wing_backs`, `alonso_dna`,
`squad_health`) stay on demo data pending a reliable per-match lineup source.

> **Note on PPDA.** Modern FBref no longer publishes the StatsBomb "Pressures" /
> pitch-zone columns the original PPDA formula assumed. Live pressing therefore
> falls back to the defensive-actions proxy (`Fls + Int + TklW` per 90) used in
> the project notebook; PPDA / press-success fields are left `NaN` and the
> Pressing page surfaces the proxy chart instead. The demo dataset still
> includes synthetic PPDA so the benchmark visualisation is demonstrable.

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
