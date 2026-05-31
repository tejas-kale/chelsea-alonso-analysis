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

### Data sources

| Source | Reader | Used for |
|---|---|---|
| FBref (via `soccerdata`) | `read_team_season_stats`, `read_team_match_stats`, `read_player_season_stats`, `read_lineup` | standard / misc / shooting team & player stats, lineups |
| FBref advanced (custom) | `src.fbref_scraper.FBrefAdvanced` | passing / possession / defense / gca / passing_types — tables `soccerdata` 1.9.0 does **not** expose |
| Understat (via `soccerdata`) | `read_team_match_stats` | real per-match **PPDA** + xG |
| SoFIFA (via `soccerdata`) | `read_ratings` | FIFA attribute vectors for role-fit |

`soccerdata` 1.9.0's FBref reader only exposes `standard / keeper / shooting /
playing_time / misc` for team & player season stats — not `passing`,
`possession`, `defense` or `goal_shot_creation`. Those tables are free on FBref
but live inside HTML comments, so `src/fbref_scraper.py` subclasses
`soccerdata.FBref` (reusing its cached, rate-limited session) and parses them
directly into the same `team_season_{slug}_{stat_type}.parquet` paths the
mapping layer already reads.

### Live FBref column mapping

`src/mapping.py` translates raw, *flattened* soccerdata frames into the processed
schema. It handles several live-data realities:

- **Season codes** come back as `2324`; `fbref_season_to_display` normalises them
  to `2023-2024`.
- **Team names** are FBref short forms (`Leverkusen`, or `vs Chelsea` for
  opponent rows) — and Understat uses its own names; `normalise_team` maps them
  all to display names.
- **Columns** are group-prefixed after flattening (`Performance_Int`,
  `Total_Att`, `Carries_PrgDist`). They are resolved through *alias lists*
  (`resolve_column`) rather than one hardcoded spelling, so minor naming drift
  does not silently zero-out a metric.

`src/process.py` wires **every** processed table to live data when the raw files
exist: `pressing` (def-actions proxy + real Understat PPDA via `merge_pressing`),
`buildup`, `set_pieces`, `player_fits`, and the lineup-dependent `squad_health`,
`wing_backs` and `alonso_dna`. Detailed player roles (LB/RB/CM/AM…) come from each
player's modal starting position in the lineups, since FBref's season `pos` is
only coarse (`DF/MF/FW`).

> **Remaining gaps (free data).**
> - *PPDA* now uses Understat's real per-match value (`att/def`). FBref's own
>   *press-success %* and *pitch-zone press split* still aren't published by
>   modern FBref, so those specific fields stay `NaN`; the Pressing page shows a
>   defensive-actions proxy (`Fls + Int + TklW` per 90) alongside real PPDA.
> - *Striker drop-deep* (`striker_mid_touch_pct`) needs player-level touch-by-third
>   data, which is published only at team level — so this one DNA component stays
>   `NaN` on live data. The other DNA components are real.
>
> The synthetic demo dataset fills every field (including these) so charts and
> the benchmark lines are always demonstrable offline.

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
