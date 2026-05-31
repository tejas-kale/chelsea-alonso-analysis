"""Custom FBref scraper for the advanced team-season tables soccerdata omits.

``soccerdata`` 1.9.0 only exposes ``standard / keeper / shooting / playing_time
/ misc`` for team-season stats — it does **not** expose ``passing``,
``possession``, ``defense`` or ``goal_shot_creation``. Those tables exist for
free on FBref; they just live inside HTML comments on the competition pages.

This module subclasses :class:`soccerdata.FBref` so it reuses the parent's
authenticated/cached HTTP session, ``read_seasons()`` URL discovery and rate
limiting. We only add the page-fetch + comment-unwrapping needed to parse the
extra tables, returning flattened, single-level-column DataFrames matching the
shape :mod:`src.mapping` expects.
"""
from __future__ import annotations

import io
import logging
import re

import pandas as pd

try:
    import soccerdata as sd
    from soccerdata.fbref import FBREF_API
except Exception:  # pragma: no cover - only when dependency missing
    sd = None  # type: ignore
    FBREF_API = "https://fbref.com"

logger = logging.getLogger(__name__)

# stat_type -> (FBref page slug, table-id stem). The squad "for" table id on a
# competition page is ``stats_squads_{stem}_for``.
ADVANCED_PAGES: dict[str, tuple[str, str]] = {
    "passing": ("passing", "passing"),
    "possession": ("possession", "possession"),
    "defense": ("defense", "defense"),
    "goal_shot_creation": ("gca", "gca"),
    "passing_types": ("passing_types", "passing_types"),
}

_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    """Underscore-join MultiIndex columns, dropping the 'Unnamed' spacer level."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [
            "_".join(
                str(lvl) for lvl in col
                if str(lvl) and "Unnamed" not in str(lvl)
            )
            for col in df.columns
        ]
    return df


def _read_table_by_id(html: str, table_id: str) -> pd.DataFrame | None:
    """Find ``<table id=table_id>`` in ``html`` (incl. inside comments) and parse it.

    FBref hides most secondary tables inside HTML comments to speed page render;
    we therefore search both the live document and every comment block.
    """
    candidates = [html] + _COMMENT_RE.findall(html)
    needle = f'id="{table_id}"'
    for chunk in candidates:
        if needle not in chunk:
            continue
        try:
            tables = pd.read_html(io.StringIO(chunk), attrs={"id": table_id})
        except ValueError:
            continue
        if tables:
            return tables[0]
    return None


class FBrefAdvanced(sd.FBref if sd is not None else object):  # type: ignore[misc]
    """FBref reader extended with the advanced team-season tables.

    Usage mirrors the parent::

        FBrefAdvanced(leagues=league, seasons=seasons).read_team_season_advanced("passing")
    """

    def read_team_season_advanced(self, stat_type: str) -> pd.DataFrame:
        """Return the flattened squad "for" table for ``stat_type`` across seasons.

        Adds ``league`` and ``season`` columns. Unknown stat types raise
        ``ValueError``; a season whose table cannot be found is skipped with a
        warning (never raises), so one bad page does not abort the rest.
        """
        if stat_type not in ADVANCED_PAGES:
            raise ValueError(
                f"Invalid stat_type {stat_type!r}; expected one of {list(ADVANCED_PAGES)}"
            )
        page, stem = ADVANCED_PAGES[stat_type]
        table_id = f"stats_squads_{stem}_for"
        seasons = self.read_seasons()

        frames: list[pd.DataFrame] = []
        for (lkey, skey), season in seasons.iterrows():
            base = season.url.split("/")
            url = FBREF_API + "/".join(base[:-1]) + f"/{page}/" + base[-1]
            filepath = self.data_dir / f"teams_{lkey}_{skey}_{page}.html"
            try:
                reader = self.get(url, filepath)
                html = reader.read().decode("utf-8", errors="replace")
                table = _read_table_by_id(html, table_id)
                if table is None:
                    logger.warning("No '%s' table found at %s", table_id, url)
                    continue
                table = _flatten(table)
                # Drop the per-squad rank/duplicate header rows FBref includes.
                if "Rk" in table.columns:
                    table = table[table["Rk"].astype(str).str.fullmatch(r"\d+")]
                table["league"] = lkey
                table["season"] = skey
                frames.append(table.reset_index(drop=True))
            except Exception as exc:  # noqa: BLE001 - isolate per-season failures
                logger.error("FAILED advanced %s %s/%s: %s", stat_type, lkey, skey, exc)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)
