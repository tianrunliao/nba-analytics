"""Per-game play-by-play and per-season player bio / position from stats.nba.com, stored as
parquet (parsed rows; the manifest keeps the URL, fetch time, sha256 of the parquet file and of
the raw response text).

    python -m nba_sos.pipeline fetch-pbp --from 2016-17     # one request per regular-season game
    python -m nba_sos.pipeline fetch-bio                    # one request per season + one

Layout under data/raw/:
  pbp/<season>/<game_id>.parquet       PlayByPlayV3 actions of one game (all columns)
  player_bio/<season>.parquet          LeagueDashPlayerBioStats (height, weight, age, draft)
  player_index/all.parquet             PlayerIndex, historical (every player: position, height)
  draft_combine/<draft year>.parquet   DraftCombinePlayerAnthro (height, wingspan, reach, weight)
  tracking_possessions_by_team/<season>/<team_id>.parquet
                                       the same player measures with the team filter, so a
                                       player traded mid-season has one row per team
  tracking_possessions_{player,team}/<season>.parquet
                                       LeagueDashPtStats "Possessions" (touches, time of possession,
                                       seconds and dribbles per touch), season totals, 2013-14 on

One file per game makes the long download resumable: files already present are skipped.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import logging
import time
from collections.abc import Callable

import pandas as pd
from nba_api.stats.library.http import NBAStatsResponse

from ..config import Paths, season_start_year
from .raw_store import RawStore

log = logging.getLogger(__name__)


def pbp_relpath(season: str, game_id: str) -> str:
    return f"pbp/{season}/{game_id}.parquet"


def _pbp_request(game_id: str, timeout: int) -> tuple[str, str]:
    from nba_api.stats.endpoints import playbyplayv3

    ep = playbyplayv3.PlayByPlayV3(game_id=game_id, timeout=timeout)
    return ep.nba_response.get_response(), ep.nba_response.get_url()


def parse_pbp(text: str) -> pd.DataFrame:
    game = json.loads(text)["game"]
    df = pd.DataFrame(game["actions"])
    if df.empty:
        raise ValueError(f"no actions for game {game.get('gameId')}")
    df.insert(0, "gameId", str(game["gameId"]).zfill(10))
    return df


def _season_request(endpoint: str, season: str, timeout: int) -> tuple[str, str]:
    from nba_api.stats.endpoints import draftcombineplayeranthro, leaguedashplayerbiostats, playerindex

    if endpoint == "player_bio":
        ep = leaguedashplayerbiostats.LeagueDashPlayerBioStats(
            season=season, season_type_all_star="Regular Season", timeout=timeout
        )
    elif endpoint == "player_index":
        # historical: every player who ever played, with his (latest) listed position
        ep = playerindex.PlayerIndex(season=season, historical_nullable="1", timeout=timeout)
    elif endpoint in ("tracking_possessions_player", "tracking_possessions_team"):
        from nba_api.stats.endpoints import leaguedashptstats

        ep = leaguedashptstats.LeagueDashPtStats(
            season=season,
            season_type_all_star="Regular Season",
            pt_measure_type="Possessions",
            player_or_team="Player" if endpoint.endswith("player") else "Team",
            per_mode_simple="Totals",
            timeout=timeout,
        )
    elif endpoint == "draft_combine":
        # ``season`` is the draft year here (e.g. "2023" for the 2023-24 rookies)
        ep = draftcombineplayeranthro.DraftCombinePlayerAnthro(season_year=season, timeout=timeout)
    else:
        raise ValueError(endpoint)
    return ep.nba_response.get_response(), ep.nba_response.get_url()


DATASET = {
    "player_bio": "LeagueDashPlayerBioStats",
    "player_index": "PlayerIndex",
    "draft_combine": "Results",
    "tracking_possessions_player": "LeagueDashPtStats",
    "tracking_possessions_team": "LeagueDashPtStats",
}
TRACKING_FIRST_SEASON = "2013-14"  # player tracking (touches, time of possession) starts here


def parse_season(endpoint: str, text: str) -> pd.DataFrame:
    ds = NBAStatsResponse(response=text, status_code=200, url="").get_data_sets()[DATASET[endpoint]]
    return pd.DataFrame(ds["data"], columns=ds["headers"])


def _store_parquet(
    store: RawStore,
    relpath: str,
    request: Callable[[], tuple[str, str]],
    parse: Callable[[str], pd.DataFrame],
    meta: dict,
    cfg: dict,
    sleep: Callable[[float], None],
) -> dict | None:
    """Request, parse, write parquet; None when the file exists. Raises after max_retries."""
    if store.exists(relpath):
        return None
    retries = int(cfg["max_retries"])
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            text, url = request()
            df = parse(text)
            buf = io.BytesIO()
            df.to_parquet(buf, index=False)
            rec = store.write(
                relpath,
                buf.getvalue(),
                {
                    "source": "stats.nba.com",
                    "url": url,
                    "attempt": attempt,
                    "rows": int(len(df)),
                    "raw_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    **meta,
                },
            )
            sleep(float(cfg["sleep_between_requests_s"]))
            return rec
        except Exception as err:  # noqa: BLE001 - re-raised after retries
            last = err
            if attempt < retries:
                sleep(float(cfg["retry_backoff_s"]) * attempt)
    raise RuntimeError(f"{relpath} failed after {retries} attempts") from last


def fetch_pbp(
    store: RawStore,
    season: str,
    game_id: str,
    cfg: dict,
    request: Callable[[str, int], tuple[str, str]] = _pbp_request,
    sleep: Callable[[float], None] = time.sleep,
) -> dict | None:
    timeout = int(cfg["request_timeout_s"])
    return _store_parquet(
        store,
        pbp_relpath(season, game_id),
        lambda: request(game_id, timeout),
        parse_pbp,
        {"endpoint": "playbyplayv3", "name": "pbp", "season": season, "game_id": game_id},
        cfg,
        sleep,
    )


def fetch_pbp_seasons(paths: Paths, cfg: dict, first_season: str) -> dict:
    """Every regular-season game (data/processed/games.parquet) from ``first_season`` on.
    A game that still fails after the retries is logged and skipped (rerun to retry it)."""
    store = RawStore(paths.raw)
    stats_cfg = cfg["data_sources"]["nba_stats"]
    games = pd.read_parquet(paths.processed / "games.parquet", columns=["season", "game_id"])
    games = games[games.season.map(season_start_year) >= season_start_year(first_season)].sort_values("game_id")
    done = new = failed = 0
    for season, gid in zip(games.season, games.game_id):
        try:
            rec = fetch_pbp(store, season, gid, stats_cfg)
        except RuntimeError as err:
            failed += 1
            log.warning("%s", err)
            continue
        if rec is None:
            done += 1
        else:
            new += 1
            if new % 200 == 0:
                log.info("pbp: %d new, %d already present, %d failed (last %s %s)", new, done, failed, season, gid)
    log.info("pbp finished: %d new, %d already present, %d failed", new, done, failed)
    return {"new": new, "present": done, "failed": failed}


def fetch_tracking(
    paths: Paths,
    cfg: dict,
    request: Callable[[str, str, int], tuple[str, str]] = _season_request,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Season totals of the tracking "Possessions" measures, players and teams."""
    store = RawStore(paths.raw)
    stats_cfg = cfg["data_sources"]["nba_stats"]
    timeout = int(stats_cfg["request_timeout_s"])
    seasons = [
        s
        for s in cfg["data_sources"]["seasons"]["historical"]
        if season_start_year(s) >= season_start_year(TRACKING_FIRST_SEASON)
    ]
    out = []
    for s in seasons:
        for ep in ("tracking_possessions_player", "tracking_possessions_team"):
            rec = _store_parquet(
                store,
                f"{ep}/{s}.parquet",
                functools.partial(request, ep, s, timeout),
                functools.partial(parse_season, ep),
                {"endpoint": "leaguedashptstats", "name": ep, "season": s},
                stats_cfg,
                sleep,
            )
            if rec:
                out.append(rec)
    return out


def _team_tracking_request(season: str, team_id: int, timeout: int) -> tuple[str, str]:
    from nba_api.stats.endpoints import leaguedashptstats

    ep = leaguedashptstats.LeagueDashPtStats(
        season=season,
        season_type_all_star="Regular Season",
        pt_measure_type="Possessions",
        player_or_team="Player",
        per_mode_simple="Totals",
        team_id_nullable=team_id,
        timeout=timeout,
    )
    return ep.nba_response.get_response(), ep.nba_response.get_url()


def _parse_team_tracking(team_id: int, text: str) -> pd.DataFrame:
    # TEAM_ID / TEAM_ABBREVIATION in the payload are the player's latest team; the stats are
    # for ``team_id`` only, recorded in FOR_TEAM_ID
    return parse_season("tracking_possessions_player", text).assign(FOR_TEAM_ID=int(team_id))


def fetch_tracking_by_team(
    paths: Paths,
    cfg: dict,
    request: Callable[[str, int, int], tuple[str, str]] = _team_tracking_request,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Player tracking "Possessions" totals per (season, team): one row per player and team."""
    store = RawStore(paths.raw)
    stats_cfg = cfg["data_sources"]["nba_stats"]
    timeout = int(stats_cfg["request_timeout_s"])
    games = pd.read_parquet(paths.processed / "games.parquet", columns=["season", "home_team_id"])
    out = []
    for s in sorted(games.season.unique(), key=season_start_year):
        if season_start_year(s) < season_start_year(TRACKING_FIRST_SEASON):
            continue
        for tid in sorted(games[games.season == s].home_team_id.astype(int).unique()):
            rec = _store_parquet(
                store,
                f"tracking_possessions_by_team/{s}/{tid}.parquet",
                functools.partial(request, s, int(tid), timeout),
                functools.partial(_parse_team_tracking, int(tid)),
                {
                    "endpoint": "leaguedashptstats",
                    "name": "tracking_possessions_by_team",
                    "season": s,
                    "team_id": int(tid),
                },
                stats_cfg,
                sleep,
            )
            if rec:
                out.append(rec)
    return out


def fetch_bio(
    paths: Paths,
    cfg: dict,
    request: Callable[[str, str, int], tuple[str, str]] = _season_request,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    store = RawStore(paths.raw)
    stats_cfg = cfg["data_sources"]["nba_stats"]
    timeout = int(stats_cfg["request_timeout_s"])
    out = []
    seasons = cfg["data_sources"]["seasons"]["historical"]
    jobs = [("player_bio", s, f"player_bio/{s}.parquet") for s in seasons]
    jobs.append(("player_index", seasons[-1], "player_index/all.parquet"))
    for s in seasons + [cfg["data_sources"]["seasons"]["current"]]:
        year = s[:4]  # draft year of that season's rookies
        jobs.append(("draft_combine", year, f"draft_combine/{year}.parquet"))
    for ep, season, relpath in jobs:
        rec = _store_parquet(
            store,
            relpath,
            functools.partial(request, ep, season, timeout),
            functools.partial(parse_season, ep),
            {"endpoint": DATASET[ep], "name": ep, "season": season},
            stats_cfg,
            sleep,
        )
        if rec:
            out.append(rec)
    return out
