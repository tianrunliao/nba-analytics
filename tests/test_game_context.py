"""Extra single-game features: motivation, style, garbage time, calibration, game-detail fetch."""

import json

import numpy as np
import pandas as pd
import pytest

from nba_sos.features import game_context as GC
from nba_sos.features import garbage_time as GT
from nba_sos.ingestion import game_detail as GD
from nba_sos.ingestion.raw_store import RawStore
from nba_sos.models.game_model_ext import isotonic


def _league(n_dates=4, seed=0):
    """30 teams (1-15 East, 16-30 West), 15 games per date, random results."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_dates):
        perm = rng.permutation(np.arange(1, 31))
        for i, (h, a) in enumerate(zip(perm[0::2], perm[1::2])):
            hs = int(rng.integers(90, 120))
            rows.append(
                {
                    "season": "2030-31",
                    "game_id": f"g{d}_{i}",
                    "game_date": pd.Timestamp("2030-11-01") + pd.Timedelta(int(d), unit="D"),
                    "home_team_id": int(h),
                    "away_team_id": int(a),
                    "home_score": hs,
                    "away_score": hs + int(rng.choice([-7, 5])),
                }
            )
    g = pd.DataFrame(rows)
    conf = {"2030-31": pd.Series(["East"] * 15 + ["West"] * 15, index=range(1, 31))}
    return g, conf


def test_motivation_uses_only_earlier_results():
    g, conf = _league()
    m = GC.motivation(g, conf)
    first = m[m.game_id.str.startswith("g0_")]
    assert (first.gb6 == 0).all() and (first.games_left == 4).all()  # nobody has played yet
    # changing the last day's results cannot change anything known before it
    g2 = g.copy()
    last = g2.game_id.str.startswith("g3_")
    g2.loc[last, "home_score"] = g2.loc[last, "away_score"] + 30
    m2 = GC.motivation(g2, conf)
    pd.testing.assert_frame_equal(
        m.sort_values(["game_id", "team_id"]).reset_index(drop=True),
        m2.sort_values(["game_id", "team_id"]).reset_index(drop=True),
    )


def test_motivation_games_behind_and_out_of_play_in():
    g, conf = _league(n_dates=4)
    m = GC.motivation(g, conf).merge(g[["game_id", "game_date"]], on="game_id")
    day = m[m.game_date == m.game_date.max()]
    # before the last day each team has 3 games: gb10 >= 0 exactly for teams at or below 10th
    assert ((day.conf_rank > 10) <= (day.gb10 >= 0)).all()
    # with one game left nobody 3+ games behind the 10th team can still catch it
    assert (day[day.gb10 > 1].out_playin == 1).all()


def test_style_is_season_to_date_before_the_game(monkeypatch):
    lg = pd.DataFrame(
        {
            "GAME_ID": ["0023000001", "0023000001", "0023000002", "0023000002"],
            "TEAM_ID": [1, 2, 1, 3],
            "GAME_DATE": ["2030-11-01", "2030-11-01", "2030-11-03", "2030-11-03"],
            "FGA": [80, 90, 85, 88],
            "FG3A": [40, 30, 20, 25],
            "FTA": [20, 18, 22, 30],
            "OREB": [10, 12, 8, 9],
            "DREB": [30, 35, 33, 31],
            "TOV": [12, 15, 10, 14],
        }
    )
    monkeypatch.setattr(GC.nba_stats, "load", lambda store, name, season: lg.copy())
    games = pd.DataFrame({"season": "2030-31", "game_id": ["0023000001", "0023000002"], "possessions": [100.0, 98.0]})
    s = GC.style(None, games).set_index(["game_id", "team_id"])
    assert np.isnan(s.loc[("0023000001", 1), "off_fg3a_rate"])  # first game: nothing before
    assert s.loc[("0023000002", 1), "off_fg3a_rate"] == pytest.approx(40 / 80)  # only game 1 counts
    assert s.loc[("0023000002", 1), "def_fg3a_rate"] == pytest.approx(30 / 90)
    assert s.loc[("0023000002", 1), "off_oreb_pct"] == pytest.approx(10 / (10 + 35))


def _pbp(rows):
    return pd.DataFrame(rows, columns=["period", "clock", "scoreHome", "scoreAway"])


def test_garbage_time_rule_and_clean_state():
    p = _pbp([(3, "PT00M00.00S", "80", "70"), (4, "PT10M00.00S", "100", "74"), (4, "PT00M00.00S", "110", "95")])
    s = GT.garbage_start(p, GT.RULES["medium"])
    assert s["garbage"] and s["margin"] == 26 and s["elapsed"] == pytest.approx(38.0)
    # 15 up with 5 minutes left is not garbage time under "medium" (18 needed), is under "loose"
    q = _pbp([(4, "PT05M00.00S", "100", "85"), (4, "PT00M00.00S", "104", "99")])
    assert not GT.garbage_start(q, GT.RULES["medium"])["garbage"]
    assert GT.garbage_start(q, GT.RULES["loose"])["garbage"]
    assert GT.garbage_start(q, GT.RULES["medium"])["margin"] == 5


def test_isotonic_is_monotone_and_matches_pooled_means():
    f = isotonic(np.array([1, 2, 3, 4, 5.0]), np.array([0, 1, 0, 1, 1.0]))
    v = f(np.array([1, 2.5, 4, 5.0]))
    np.testing.assert_allclose(v, [0.001, 0.5, 0.999, 0.999])
    assert np.all(np.diff(f(np.linspace(0, 6, 50))) >= 0)


def test_pbp_parse_and_resumable_store(tmp_path):
    text = json.dumps(
        {
            "game": {
                "gameId": "0021600001",
                "actions": [
                    {"actionNumber": 1, "period": 1, "clock": "PT12M00.00S", "scoreHome": "0", "scoreAway": "0"}
                ],
            }
        }
    )
    calls = []

    def request(gid, timeout):
        calls.append(gid)
        return text, "https://stats.nba.com/x"

    cfg = {"request_timeout_s": 5, "max_retries": 2, "retry_backoff_s": 0, "sleep_between_requests_s": 0}
    st = RawStore(tmp_path)
    rec = GD.fetch_pbp(st, "2016-17", "0021600001", cfg, request=request, sleep=lambda s: None)
    df = pd.read_parquet(st.path_for(rec["path"]))
    assert df.gameId.iloc[0] == "0021600001" and rec["rows"] == 1 and "raw_sha256" in rec
    assert GD.fetch_pbp(st, "2016-17", "0021600001", cfg, request=request, sleep=lambda s: None) is None
    assert calls == ["0021600001"]  # second call skipped


def test_prior_weight_tuning_prefers_the_truth():
    rng = np.random.default_rng(1)
    n = 4000
    truth = rng.normal(0, 2, n)
    m = rng.uniform(0, 1500, n)
    # prior noisy (sd 2), in-season value noisy with variance ~ 600 / minutes: best M0 ~ 600 / 4 = 150
    x = pd.DataFrame(
        {
            "season": "2015-16",
            "V_dev": truth + rng.normal(0, 2, n),
            "min_before": m,
            "vbox_before": truth + rng.normal(0, 1, n) * np.sqrt(600 / np.maximum(m, 1)),
            "vbox_after": truth + rng.normal(0, 0.5, n),
            "min_after": 1000.0,
        }
    )
    best, err = GC.tune_prior_minutes(x)
    assert best == 150.0 and err[150.0] < err["prior_only"]


def test_rookie_design_fills_missing_combine_with_training_means():
    r = pd.DataFrame(
        {
            "draft_number": [1, np.nan],
            "age": [19.0, 22.0],
            "c_height": [80.0, np.nan],
            "c_wingspan": [85.0, np.nan],
            "c_reach": [107.0, np.nan],
            "c_weight": [220.0, np.nan],
        }
    )
    X, fill = GC.rookie_design(r)
    assert X[1, GC.ROOKIE_FEATURES.index("log_pick")] == pytest.approx(np.log(61))  # undrafted
    assert X[1, GC.ROOKIE_FEATURES.index("height")] == 80.0 and X[1, GC.ROOKIE_FEATURES.index("no_combine")] == 1.0
    assert X[0, GC.ROOKIE_FEATURES.index("wingspan_gap")] == 5.0


def test_tracking_fetch_covers_tracking_seasons_for_players_and_teams(tmp_path):
    from nba_sos.config import Paths

    text = json.dumps(
        {
            "resultSets": [
                {"name": "LeagueDashPtStats", "headers": ["PLAYER_ID", "TIME_OF_POSS"], "rowSet": [[1, 300.5]]}
            ]
        }
    )
    calls = []

    def request(ep, season, timeout):
        calls.append((ep, season))
        return text, "https://stats.nba.com/x"

    cfg = {
        "data_sources": {
            "nba_stats": {
                "request_timeout_s": 5,
                "max_retries": 1,
                "retry_backoff_s": 0,
                "sleep_between_requests_s": 0,
            },
            "seasons": {"historical": ["2012-13", "2013-14", "2014-15"]},
        }
    }
    recs = GD.fetch_tracking(Paths(tmp_path), cfg, request=request, sleep=lambda s: None)
    assert {c[1] for c in calls} == {"2013-14", "2014-15"} and len(recs) == 4  # no tracking before 2013-14
    df = pd.read_parquet(tmp_path / "data" / "raw" / "tracking_possessions_player" / "2013-14.parquet")
    assert df.TIME_OF_POSS.iloc[0] == 300.5


def test_surprise_uses_only_earlier_games_of_the_season():
    t = pd.date_range("2030-11-01", periods=6, freq="D", tz="UTC")
    x = pd.DataFrame(
        {
            "season": "2030-31",
            "game_id": [f"g{i}" for i in range(6)],
            "tipoff_utc": t,
            "home_team_id": [1, 2, 1, 2, 1, 2],
            "away_team_id": [2, 1, 2, 1, 2, 1],
            "y": [10.0, -4.0, 6.0, 2.0, 8.0, -1.0],
            "dyn_diff": 0.0,
            "home_flag": 0.0,
        }
    )
    s = GC.surprise(x).set_index(["game_id", "team_id"])
    assert np.isnan(s.loc[("g0", 1), "surprise_mean"]) and s.loc[("g0", 1), "surprise_n"] == 0
    assert s.loc[("g2", 1), "surprise_mean"] == pytest.approx((10 + 4) / 2)  # team 1: +10, then +4 away
    x2 = x.copy()
    x2.loc[5, "y"] = 99.0
    s2 = GC.surprise(x2).set_index(["game_id", "team_id"])
    pd.testing.assert_frame_equal(s.drop(index="g5", level=0).sort_index(), s2.drop(index="g5", level=0).sort_index())


def test_creation_counts_only_games_before(monkeypatch, tmp_path):
    from nba_sos.config import Paths

    lg = pd.DataFrame(
        {
            "GAME_ID": ["0023000001"] * 3 + ["0023000002"] * 3,
            "GAME_DATE": ["2030-11-01"] * 3 + ["2030-11-03"] * 3,
            "TEAM_ID": 1,
            "PLAYER_ID": [10, 11, 12, 10, 11, 12],
            "MIN": 30.0,
            "FGA": [20, 10, 5, 99, 99, 99],
            "FTA": [0, 0, 0, 0, 0, 0],
        }
    )
    monkeypatch.setattr(GC.nba_stats, "load", lambda store, name, season: lg.copy())
    shots = pd.DataFrame(
        {"game_id": ["0023000001"] * 3, "team_id": 1, "player_id": [10, 11, 12], "fga": [20, 10, 5], "mid": [5, 4, 1]}
    )
    monkeypatch.setattr(GC, "_pbp_shots", lambda paths: shots)
    monkeypatch.setattr(
        GC, "_top_conc_prev", lambda paths: pd.DataFrame(columns=["season", "team_id", "top_conc_prev"])
    )
    games = pd.DataFrame({"season": "2030-31", "game_id": ["0023000001", "0023000002"]})
    c = GC.creation(Paths(tmp_path), games).set_index("game_id")
    assert np.isnan(c.loc["0023000001", "conc_to_date"])
    assert c.loc["0023000002", "conc_to_date"] == pytest.approx(30 / 35)  # game 1 only
    assert np.isnan(c.loc["0023000002", "role_mid_to_date"])  # no pbp for game 2 itself
