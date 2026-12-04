"""Extra pre-game features for the single-game model: motivation (standings position), tonight's
expected roster, and style matchups. Every value uses information from before the game's ET date
(results, participation) or before tip-off (the official report).

Motivation, per team-game, from the standings before that day (ties in win% share a rank;
tie-break rules ignored):
  games_left, frac_left      scheduled games still to play
  conf_rank                  rank by win% in the conference
  gb6, gb10                  games behind the 6th / 10th team of the conference
  cushion11                  games ahead of the 11th team
  out_playin                 cannot reach the current 10th team's wins even winning out
  clinched6                  more wins than any team ranked 7th or lower can reach
  lottery_rank, gb_bottom3   league rank from the bottom by win%; games ahead of the 3rd worst

Tonight's roster, per team-game, over the roster players of models/availability.py's frame:
  q   P(plays tonight): official report status when the team's snapshot is usable
      (sos.availability.report_miss_table), else the return hazards h(n) for a player who missed
      the last n games, else 1 - pi(1)
  f   expected minutes / 48;  V previous-season player value (LPM, shrunk)
  pm  this season's on-court plus-minus per 48 before the game, shrunk by minutes (PM_SHRINK)
  roster_exp = sum q f V,  roster_full = sum f V,  roster_pm = sum q f pm
  guard / wing / big value: sum q f V by listed position (G / F / C, PlayerIndex)
  height: expected-minutes-weighted height (inches, LeagueDashPlayerBioStats of that season)
  continuity: share of expected minutes from players who played for the team last season;
  new_value = sum q f V over players who did not
  roster_dev / guard_dev / wing_dev / big_dev: the same sums with the development-adjusted value
      V_dev = V + (mean change at the player's age), and for rookies drafted that summer the mean
      rookie-season value of their draft range (both from seasons <= TABLE_LAST_SEASON)

Style, per team-game, season to date (before the game): own offence fg3a_rate, fta_rate,
oreb_pct, tov_rate, pace, and the same allowed to opponents. Tables for q (report mapping,
hazards, pi) come from seasons up to TABLE_LAST_SEASON only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Paths, season_start_year
from ..ingestion import nba_stats
from ..ingestion.raw_store import RawStore
from ..sos import availability as AV

TABLE_LAST_SEASON = "2023-24"  # q tables (hazards, report mapping) from seasons <= this one
PM_SHRINK = 300.0  # minutes of shrinkage for this season's plus-minus per 48


def _prev(season: str) -> str:
    y = season_start_year(season)
    return f"{y - 1}-{str(y)[-2:]}"


# ------------------------------------------------------------------ motivation
def motivation(games: pd.DataFrame, conference: dict[str, pd.Series]) -> pd.DataFrame:
    """game_id, team_id and the motivation columns (see module docstring)."""
    out = []
    for season, g in games.groupby("season"):
        conf = conference[season]
        g = g.assign(date=pd.to_datetime(g.game_date))
        long = pd.concat(
            [
                pd.DataFrame(
                    {
                        "game_id": g.game_id,
                        "date": g.date,
                        "team_id": g.home_team_id.astype(int),
                        "w": (g.home_score > g.away_score).astype(int),
                    }
                ),
                pd.DataFrame(
                    {
                        "game_id": g.game_id,
                        "date": g.date,
                        "team_id": g.away_team_id.astype(int),
                        "w": (g.away_score > g.home_score).astype(int),
                    }
                ),
            ]
        )
        total = long.groupby("team_id").size()
        teams = sorted(total.index)
        dates = sorted(long.date.unique())
        daily = long.groupby(["date", "team_id"]).w.agg(["sum", "size"]).unstack("team_id").fillna(0)
        W = daily["sum"].reindex(index=dates, columns=teams).fillna(0).cumsum().shift(1).fillna(0)
        G = daily["size"].reindex(index=dates, columns=teams).fillna(0).cumsum().shift(1).fillna(0)
        rows = []
        for d in dates:
            w, gp = W.loc[d].to_numpy(float), G.loc[d].to_numpy(float)
            l_ = gp - w
            left = total.reindex(teams).to_numpy(float) - gp
            wp = np.where(gp > 0, w / np.maximum(gp, 1), 0.5)
            df = pd.DataFrame(
                {"team_id": teams, "w": w, "l": l_, "left": left, "wp": wp, "conf": conf.reindex(teams).to_numpy()}
            )
            df["lottery_rank"] = df.wp.rank(method="average")
            bottom3 = df.sort_values("wp").iloc[2]
            df["gb_bottom3"] = ((df.w - bottom3.w) + (bottom3.l - df.l)) / 2
            for _conf, x in df.groupby("conf"):
                order = x.sort_values("wp", ascending=False)
                ranks = x.wp.rank(ascending=False, method="average")
                df.loc[x.index, "conf_rank"] = ranks
                for k, col in ((6, "gb6"), (10, "gb10")):
                    ref = order.iloc[k - 1]
                    df.loc[x.index, col] = ((ref.w - x.w) + (x.l - ref.l)) / 2
                r11 = order.iloc[10] if len(order) > 10 else order.iloc[-1]
                df.loc[x.index, "cushion11"] = ((x.w - r11.w) + (r11.l - x.l)) / 2
                df.loc[x.index, "out_playin"] = (x.w + x.left < order.iloc[9].w).astype(float)
                best_below6 = (order.iloc[6:].w + order.iloc[6:].left).max()
                df.loc[x.index, "clinched6"] = (x.w > best_below6).astype(float)
            df["date"] = d
            rows.append(df)
        st = pd.concat(rows, ignore_index=True)
        st["games_left"] = st.left
        st["frac_left"] = st.left / (st.left + st.w + st.l)
        m = long.merge(st, on=["date", "team_id"], how="left")
        out.append(
            m[
                [
                    "game_id",
                    "team_id",
                    "games_left",
                    "frac_left",
                    "conf_rank",
                    "gb6",
                    "gb10",
                    "cushion11",
                    "out_playin",
                    "clinched6",
                    "lottery_rank",
                    "gb_bottom3",
                ]
            ]
        )
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ tonight's roster
def _positions(paths: Paths) -> pd.Series:
    idx = pd.read_parquet(paths.raw / "player_index" / "all.parquet")
    pos = idx.set_index(idx.PERSON_ID.astype(int)).POSITION.fillna("").astype(str)

    def group(p: str) -> str:
        if p.startswith("G"):
            return "guard"
        if p.startswith("C") or p == "F-C":
            return "big"
        return "wing" if p else "unknown"

    return pos.map(group)


def _bio(paths: Paths) -> pd.DataFrame:
    """season, player_id, height (inches), age, draft_year, draft_number (LeagueDashPlayerBioStats)."""
    rows = []
    for f in sorted((paths.raw / "player_bio").glob("*.parquet")):
        b = pd.read_parquet(f)
        rows.append(
            pd.DataFrame(
                {
                    "season": f.stem,
                    "player_id": b.PLAYER_ID.astype(int),
                    "height": pd.to_numeric(b.PLAYER_HEIGHT_INCHES, errors="coerce"),
                    "age": pd.to_numeric(b.AGE, errors="coerce"),
                    "draft_year": pd.to_numeric(b.DRAFT_YEAR, errors="coerce"),
                    "draft_number": pd.to_numeric(b.DRAFT_NUMBER, errors="coerce"),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).drop_duplicates(["season", "player_id"])


DRAFT_BUCKETS = [0, 5, 14, 30, 60]
DRAFT_LABELS = ["1-5", "6-14", "15-30", "31-60"]
AGE_RANGE = (20, 38)


def _draft_bucket(n: pd.Series) -> pd.Series:
    return pd.cut(n, DRAFT_BUCKETS, labels=DRAFT_LABELS).astype(str).replace("nan", "undrafted")


def value_adjustments(paths: Paths, bio: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(age -> mean change in player value from last season, draft bucket -> mean rookie-season
    value), minutes-weighted, from seasons <= TABLE_LAST_SEASON only. Ages outside AGE_RANGE
    take the nearest end."""
    pv = pd.read_parquet(paths.processed / "player_values.parquet")[["season", "player_id", "lpm", "min_total"]]
    pv = pv[pv.season.map(season_start_year) <= season_start_year(TABLE_LAST_SEASON)]
    prev = pv.assign(season=pv.season.map(lambda s: f"{season_start_year(s) + 1}-{str(season_start_year(s) + 2)[-2:]}"))
    d = pv.merge(prev, on=["season", "player_id"], suffixes=("", "_prev")).merge(bio, on=["season", "player_id"])
    d["age_i"] = d.age.round().clip(*AGE_RANGE)
    d["w"] = np.minimum(d.min_total, d.min_total_prev)
    aging = d.groupby("age_i").apply(lambda g: np.average(g.lpm - g.lpm_prev, weights=g.w), include_groups=False)
    r = pv.merge(bio, on=["season", "player_id"])
    r = r[r.draft_year == r.season.map(season_start_year)]
    rookie = r.groupby(_draft_bucket(r.draft_number)).apply(
        lambda g: np.average(g.lpm, weights=g.min_total), include_groups=False
    )
    return aging, rookie


def roster(paths: Paths, pgf: pd.DataFrame, player_games: pd.DataFrame) -> pd.DataFrame:
    """game_id, team_id and the tonight's-roster columns (see module docstring)."""
    r = lambda n: pd.read_parquet(paths.processed / f"{n}.parquet")  # noqa: E731
    avail, ts = r("player_availability"), r("injury_team_status")
    last = season_start_year(TABLE_LAST_SEASON)
    pt = pgf[pgf.season.map(season_start_year) <= last]
    h, pi = AV.hazards(pt), AV.new_injury_curve(pt)
    table = AV.report_miss_table(pt[pt.season.isin(avail.season.unique())], avail, ts)

    x = pgf[["season", "game_id", "game_date", "player_id", "team_id", "streak_before", "V", "v_prev", "exp_mp"]].copy()
    x["player_id"], x["team_id"] = x.player_id.astype(int), x.team_id.astype(int)
    # official report status for this team-game, when its snapshot is usable
    a = avail[avail.player_id.notna()][["game_id", "player_id", "injury_status"]].drop_duplicates(
        ["game_id", "player_id"]
    )
    a["player_id"] = a.player_id.astype(int)
    x = x.merge(a, on=["game_id", "player_id"], how="left")
    u = ts[["game_id", "team_id", "snapshot_usable"]].assign(team_id=lambda d: d.team_id.astype(int))
    x = x.merge(u, on=["game_id", "team_id"], how="left")
    usable = x.snapshot_usable.astype("boolean").fillna(False).astype(bool)
    status = x.injury_status.where(x.injury_status.notna(), "not_listed").where(usable)
    q_rep = 1 - status.map(table)
    n = x.streak_before.fillna(0).astype(int).clip(upper=AV.N_MAX)
    q_haz = np.where(n > 0, h[n.to_numpy()], 1 - pi[1])
    x["q"] = q_rep.fillna(pd.Series(q_haz, index=x.index)).astype(float)
    x["f"] = x.exp_mp.astype(float).fillna(0.0) / 48.0
    x["V"] = x.V.astype(float).fillna(0.0)

    # this season's plus-minus per 48 before the game (shrunk)
    pg = player_games[["game_id", "player_id", "minutes", "plus_minus"]].assign(
        player_id=lambda d: d.player_id.astype(int)
    )
    x = x.merge(pg, on=["game_id", "player_id"], how="left")
    x[["minutes", "plus_minus"]] = x[["minutes", "plus_minus"]].astype(float).fillna(0.0)
    x = x.sort_values(["season", "player_id", "game_date", "game_id"])
    grp = x.groupby(["season", "player_id"], sort=False)
    cm = grp.minutes.cumsum() - x.minutes
    cp = grp.plus_minus.cumsum() - x.plus_minus
    x["pm"] = cp / (cm + PM_SHRINK) * 48

    # continuity: played for this team last season
    prev = player_games[player_games.minutes > 0][["season", "player_id", "team_id"]].drop_duplicates()
    prev = prev.assign(
        season=prev.season.map(lambda s: f"{season_start_year(s) + 1}-{str(season_start_year(s) + 2)[-2:]}"),
        player_id=prev.player_id.astype(int),
        team_id=prev.team_id.astype(int),
        returning=1.0,
    )
    x = x.merge(prev, on=["season", "player_id", "team_id"], how="left")
    x["returning"] = x.returning.fillna(0.0)
    x["pos"] = x.player_id.map(_positions(paths)).fillna("unknown")
    bio = _bio(paths)
    x = x.merge(bio, on=["season", "player_id"], how="left")
    # value with expected development: last season's value + the age curve; rookies drafted that
    # summer get the mean rookie value of their draft range; other players without one stay 0
    aging, _ = value_adjustments(paths, bio)
    rk = rookie_model(paths, bio)
    has_prev = x.v_prev.notna()
    is_rookie = ~has_prev & (x.draft_year == x.season.map(season_start_year))
    age_i = x.age.round().clip(*AGE_RANGE)
    rookie_rows = x[is_rookie].merge(_combine(paths), on=["draft_year", "player_id"], how="left")
    rookie_pred = pd.Series(rk["predict"](rk["model"], rookie_rows), index=x.index[is_rookie])
    x["V_dev"] = np.where(has_prev, x.V + age_i.map(aging).fillna(0.0), rookie_pred.reindex(x.index).fillna(0.0))

    # in-season update: this season's box value before the game, weighted by minutes against V_dev
    games = pd.read_parquet(paths.processed / "games.parquet")
    ib = inseason_box(paths, games[games.season.isin(x.season.unique())], fit_box_map(paths, games))
    dev = x.drop_duplicates(["season", "player_id"])[["season", "player_id", "V_dev"]]
    m0, _ = tune_prior_minutes(ib.merge(dev, on=["season", "player_id"]))
    gd = games[["game_id", "game_date"]]
    ib = ib.merge(gd, on="game_id").assign(game_date=lambda d: pd.to_datetime(d.game_date)).sort_values("game_date")
    x["game_date"] = pd.to_datetime(x.game_date)
    x = x.sort_values("game_date")
    # the player's first game on or after this date carries the sums of his games before it
    x = pd.merge_asof(
        x,
        ib[["game_date", "season", "player_id", "min_before", "vbox_before"]],
        on="game_date",
        by=["season", "player_id"],
        direction="forward",
    )
    m = x.min_before.fillna(0.0)
    x["V_post"] = (x.V_dev * m0 + x.vbox_before.fillna(0.0) * m) / (m0 + m)

    w = x.q * x.f
    x = x.assign(
        e_v=w * x.V,
        full_v=x.f * x.V,
        e_pm=w * x.pm,
        w=w,
        w_ret=w * x.returning,
        e_new=w * x.V * (1 - x.returning),
        e_guard=w * x.V * (x.pos == "guard"),
        e_wing=w * x.V * (x.pos == "wing"),
        e_big=w * x.V * (x.pos == "big"),
        e_dev=w * x.V_dev,
        e_guard_dev=w * x.V_dev * (x.pos == "guard"),
        e_wing_dev=w * x.V_dev * (x.pos == "wing"),
        e_big_dev=w * x.V_dev * (x.pos == "big"),
        e_post=w * x.V_post,
        e_guard_post=w * x.V_post * (x.pos == "guard"),
        e_wing_post=w * x.V_post * (x.pos == "wing"),
        e_big_post=w * x.V_post * (x.pos == "big"),
        w_h=w * x.height.fillna(0.0),
        w_hok=w * x.height.notna(),
    )
    t = x.groupby(["game_id", "team_id"])[
        [
            "e_v",
            "full_v",
            "e_pm",
            "w",
            "w_ret",
            "e_new",
            "e_guard",
            "e_wing",
            "e_big",
            "w_h",
            "w_hok",
            "e_dev",
            "e_guard_dev",
            "e_wing_dev",
            "e_big_dev",
            "e_post",
            "e_guard_post",
            "e_wing_post",
            "e_big_post",
        ]
    ].sum()
    out = pd.DataFrame(
        {
            "roster_exp": t.e_v,
            "roster_full": t.full_v,
            "roster_missing": t.full_v - t.e_v,
            "roster_pm": t.e_pm,
            "exp_minutes": t.w,
            "continuity": t.w_ret / t.w.replace(0, np.nan),
            "new_value": t.e_new,
            "guard_value": t.e_guard,
            "wing_value": t.e_wing,
            "big_value": t.e_big,
            "height": t.w_h / t.w_hok.replace(0, np.nan),
            "roster_dev": t.e_dev,
            "guard_dev": t.e_guard_dev,
            "wing_dev": t.e_wing_dev,
            "big_dev": t.e_big_dev,
            "roster_post": t.e_post,
            "guard_post": t.e_guard_post,
            "wing_post": t.e_wing_post,
            "big_post": t.e_big_post,
        }
    ).reset_index()
    return out


# ------------------------------------------------------------------ style
STYLE = ["fg3a_rate", "fta_rate", "oreb_pct", "tov_rate", "pace"]


def style(store: RawStore, games: pd.DataFrame) -> pd.DataFrame:
    """game_id, team_id, own style (off_*) and style allowed (def_*), season to date."""
    out = []
    for season in sorted(games.season.unique()):
        lg = nba_stats.load(store, "league_game_log", season)
        lg["GAME_ID"] = lg.GAME_ID.astype(str).str.zfill(10)
        lg = lg[lg.GAME_ID.isin(set(games[games.season == season].game_id))]
        cols = ["FGA", "FG3A", "FTA", "OREB", "DREB", "TOV"]
        b = lg[["GAME_ID", "TEAM_ID", "GAME_DATE"] + cols].copy()
        b[cols] = b[cols].astype(float)
        opp = b[["GAME_ID", "TEAM_ID"] + cols].rename(columns={c: f"o_{c}" for c in cols} | {"TEAM_ID": "OPP_ID"})
        m = b.merge(opp, on="GAME_ID")
        m = m[m.TEAM_ID != m.OPP_ID]
        poss = games.set_index("game_id").possessions.astype(float)
        m["poss"] = m.GAME_ID.map(poss)
        m = m.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"])
        g = m.groupby("TEAM_ID", sort=False)
        sums = {c: g[c].cumsum() - m[c] for c in cols + [f"o_{c}" for c in cols] + ["poss"]}
        n = g.cumcount()
        s = pd.DataFrame(sums)
        res = pd.DataFrame({"game_id": m.GAME_ID, "team_id": m.TEAM_ID.astype(int)})
        res["off_fg3a_rate"] = s.FG3A / s.FGA
        res["off_fta_rate"] = s.FTA / s.FGA
        res["off_oreb_pct"] = s.OREB / (s.OREB + s.o_DREB)
        res["off_tov_rate"] = s.TOV / s.poss
        res["off_pace"] = s.poss / n.replace(0, np.nan)
        res["def_fg3a_rate"] = s.o_FG3A / s.o_FGA
        res["def_fta_rate"] = s.o_FTA / s.o_FGA
        res["def_oreb_pct"] = s.o_OREB / (s.o_OREB + s.DREB)
        res["def_tov_rate"] = s.o_TOV / s.poss
        res["def_pace"] = res.off_pace
        out.append(res.replace([np.inf, -np.inf], np.nan))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ rookie prior
ROOKIE_FEATURES = ["log_pick", "age", "height", "wingspan_gap", "reach", "weight", "no_combine"]


def _combine(paths: Paths) -> pd.DataFrame:
    rows = []
    for f in sorted((paths.raw / "draft_combine").glob("*.parquet")):
        c = pd.read_parquet(f)
        if c.empty:
            continue
        rows.append(
            pd.DataFrame(
                {
                    "draft_year": int(f.stem),
                    "player_id": pd.to_numeric(c.PLAYER_ID, errors="coerce"),
                    "c_height": pd.to_numeric(c.HEIGHT_WO_SHOES, errors="coerce"),
                    "c_wingspan": pd.to_numeric(c.WINGSPAN, errors="coerce"),
                    "c_reach": pd.to_numeric(c.STANDING_REACH, errors="coerce"),
                    "c_weight": pd.to_numeric(c.WEIGHT, errors="coerce"),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).dropna(subset=["player_id"]).drop_duplicates("player_id")


def rookie_design(r: pd.DataFrame, fill: dict | None = None) -> tuple[np.ndarray, dict]:
    """Rookie features: log draft pick (undrafted = 61), age, combine height, wingspan minus height,
    standing reach, weight; missing combine values take the training means plus an indicator."""
    d = pd.DataFrame(index=r.index)
    d["log_pick"] = np.log(r.draft_number.fillna(61).clip(1, 61))
    d["age"] = r.age
    d["height"] = r.c_height
    d["wingspan_gap"] = r.c_wingspan - r.c_height
    d["reach"] = r.c_reach
    d["weight"] = r.c_weight
    d["no_combine"] = r.c_height.isna().astype(float)
    fill = fill or {c: float(d[c].mean()) for c in ROOKIE_FEATURES}
    d = d.fillna(fill)
    return np.column_stack([d[c].to_numpy(float) for c in ROOKIE_FEATURES] + [np.ones(len(d))]), fill


def rookie_model(paths: Paths, bio: pd.DataFrame, alpha: float = 50.0, k: int = 5) -> dict:
    """Ridge regression of rookie-season value (LPM) on pre-draft information, minutes-weighted,
    on rookies whose rookie season is <= TABLE_LAST_SEASON. Season-grouped k-fold reports the
    out-of-fold error against the draft-range mean (value_adjustments' old rookie rule)."""
    from ..evaluation.metrics import season_folds

    pv = pd.read_parquet(paths.processed / "player_values.parquet")[["season", "player_id", "lpm", "min_total"]]
    r = pv.merge(bio, on=["season", "player_id"])
    r = r[
        (r.draft_year == r.season.map(season_start_year))
        & (r.season.map(season_start_year) <= season_start_year(TABLE_LAST_SEASON))
    ]
    r = r.merge(_combine(paths), on=["draft_year", "player_id"], how="left").reset_index(drop=True)
    w = r.min_total.to_numpy(float)
    y = r.lpm.to_numpy(float)

    def fit(idx):
        X, fill = rookie_design(r.loc[idx])
        mu, sd = X[:, :-1].mean(0), X[:, :-1].std(0) + 1e-9
        Z = np.column_stack([(X[:, :-1] - mu) / sd, X[:, -1]])
        P = np.diag([alpha] * (Z.shape[1] - 1) + [0.0])
        Wt = w[idx]
        b = np.linalg.solve(Z.T @ (Z * Wt[:, None]) + P, Z.T @ (Wt * y[idx]))
        return {"b": b, "mu": mu, "sd": sd, "fill": fill}

    def predict(m, rows):
        X, _ = rookie_design(rows, m["fill"])
        return np.column_stack([(X[:, :-1] - m["mu"]) / m["sd"], X[:, -1]]) @ m["b"]

    err_m, err_b = np.zeros(len(r)), np.zeros(len(r))
    buckets = _draft_bucket(r.draft_number)
    for tr, va in season_folds(sorted(r.season.unique()), k):
        itr, iva = r.index[r.season.isin(tr)], r.index[r.season.isin(va)]
        m = fit(itr)
        err_m[iva] = y[iva] - predict(m, r.loc[iva])
        means = pd.Series(y[itr], index=itr).groupby(buckets[itr]).apply(lambda s: np.average(s, weights=w[s.index]))
        err_b[iva] = y[iva] - buckets[iva].map(means).to_numpy(float)
    model = fit(r.index)
    return {
        "model": model,
        "predict": predict,
        "n": int(len(r)),
        "oof_mse": float(np.average(err_m**2, weights=w)),
        "oof_mse_draft_range": float(np.average(err_b**2, weights=w)),
    }


# ------------------------------------------------------------------ in-season player value
BOX_COUNTS = ["PTS", "FGM", "FGA", "FG3A", "FTM", "FTA", "AST", "TOV", "OREB", "DREB", "STL", "BLK", "PF"]
GL_FEATURES = [
    "pts_100",
    "fg3a_100",
    "fta_100",
    "ast_100",
    "tov_100",
    "oreb_100",
    "dreb_100",
    "stl_100",
    "blk_100",
    "pf_100",
    "ts",
    "usg",
    "pie",
]
PRIOR_MINUTES = (150.0, 300.0, 600.0, 1200.0, 2400.0)  # candidate prior weights, in minutes
MAP_MIN_MINUTES = 300.0


def _gl_features(s: pd.DataFrame) -> pd.DataFrame:
    """Game-log features of summed stats: per 100 own possessions, TS%, usage share and PIE share
    of the team's PIE numerator (the game-log PIE differs from the official one, so the map below is
    fit on these game-log versions)."""
    d = pd.DataFrame(
        {
            f"{c.lower()}_100": s[c] / s.poss * 100
            for c in ["PTS", "FG3A", "FTA", "AST", "TOV", "OREB", "DREB", "STL", "BLK", "PF"]
        }
    )
    d["ts"] = s.PTS / (2 * (s.FGA + 0.44 * s.FTA)).replace(0, np.nan)
    d["usg"] = (s.FGA + 0.44 * s.FTA + s.TOV) / s.poss
    d["pie"] = s.pie_num / s.pie_team.replace(0, np.nan)
    return d.replace([np.inf, -np.inf], np.nan)


def _season_logs(store: RawStore, season: str, games: pd.DataFrame) -> pd.DataFrame:
    poss = games.set_index("game_id").possessions.astype(float)
    lg = nba_stats.load(store, "player_game_logs", season)
    lg["GAME_ID"] = lg.GAME_ID.astype(str).str.zfill(10)
    lg = lg[lg.GAME_ID.isin(set(games[games.season == season].game_id)) & (lg.MIN.astype(float) > 0)].copy()
    for c in BOX_COUNTS + ["MIN"]:
        lg[c] = lg[c].astype(float)
    team_min = lg.groupby(["GAME_ID", "TEAM_ID"]).MIN.transform("sum")
    lg["poss"] = lg.GAME_ID.map(poss) * lg.MIN / (team_min / 5)
    lg["pie_num"] = (
        lg.PTS
        + lg.FGM
        + lg.FTM
        - lg.FGA
        - lg.FTA
        + lg.DREB
        + lg.OREB / 2
        + lg.AST
        + lg.STL
        + lg.BLK / 2
        - lg.PF
        - lg.TOV
    )
    lg["pie_team"] = lg.groupby(["GAME_ID", "TEAM_ID"]).pie_num.transform("sum")
    return lg


def _norms(f: pd.DataFrame, w: pd.Series) -> tuple[pd.Series, pd.Series]:
    ok = w >= MAP_MIN_MINUTES
    mu = pd.Series({c: np.average(f[c][ok].fillna(f[c][ok].mean()), weights=w[ok]) for c in GL_FEATURES})
    sd = pd.Series({c: np.sqrt(np.average((f[c][ok].fillna(mu[c]) - mu[c]) ** 2, weights=w[ok])) for c in GL_FEATURES})
    return mu, sd


def fit_box_map(paths: Paths, games: pd.DataFrame, alpha: float = 10.0) -> dict:
    """Ridge map from season-standardised game-log features to the official player value (LPM),
    minutes-weighted, players with >= MAP_MIN_MINUTES, seasons <= TABLE_LAST_SEASON. Features are
    standardised with the norms of the same season here and of the previous season when used."""
    store = RawStore(paths.raw)
    pv = pd.read_parquet(paths.processed / "player_values.parquet").set_index(["season", "player_id"]).lpm
    Xs, ys, ws, norms = [], [], [], {}
    for s in sorted(games.season.unique(), key=season_start_year):
        lg = _season_logs(store, s, games)
        S = lg.groupby("PLAYER_ID")[BOX_COUNTS + ["MIN", "poss", "pie_num", "pie_team"]].sum()
        f = _gl_features(S)
        mu, sd = _norms(f, S.MIN)
        norms[s] = (mu, sd)
        if season_start_year(s) > season_start_year(TABLE_LAST_SEASON):
            continue
        ok = S.MIN >= MAP_MIN_MINUTES
        keys = [(s, int(p_)) for p_ in S.index[ok]]
        y = pv.reindex(keys).to_numpy(float)
        z = ((f[ok] - mu) / sd).fillna(0.0).to_numpy(float)
        good = ~np.isnan(y)
        Xs.append(z[good])
        ys.append(y[good])
        ws.append(S.MIN[ok].to_numpy(float)[good])
    X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    X1 = np.column_stack([X, np.ones(len(X))])
    P = np.diag([alpha] * X.shape[1] + [0.0])
    b = np.linalg.solve(X1.T @ (X1 * w[:, None]) + P, X1.T @ (w * y))
    pred = X1 @ b
    r2 = 1 - np.average((y - pred) ** 2, weights=w) / np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    return {"b": b, "norms": norms, "r2_weighted": float(r2), "n": int(len(y))}


def inseason_box(paths: Paths, games: pd.DataFrame, box_map: dict) -> pd.DataFrame:
    """Per (season, game_id, player_id): minutes and mapped box value of this season's games
    before this one (min_before, vbox_before), and of the games after it (min_after, vbox_after;
    for tuning the prior weight only, never a feature). Norms: the previous season's."""
    store = RawStore(paths.raw)
    b = box_map["b"]
    out = []
    for s in sorted(games.season.unique(), key=season_start_year):
        prev = _prev(s)
        if prev not in box_map["norms"]:
            continue
        mu, sd = box_map["norms"][prev]
        lg = _season_logs(store, s, games).sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"])
        g = lg.groupby("PLAYER_ID", sort=False)
        cols = BOX_COUNTS + ["MIN", "poss", "pie_num", "pie_team"]
        before = pd.DataFrame({c: g[c].cumsum() - lg[c] for c in cols})
        after = pd.DataFrame({c: g[c].transform("sum") - g[c].cumsum() for c in cols})

        def value(sums, mu=mu, sd=sd):
            z = ((_gl_features(sums) - mu) / sd).fillna(0.0).to_numpy(float)
            return np.where(sums.poss > 0, z @ b[:-1] + b[-1], 0.0)

        out.append(
            pd.DataFrame(
                {
                    "season": s,
                    "game_id": lg.GAME_ID.to_numpy(),
                    "player_id": lg.PLAYER_ID.astype(int).to_numpy(),
                    "min_before": before.MIN.to_numpy(),
                    "vbox_before": value(before),
                    "min_after": after.MIN.to_numpy(),
                    "vbox_after": value(after),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def tune_prior_minutes(x: pd.DataFrame) -> tuple[float, dict]:
    """Prior weight M0 of V_post = (V_dev M0 + vbox_before m) / (M0 + m): the candidate with the
    smallest minutes-weighted squared error against the rest-of-season box value, on seasons
    <= TABLE_LAST_SEASON (x: rows with V_dev, vbox_before, min_before, vbox_after, min_after)."""
    t = x[(x.season.map(season_start_year) <= season_start_year(TABLE_LAST_SEASON)) & (x.min_after >= 200)]
    err: dict[float | str, float] = {}
    for m0 in PRIOR_MINUTES:
        post = (t.V_dev * m0 + t.vbox_before * t.min_before) / (m0 + t.min_before)
        err[m0] = float(np.average((t.vbox_after - post) ** 2, weights=t.min_after))
    err["prior_only"] = float(np.average((t.vbox_after - t.V_dev) ** 2, weights=t.min_after))
    best = min(PRIOR_MINUTES, key=lambda m: err[m])
    return best, err


# ------------------------------------------------------------------ creation and surprise
CREATION = ["conc_to_date", "role_mid_to_date", "top_conc_prev"]
SURPRISE = ["surprise_mean", "surprise_ewm", "surprise_n"]
SURPRISE_HALFLIFE = 10  # games


def _pbp_shots(paths: Paths) -> pd.DataFrame:
    """Per (game_id, team_id, player_id): field-goal attempts and midrange attempts (two-pointers
    from 10 feet or more), from play-by-play."""
    rows = []
    for f in sorted((paths.raw / "pbp").glob("*/*.parquet")):
        s = pd.read_parquet(f, columns=["personId", "teamId", "shotDistance", "shotValue", "isFieldGoal"])
        s = s[s.isFieldGoal == 1]
        mid = (s.shotValue == 2) & (pd.to_numeric(s.shotDistance, errors="coerce") >= 10)
        g = s.assign(mid=mid.astype(int), fga=1).groupby(["teamId", "personId"])[["fga", "mid"]].sum().reset_index()
        rows.append(g.assign(game_id=f.stem))
    out = pd.concat(rows, ignore_index=True)
    return out.rename(columns={"teamId": "team_id", "personId": "player_id"}).astype({"team_id": int, "player_id": int})


def _top_conc_prev(paths: Paths) -> pd.DataFrame:
    """season, team_id, top-2 share of the team's time of possession in the previous season."""
    rows = []
    for d in sorted((paths.raw / "tracking_possessions_by_team").glob("*")):
        for f in d.glob("*.parquet"):
            t = pd.read_parquet(f)
            top = pd.to_numeric(t.TIME_OF_POSS, errors="coerce").fillna(0.0)
            if top.sum() > 0:
                rows.append(
                    {"season": d.name, "team_id": int(f.stem), "share": float(top.nlargest(2).sum() / top.sum())}
                )
    p = pd.DataFrame(rows)
    nxt = p.season.map(lambda s: f"{season_start_year(s) + 1}-{str(season_start_year(s) + 2)[-2:]}")
    return p.assign(season=nxt).rename(columns={"share": "top_conc_prev"})


def creation(paths: Paths, games: pd.DataFrame) -> pd.DataFrame:
    """game_id, team_id and, before each game: top-2 share of this season's shot usage
    (FGA + 0.44 FTA), the other players' midrange share of field-goal attempts (play-by-play
    seasons only), and last season's top-2 time-of-possession share."""
    store = RawStore(paths.raw)
    shots = _pbp_shots(paths).set_index(["game_id", "team_id", "player_id"])
    out = []
    for season in sorted(games.season.unique(), key=season_start_year):
        lg = nba_stats.load(store, "player_game_logs", season)
        lg["GAME_ID"] = lg.GAME_ID.astype(str).str.zfill(10)
        lg = lg[lg.GAME_ID.isin(set(games[games.season == season].game_id)) & (lg.MIN.astype(float) > 0)].copy()
        lg["u"] = lg.FGA.astype(float) + 0.44 * lg.FTA.astype(float)
        for tid, g in lg.groupby("TEAM_ID"):
            use: dict[int, float] = {}
            fga: dict[int, float] = {}
            mid: dict[int, float] = {}
            for (_, gid), gg in g.sort_values(["GAME_DATE", "GAME_ID"]).groupby(["GAME_DATE", "GAME_ID"], sort=True):
                tot = sum(use.values())
                row = {"game_id": gid, "team_id": int(tid), "conc_to_date": np.nan, "role_mid_to_date": np.nan}
                if tot > 0:
                    top2 = sorted(use, key=lambda p_: use[p_], reverse=True)[:2]
                    row["conc_to_date"] = sum(use[p] for p in top2) / tot
                    rf = sum(v for p, v in fga.items() if p not in top2)
                    if rf > 0:
                        row["role_mid_to_date"] = sum(v for p, v in mid.items() if p not in top2) / rf
                out.append(row)
                for pid, u in zip(gg.PLAYER_ID.astype(int), gg.u):
                    use[pid] = use.get(pid, 0.0) + float(u)
                    key = (gid, int(tid), pid)
                    if key in shots.index:
                        fga[pid] = fga.get(pid, 0.0) + float(shots.at[key, "fga"])
                        mid[pid] = mid.get(pid, 0.0) + float(shots.at[key, "mid"])
    c = pd.DataFrame(out)
    has_pbp = c.game_id.isin(set(shots.index.get_level_values(0)))
    c.loc[~has_pbp, "role_mid_to_date"] = np.nan
    season = games.set_index("game_id").season
    c["season"] = c.game_id.map(season)
    c = c.merge(_top_conc_prev(paths), on=["season", "team_id"], how="left")
    return c[["game_id", "team_id"] + CREATION]


def surprise(x: pd.DataFrame) -> pd.DataFrame:
    """game_id, team_id and, before each game, the team's mean and exponentially weighted mean
    (half-life SURPRISE_HALFLIFE games) of this season's margin minus the pre-game strength
    difference and home court (home court: mean home margin of earlier seasons)."""
    g = x[["season", "game_id", "tipoff_utc", "home_team_id", "away_team_id", "y", "dyn_diff", "home_flag"]].copy()
    seasons = sorted(g.season.unique(), key=season_start_year)
    home_mean = g[g.home_flag == 1].groupby("season").y.mean().reindex(seasons)
    hca = home_mean.expanding().mean().shift(1).fillna(0.0)
    r = g.y - g.dyn_diff - g.season.map(hca) * g.home_flag
    long = pd.concat(
        [
            pd.DataFrame(
                {"season": g.season, "game_id": g.game_id, "t": g.tipoff_utc, "team_id": g.home_team_id, "r": r}
            ),
            pd.DataFrame(
                {"season": g.season, "game_id": g.game_id, "t": g.tipoff_utc, "team_id": g.away_team_id, "r": -r}
            ),
        ]
    ).sort_values(["season", "team_id", "t"])
    grp = long.groupby(["season", "team_id"], sort=False).r
    long["surprise_n"] = grp.cumcount()
    long["surprise_mean"] = (grp.cumsum() - long.r) / long.surprise_n.replace(0, np.nan)
    long["surprise_ewm"] = grp.transform(lambda s: s.shift(1).ewm(halflife=SURPRISE_HALFLIFE).mean())
    return long[["game_id", "team_id"] + SURPRISE]
