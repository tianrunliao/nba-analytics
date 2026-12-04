"""Single-game model: extra feature groups, probability calibration and error analysis.

    python -m nba_sos.pipeline game-model-ext

Base: the game model's cb_full (CatBoost on strength, rest, travel and report features).
Extra groups (features.game_context; all known before tip-off):
  motivation  standings position of each side (tanking range, play-in line, seed clinched)
  roster      tonight's expected roster value, this season's plus-minus, continuity, new arrivals
  style       season-to-date offensive style vs the opponent's defence allowed (5 dimensions)
  position    guard / wing / big value and rotation height of each side
  garbage     dynamic strength from margins without garbage time (play-by-play seasons only)

Protocol. Rolling: every test season T is fit on 2013-14 .. T-1 (CatBoost early stopping on
T-1), as in game_model.backtest. Groups are added by forward selection on the pooled log loss
of the selection seasons SELECT_SEASONS (2016-17 .. 2023-24): at each step the group with the
largest gain over the current spec, while that gain exceeds one standard error of the paired
per-game difference; 2024-25 and 2025-26 are never used for any choice. The calibration
method is chosen the same way on the selection seasons (each season calibrated on its own last
training season). Fixed cutoff: one fit on <= 2023-24, scored on 2024-25 and 2025-26.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..config import Paths, season_start_year
from ..evaluation import metrics as M
from ..features import game_context as GC
from ..features import garbage_time as GT
from ..ingestion import nba_stats
from ..ingestion.raw_store import RawStore
from ..ratings import dynamic as DY
from ..sos import availability as AV
from . import game_model as GM

log = logging.getLogger(__name__)
SELECT_SEASONS = ["2016-17", "2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]
TEST_SEASONS = ["2024-25", "2025-26"]
FIXED_LAST_TRAIN = "2023-24"

MOTIVATION = [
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
ROSTER = ["roster_exp", "roster_full", "roster_missing", "roster_pm", "exp_minutes", "continuity", "new_value"]
POSITION = ["guard_value", "wing_value", "big_value", "height"]
DEVELOPMENT = ["roster_dev", "guard_dev", "wing_dev", "big_dev"]
INSEASON = ["roster_post", "guard_post", "wing_post", "big_post"]
STYLE_SIDE = [f"off_{k}" for k in GC.STYLE] + [f"def_{k}" for k in GC.STYLE]
GARBAGE = ["dynclean_diff", "dynclean_sd_home", "dynclean_sd_away"]
PBP_FIRST_SEASON = "2016-17"
PBP_MIN_COVERAGE = 0.95  # the garbage group runs only once play-by-play covers this share of games


def _sided(cols: list[str]) -> list[str]:
    return [f"{c}_{s}" for c in cols for s in ("home", "away")]


EXT_GROUPS = {
    "motivation": _sided(MOTIVATION),
    "roster": _sided(ROSTER) + ["roster_exp_diff", "roster_pm_diff"],
    "style": _sided(STYLE_SIDE) + [f"mu_{k}_{s}" for k in GC.STYLE for s in ("home", "away")],
    "position": _sided(POSITION) + ["guard_diff", "wing_diff", "big_diff", "height_diff"],
    "development": _sided(DEVELOPMENT) + ["roster_dev_diff", "guard_dev_diff", "big_dev_diff"],
    "inseason": _sided(INSEASON) + ["roster_post_diff", "guard_post_diff", "big_post_diff"],
    "garbage": GARBAGE,
    "creation": _sided(GC.CREATION),
    "surprise": _sided(GC.SURPRISE),
}
BASE = GM.GROUPS["strength"] + GM.GROUPS["rest"] + GM.GROUPS["travel"] + GM.GROUPS["injury"] + ["home_flag"]


def _merge_side(x: pd.DataFrame, per_team: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return GM._side_merge(x, per_team.assign(team_id=per_team.team_id.astype(int)), cols)


def build_features(paths: Paths) -> pd.DataFrame:
    """game_model_features plus the extra groups (data/processed/game_model_features_ext.parquet)."""
    P = paths.processed
    x = pd.read_parquet(P / "game_model_features.parquet")
    games = pd.read_parquet(P / "games.parquet")
    store = RawStore(paths.raw)
    conf = {}
    for s in games.season.unique():
        st = nba_stats.load(store, "standings", s)
        conf[s] = st.set_index(st.TeamID.astype(int)).Conference
    x = _merge_side(x, GC.motivation(games, conf), MOTIVATION)
    pgf = AV.player_frame(paths)
    x = _merge_side(
        x,
        GC.roster(paths, pgf, pd.read_parquet(P / "player_games.parquet")),
        ROSTER + POSITION + DEVELOPMENT + INSEASON,
    )
    x = _merge_side(x, GC.style(store, games), STYLE_SIDE)
    x["roster_exp_diff"] = x.roster_exp_home - x.roster_exp_away
    x["roster_pm_diff"] = x.roster_pm_home - x.roster_pm_away
    for k in ("guard", "wing", "big"):
        x[f"{k}_diff"] = x[f"{k}_value_home"] - x[f"{k}_value_away"]
    x["height_diff"] = x.height_home - x.height_away
    for k in ("roster", "guard", "big"):
        x[f"{k}_dev_diff"] = x[f"{k}_dev_home"] - x[f"{k}_dev_away"]
        x[f"{k}_post_diff"] = x[f"{k}_post_home"] - x[f"{k}_post_away"]
    for k in GC.STYLE:
        # own offensive tendency against what the opponent's defence usually allows
        x[f"mu_{k}_home"] = x[f"off_{k}_home"] - x[f"def_{k}_away"]
        x[f"mu_{k}_away"] = x[f"off_{k}_away"] - x[f"def_{k}_home"]
    x = _merge_side(x, GC.creation(paths, games), GC.CREATION)
    x = _merge_side(x, GC.surprise(x), GC.SURPRISE)
    gx, garbage_meta = garbage_features(paths, x)
    if gx is not None:
        x = x.merge(gx, on="game_id", how="left")
    x.to_parquet(P / "game_model_features_ext.parquet", index=False)
    (P / "game_model_features_ext_meta.json").write_text(json.dumps(garbage_meta, indent=2, default=float))
    return x


def garbage_features(paths: Paths, x: pd.DataFrame) -> tuple[pd.DataFrame | None, dict]:
    """Dynamic strength refit on margins without garbage time, for each rule of
    features.garbage_time; the rule is chosen by the mean squared error of its pre-game strength
    difference (plus home court) against the actual margins of SELECT_SEASONS."""
    P = paths.processed
    games = pd.read_parquet(P / "games.parquet")
    target = games[games.season.map(season_start_year) >= season_start_year(PBP_FIRST_SEASON)]
    have = {f.stem for f in (paths.raw / "pbp").glob("*/*.parquet")}
    coverage = float(target.game_id.isin(have).mean()) if len(target) else 0.0
    if coverage < PBP_MIN_COVERAGE:
        return None, {"garbage": "skipped", "pbp_coverage": coverage}
    clean = GT.clean_margins(paths, games)
    all_games = pd.concat([pd.read_parquet(P / "prior_season_games.parquet"), games], ignore_index=True)
    dyn = json.loads((paths.reports / "game_model_params.json").read_text())["tuned"]["dynamic"]
    covered = sorted(games[games.game_id.isin(clean.game_id)].season.unique(), key=season_start_year)
    sel = x[x.season.isin(SELECT_SEASONS) & x.season.isin(covered)]
    out, mse = {}, {}
    for rule in GT.RULES:
        cm = clean.set_index("game_id")[f"clean_net_rating_margin_{rule}"]
        g = all_games.assign(net_rating_margin=all_games.game_id.map(cm).fillna(all_games.net_rating_margin))
        d = DY.dynamic_pregame(g, dyn["tau"], dyn["alpha"], dyn["rho"])
        side = GM._side_merge(x[["game_id", "home_team_id", "away_team_id"]], d, ["dyn_strength", "dyn_sd"])
        f = pd.DataFrame(
            {
                "game_id": side.game_id,
                "dynclean_diff": side.dyn_strength_home - side.dyn_strength_away,
                "dynclean_sd_home": side.dyn_sd_home,
                "dynclean_sd_away": side.dyn_sd_away,
            }
        )
        s = sel[["game_id", "y", "home_flag"]].merge(f, on="game_id")
        X = np.column_stack([s.dynclean_diff, s.home_flag])
        b, *_ = np.linalg.lstsq(X, s.y.to_numpy(float), rcond=None)
        mse[rule] = float(np.mean((s.y.to_numpy(float) - X @ b) ** 2))
        out[rule] = f
    # the raw-margin dynamic strength on the same games, for reference
    s = sel[["y", "home_flag", "dyn_diff"]]
    X = np.column_stack([s.dyn_diff, s.home_flag])
    b, *_ = np.linalg.lstsq(X, s.y.to_numpy(float), rcond=None)
    mse["raw"] = float(np.mean((s.y.to_numpy(float) - X @ b) ** 2))
    rule = min(GT.RULES, key=lambda r: mse[r])
    share = {r: float(clean[f"garbage_{r}"].mean()) for r in GT.RULES}
    return out[rule], {
        "garbage_rule": rule,
        "mse_selection_seasons": mse,
        "garbage_share": share,
        "pbp_games": int(len(clean)),
        "pbp_seasons": covered,
    }


# ------------------------------------------------------------------ calibration
def isotonic(x: np.ndarray, y: np.ndarray, lo: float = 1e-3, hi: float = 1 - 1e-3):
    """Non-decreasing fit of y on x (pool adjacent violators); returns f(new_x) by linear
    interpolation between block centres, constant beyond the ends."""
    order = np.argsort(x, kind="mergesort")
    xs, ys = np.asarray(x, float)[order], np.asarray(y, float)[order]
    vals, wts, xsum = [], [], []
    for xi, yi in zip(xs, ys):
        vals.append(yi)
        wts.append(1.0)
        xsum.append(xi)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            xsum[-2] += xsum[-1]
            wts[-2] = w
            vals.pop()
            wts.pop()
            xsum.pop()
    centres = np.array(xsum) / np.array(wts)
    v = np.clip(np.array(vals), lo, hi)
    return lambda new: np.interp(np.asarray(new, float), centres, v)


def _calibrators(margin_valid: np.ndarray, won_valid: np.ndarray, sigma: float) -> dict:
    """Mappings margin -> P(home win), fit on the held-out last training season."""
    a, b = GM._platt(margin_valid, won_valid)
    iso = isotonic(margin_valid, won_valid)
    # temperature on the probit scale: p = Phi(margin / (t sigma)), t by grid on log loss
    grid = np.linspace(0.6, 1.6, 101)
    lls = [M.log_loss(won_valid, np.clip(norm.cdf(margin_valid / (t * sigma)), 1e-6, 1 - 1e-6)) for t in grid]
    t_best = float(grid[int(np.argmin(lls))])
    return {
        "none": lambda m: norm.cdf(m / sigma),
        "platt": lambda m: 1 / (1 + np.exp(-(a * m + b))),
        "isotonic": iso,
        "temperature": lambda m: norm.cdf(m / (t_best * sigma)),
    }


# ------------------------------------------------------------------ fitting
def _fit_predict(x: pd.DataFrame, train_seasons: list[str], test_seasons: list[str], cols: list[str]) -> pd.DataFrame:
    tr_all = x[x.season.isin(train_seasons)]
    last = sorted(train_seasons, key=season_start_year)[-1]
    valid, tr = tr_all[tr_all.season == last], tr_all[tr_all.season != last]
    te = x[x.season.isin(test_seasons)]
    m, sg = GM._fit_catboost(tr, valid, cols)
    cal = _calibrators(m.predict(valid[cols]), valid.home_win.astype(float).to_numpy(), sg)
    mu = m.predict(te[cols])
    out = te[["season", "game_id", "home_team_id", "away_team_id", "y", "home_win"]].assign(margin=mu)
    for name, f in cal.items():
        out[f"p_{name}"] = np.clip(f(mu), 1e-6, 1 - 1e-6)
    return out


def rolling(x: pd.DataFrame, cols: list[str], seasons: list[str]) -> pd.DataFrame:
    hist = sorted(x.season.unique(), key=season_start_year)
    first = hist.index(GM.TUNE_SEASONS[0])
    out = []
    for T in seasons:
        train = [s for s in hist[first:] if season_start_year(s) < season_start_year(T)]
        out.append(_fit_predict(x, train, [T], cols))
    return pd.concat(out, ignore_index=True)


def fixed(x: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    hist = sorted(x.season.unique(), key=season_start_year)
    first = hist.index(GM.TUNE_SEASONS[0])
    train = [s for s in hist[first:] if season_start_year(s) <= season_start_year(FIXED_LAST_TRAIN)]
    return _fit_predict(x, train, TEST_SEASONS, cols)


def _ll(p: pd.Series, y: pd.Series) -> np.ndarray:
    p, y = p.to_numpy(float), y.to_numpy(float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def summarise(pred: pd.DataFrame, spec: str, protocol: str, prob: str) -> list[dict]:
    rows = []
    parts = [
        pred.assign(season="pooled"),
        pred[pred.season.isin(SELECT_SEASONS)].assign(season="pooled_selection"),
        pred[pred.season.isin(TEST_SEASONS)].assign(season="pooled_test"),
        pred,
    ]
    for season, g in pd.concat([d for d in parts if len(d)]).groupby("season"):
        y = g.home_win.astype(float)
        p = g[f"p_{prob}"]
        rows.append(
            {
                "protocol": protocol,
                "spec": spec,
                "calibration": prob,
                "season": season,
                "games": len(g),
                "log_loss": float(_ll(p, y).mean()),
                "brier": M.brier(y, p),
                "ece": M.expected_calibration_error(y.to_numpy(), p.to_numpy()),
                "accuracy": float(((g.margin > 0) == (y == 1)).mean()),
            }
        )
    return rows


def _gain(base: pd.DataFrame, cand: pd.DataFrame, prob: str = "none") -> tuple[float, float]:
    """Mean per-game log-loss reduction (base - candidate) and its standard error."""
    m = base[["game_id", "home_win", f"p_{prob}"]].merge(
        cand[["game_id", f"p_{prob}"]], on="game_id", suffixes=("_b", "_c")
    )
    d = _ll(m[f"p_{prob}_b"], m.home_win) - _ll(m[f"p_{prob}_c"], m.home_win)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def error_analysis(pred: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """Where does the base model miss? Correlation of its margin residual (selection seasons)
    with every extra feature, and the residual by quintile of the strongest ones."""
    r = pred[["game_id", "y", "margin"]].merge(x, on="game_id", suffixes=("", "_x"))
    r["resid"] = r.y - r.margin
    feats = [c for g in EXT_GROUPS.values() for c in g if c in r]
    rows = []
    for c in feats:
        v = r[[c, "resid"]].dropna()
        if len(v) > 100 and v[c].std() > 0:
            rows.append({"feature": c, "n": len(v), "corr_with_residual": float(v[c].corr(v.resid))})
    return pd.DataFrame(rows).sort_values("corr_with_residual", key=np.abs, ascending=False)


def run(paths: Paths) -> dict:
    x = build_features(paths)
    groups = {g: c for g, c in EXT_GROUPS.items() if all(col in x for col in c)}
    seasons = SELECT_SEASONS + TEST_SEASONS
    sel_mask = lambda d: d[d.season.isin(SELECT_SEASONS)]  # noqa: E731
    cache: dict[tuple, pd.DataFrame] = {}

    def preds(chosen: tuple) -> pd.DataFrame:
        key = tuple(sorted(chosen))
        if key not in cache:
            cache[key] = rolling(x, BASE + [c for g in key for c in groups[g]], seasons)
        return cache[key]

    # single-group ablation, for reporting
    roll = {"base": preds(())}
    for g in groups:
        roll[f"base+{g}"] = preds((g,))
    roll["base+all"] = preds(tuple(groups))
    single = {g: _gain(sel_mask(roll["base"]), sel_mask(roll[f"base+{g}"])) for g in groups}
    # forward selection on the selection seasons: add the group with the largest gain over the
    # current spec while that gain exceeds one standard error of the paired difference
    chosen: tuple = ()
    path = []
    while True:
        cur = sel_mask(preds(chosen))
        cands = {g: _gain(cur, sel_mask(preds(chosen + (g,)))) for g in groups if g not in chosen}
        if not cands:
            break
        g, (m, se) = max(cands.items(), key=lambda kv: kv[1][0])
        path.append(
            {
                "step": len(chosen) + 1,
                "candidates": {k: {"gain": v[0], "se": v[1]} for k, v in cands.items()},
                "best": g,
                "accepted": bool(m > se),
            }
        )
        if m <= se:
            break
        chosen = chosen + (g,)
    roll["selected"] = preds(chosen)
    sel_cols = BASE + [c for g in chosen for c in groups[g]]
    # calibration chosen on the selection seasons of the selected spec
    sel = sel_mask(roll["selected"])
    cal_ll = {c: float(_ll(sel[f"p_{c}"], sel.home_win).mean()) for c in ("none", "platt", "isotonic", "temperature")}
    cal = min(cal_ll, key=lambda c: cal_ll[c])
    fixes = {"base": fixed(x, BASE), "selected": fixed(x, sel_cols)}
    rows = []
    for name, pred in roll.items():
        for prob in ("none", cal):
            rows += summarise(pred, name, "rolling", prob)
    for name, pred in fixes.items():
        for prob in ("none", cal):
            rows += summarise(pred, name, "fixed_<=2023-24", prob)
    res = pd.DataFrame(rows).drop_duplicates()
    ea = error_analysis(sel_mask(roll["base"]), x)
    meta = {
        "single_group_gain_selection_seasons": {g: {"gain": m, "se": se} for g, (m, se) in single.items()},
        "forward_selection": path,
        "chosen_groups": list(chosen),
        "garbage": json.loads((paths.processed / "game_model_features_ext_meta.json").read_text()),
        "calibration_selection_log_loss": cal_ll,
        "calibration_chosen": cal,
        "selection_seasons": SELECT_SEASONS,
        "test_seasons": TEST_SEASONS,
    }
    return {"metrics": res, "meta": meta, "errors": ea, "predictions": dict(fixes)}


def write(paths: Paths, out: dict) -> None:
    out["metrics"].to_csv(paths.reports / "game_model_ext.csv", index=False)
    out["errors"].to_csv(paths.reports / "game_model_ext_errors.csv", index=False)
    (paths.reports / "game_model_ext_params.json").write_text(json.dumps(out["meta"], indent=2, default=float))
