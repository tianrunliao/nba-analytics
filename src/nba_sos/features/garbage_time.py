"""Margins without garbage time, from play-by-play (data/raw/pbp, 2016-17 on).

Garbage time (this project's rule, three strengths in RULES): in the 4th quarter, from the
first action at which the score difference reaches the rule's threshold for the minutes left
(e.g. "medium": 25 points with 9 or more minutes left, 22 with 6 to 9, 18 with under 6), to the
end of regulation. Overtime is never garbage time (the game was tied at the end of regulation).
Which strength is used is chosen on the selection seasons (models/game_model_ext.py).

Clean margin per 100 possessions = score difference when garbage time starts / (possessions x
elapsed share of the 48 minutes) x 100; games without garbage time keep their full margin. The
dynamic strength is then refit on clean margins (same tau / alpha / rho as the game model);
seasons without play-by-play keep their full margins.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..config import Paths

# (minutes left at least, score difference) per rule strength
RULES = {
    "loose": ((9.0, 25), (6.0, 20), (0.0, 15)),
    "medium": ((9.0, 25), (6.0, 22), (0.0, 18)),
    "strict": ((9.0, 28), (6.0, 25), (0.0, 22)),
}
_CLOCK = re.compile(r"PT(\d+)M([\d.]+)S")


def minutes_left(clock: pd.Series) -> np.ndarray:
    """'PT07M28.00S' -> 7.4667 minutes left in the period."""
    m = clock.astype(str).str.extract(_CLOCK)
    return (m[0].astype(float) + m[1].astype(float) / 60).to_numpy()


def garbage_start(pbp: pd.DataFrame, thresholds=RULES["medium"]) -> dict:
    """Score difference (home - away) and minutes elapsed when garbage time starts; the final
    regulation state when it never does."""
    d = pbp[["period", "clock", "scoreHome", "scoreAway"]].copy()
    d["h"] = pd.to_numeric(d.scoreHome, errors="coerce").replace(0, np.nan)
    d["a"] = pd.to_numeric(d.scoreAway, errors="coerce").replace(0, np.nan)
    d[["h", "a"]] = d[["h", "a"]].ffill().fillna(0)
    d["left"] = minutes_left(d.clock)
    q4 = d[d.period == 4]
    diff = (q4.h - q4.a).abs().to_numpy()
    left = q4.left.to_numpy()
    need = np.select([left >= t for t, _ in thresholds], [n for _, n in thresholds], default=np.inf)
    hit = np.flatnonzero(diff >= need)
    if len(hit):
        i = hit[0]
        return {"garbage": True, "margin": float(q4.h.iloc[i] - q4.a.iloc[i]), "elapsed": 36 + 12 - float(left[i])}
    reg = d[d.period <= 4]
    return {"garbage": False, "margin": float(reg.h.iloc[-1] - reg.a.iloc[-1]), "elapsed": 48.0}


def clean_margins(paths: Paths, games: pd.DataFrame) -> pd.DataFrame:
    """Per game with play-by-play and per rule: garbage (bool), garbage_minutes and the clean
    margin per 100 (columns suffixed with the rule name)."""
    rows = []
    for f in sorted((paths.raw / "pbp").glob("*/*.parquet")):
        pbp = pd.read_parquet(f, columns=["period", "clock", "scoreHome", "scoreAway"])
        row = {"game_id": f.stem}
        for name, th in RULES.items():
            s = garbage_start(pbp, th)
            row |= {f"garbage_{name}": s["garbage"], f"margin_{name}": s["margin"], f"elapsed_{name}": s["elapsed"]}
        rows.append(row)
    cols = ["game_id"] + [f"{k}_{n}" for n in RULES for k in ("garbage", "garbage_minutes", "clean_net_rating_margin")]
    if not rows:
        return pd.DataFrame(columns=cols)
    c = pd.DataFrame(rows).merge(games[["game_id", "possessions", "net_rating_margin"]], on="game_id")
    for n in RULES:
        poss = c.possessions.astype(float) * c[f"elapsed_{n}"] / 48.0
        g = c[f"garbage_{n}"].astype(bool)
        c[f"clean_net_rating_margin_{n}"] = np.where(
            g, c[f"margin_{n}"] / poss * 100, c.net_rating_margin.astype(float)
        )
        c[f"garbage_minutes_{n}"] = np.where(g, 48.0 - c[f"elapsed_{n}"], 0.0)
    return c[cols]
