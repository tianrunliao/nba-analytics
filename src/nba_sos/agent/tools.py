"""Read-only tools of the data question agent (``agent.llm``, ``app/agent_app.py``).

The agent can list, describe and query the tables in ``reports/`` (csv) and
``data/processed/`` (parquet), read the JSON files in ``reports/``, and draw a chart from a
query. A file is named by its path relative to the project root, e.g.
``reports/static_sos.csv`` or ``data/processed/games.parquet``; any other name is refused.
Nothing here writes a file or uses the network.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from ..config import Paths

TABLE_GLOBS = (("reports", "*.csv"), ("data/processed", "*.parquet"))
JSON_GLOBS = (("reports", "*.json"),)
OPS = ("==", "!=", ">", ">=", "<", "<=", "in", "contains")
AGG_FUNCS = ("count", "sum", "mean", "median", "min", "max", "std", "nunique")
CHART_KINDS = ("line", "bar", "scatter")
# characters of a JSON report sent to the model
MAX_JSON_CHARS = 30000
N_SAMPLE_ROWS = 5


class ToolError(ValueError):
    """A tool call the agent can correct (unknown file, column or operator)."""


@dataclass
class ToolResult:
    text: str  # sent back to the model
    table: pd.DataFrame | None = None  # shown on the page
    chart: dict | None = None  # {"kind", "x", "y"}, drawn from ``table``
    is_error: bool = False


def _files(paths: Paths, globs: tuple[tuple[str, str], ...]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for rel_dir, pattern in globs:
        for p in sorted((paths.root / rel_dir).glob(pattern)):
            out[f"{rel_dir}/{p.name}"] = p
    return out


def table_files(paths: Paths) -> dict[str, Path]:
    return _files(paths, TABLE_GLOBS)


def json_files(paths: Paths) -> dict[str, Path]:
    return _files(paths, JSON_GLOBS)


def _resolve(files: dict[str, Path], name: str, kind: str) -> Path:
    if name not in files:
        raise ToolError(f"unknown {kind} {name!r}; call list_files for the available names")
    return files[name]


def load_table(paths: Paths, name: str) -> pd.DataFrame:
    p = _resolve(table_files(paths), name, "table")
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def _shape(p: Path) -> tuple[int, list[str]]:
    if p.suffix == ".parquet":
        f = pq.ParquetFile(p)
        return f.metadata.num_rows, list(f.schema_arrow.names)
    df = pd.read_csv(p)
    return len(df), list(df.columns)


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.6g")


def list_files(paths: Paths) -> ToolResult:
    lines = ["Tables (name | rows | columns):"]
    for name, p in table_files(paths).items():
        n, cols = _shape(p)
        lines.append(f"{name} | {n} | {', '.join(cols)}")
    lines.append("JSON reports (read with read_json):")
    lines.extend(json_files(paths))
    return ToolResult("\n".join(lines))


def describe_table(paths: Paths, name: str) -> ToolResult:
    df = load_table(paths, name)
    rows = []
    for c in df.columns:
        s = df[c]
        r: dict[str, Any] = {"column": c, "dtype": str(s.dtype), "nulls": int(s.isna().sum())}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            r["min"], r["max"] = str(s.min()), str(s.max())  # as text: ids stay exact
        else:
            r["n_unique"] = int(s.nunique())
            top = s.dropna().astype(str).value_counts().head(5)
            r["examples"] = "; ".join(top.index)
        rows.append(r)
    desc = pd.DataFrame(rows)
    text = (
        f"{name}: {len(df)} rows, {len(df.columns)} columns\n{_csv(desc)}\n"
        f"First {N_SAMPLE_ROWS} rows:\n{_csv(df.head(N_SAMPLE_ROWS))}"
    )
    return ToolResult(text, table=desc)


def _column(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        raise ToolError(f"unknown column {col!r}; columns: {', '.join(map(str, df.columns))}")
    return df[col]


def _coerce(s: pd.Series, value: Any) -> Any:
    """A filter value in the column's type: ISO strings for date and datetime columns."""
    if isinstance(value, list):
        return [_coerce(s, v) for v in value]
    if not isinstance(value, str):
        return value
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        ts = pd.Timestamp(value)
        return ts.tz_localize(s.dt.tz) if ts.tzinfo is None else ts
    if pd.api.types.is_datetime64_dtype(s):
        return pd.Timestamp(value)
    first = s.dropna().iloc[0] if s.notna().any() else None
    if isinstance(first, date):
        return date.fromisoformat(value[:10])
    return value


def _mask(df: pd.DataFrame, f: dict) -> pd.Series:
    s = _column(df, f["column"])
    op = f["op"]
    if op not in OPS:
        raise ToolError(f"unknown op {op!r}; one of {', '.join(OPS)}")
    v = _coerce(s, f.get("value"))
    if op == "in":
        if not isinstance(v, list):
            raise ToolError("op 'in' needs a list value")
        return s.isin(v)
    if op == "contains":
        return s.astype(str).str.contains(str(v), case=False, regex=False)
    compare: dict[str, Callable[[pd.Series, Any], pd.Series]] = {
        "==": lambda a, b: a == b,
        "!=": lambda a, b: a != b,
        ">": lambda a, b: a > b,
        ">=": lambda a, b: a >= b,
        "<": lambda a, b: a < b,
        "<=": lambda a, b: a <= b,
    }
    try:
        return compare[op](s, v).fillna(False).astype(bool)
    except TypeError as e:
        raise ToolError(f"cannot compare column {f['column']!r} ({s.dtype}) with {v!r}: {e}") from e


def run_query(
    paths: Paths,
    name: str,
    columns: list[str] | None = None,
    filters: list[dict] | None = None,
    group_by: list[str] | None = None,
    aggregations: list[dict] | None = None,
    sort_by: list[str] | None = None,
    descending: bool = False,
    limit: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Filter, then group and aggregate (or select columns), sort and cut to ``limit`` rows.
    Returns the rows and the number of rows before the cut."""
    df = load_table(paths, name)
    for f in filters or []:
        df = df[_mask(df, f)]
    if group_by or aggregations:
        keys = list(group_by or [])
        for k in keys:
            _column(df, k)
        aggs = list(aggregations or [])
        if not aggs:
            out = df.groupby(keys, dropna=False).size().reset_index(name="n_rows")
        else:
            spec = {}
            for a in aggs:
                _column(df, a["column"])
                if a["func"] not in AGG_FUNCS:
                    raise ToolError(f"unknown func {a['func']!r}; one of {', '.join(AGG_FUNCS)}")
                spec[f"{a['func']}_{a['column']}"] = (a["column"], a["func"])
            try:
                if keys:
                    out = df.groupby(keys, dropna=False).agg(**spec).reset_index()
                else:
                    out = pd.DataFrame([{k: df[c].agg(f) for k, (c, f) in spec.items()}])
            except TypeError as e:
                raise ToolError(f"aggregation failed: {e}") from e
        df = out
    elif columns:
        for c in columns:
            _column(df, c)
        df = df[columns]
    if sort_by:
        for c in sort_by:
            _column(df, c)
        df = df.sort_values(sort_by, ascending=not descending, kind="stable")
    n = len(df)
    if limit is not None:
        df = df.head(limit)
    return df.reset_index(drop=True), n


def query_table(paths: Paths, max_rows: int, limit: int | None = None, **query: Any) -> ToolResult:
    cut = min(limit or max_rows, max_rows)
    df, n = run_query(paths, limit=cut, **query)
    return ToolResult(f"{n} rows match; showing {len(df)}.\n{_csv(df)}", table=df)


def plot_table(
    paths: Paths, max_rows: int, x: str, y: list[str], kind: str, limit: int | None = None, **query: Any
) -> ToolResult:
    if kind not in CHART_KINDS:
        raise ToolError(f"unknown kind {kind!r}; one of {', '.join(CHART_KINDS)}")
    cut = min(limit or max_rows, max_rows)
    df, n = run_query(paths, limit=cut, **query)
    for c in [x, *y]:
        _column(df, c)
    chart = {"kind": kind, "x": x, "y": list(y)}
    text = f"{kind} chart of {', '.join(y)} against {x} drawn on the page from {len(df)} of {n} rows.\n{_csv(df)}"
    return ToolResult(text, table=df, chart=chart)


def read_json(paths: Paths, name: str) -> ToolResult:
    p = _resolve(json_files(paths), name, "JSON report")
    text = json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=1, default=str)
    if len(text) > MAX_JSON_CHARS:
        text = text[:MAX_JSON_CHARS] + f"\n... cut at {MAX_JSON_CHARS} of {len(text)} characters"
    return ToolResult(text)


_FILTERS = {
    "type": "array",
    "description": "Row filters, all must hold. Dates and timestamps as ISO strings ('2024-01-31').",
    "items": {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "op": {"type": "string", "enum": list(OPS), "description": "'contains' is a case-insensitive text match"},
            "value": {"description": "number, string, boolean, or a list for 'in'"},
        },
        "required": ["column", "op", "value"],
    },
}
_QUERY_PROPS: dict[str, Any] = {
    "name": {"type": "string", "description": "table name from list_files, e.g. 'reports/static_sos.csv'"},
    "columns": {"type": "array", "items": {"type": "string"}, "description": "columns to return (no grouping)"},
    "filters": _FILTERS,
    "group_by": {"type": "array", "items": {"type": "string"}},
    "aggregations": {
        "type": "array",
        "description": "with group_by: one output column '<func>_<column>' each; without: whole-table values. "
        "group_by without aggregations counts rows (n_rows).",
        "items": {
            "type": "object",
            "properties": {"column": {"type": "string"}, "func": {"type": "string", "enum": list(AGG_FUNCS)}},
            "required": ["column", "func"],
        },
    },
    "sort_by": {"type": "array", "items": {"type": "string"}, "description": "applied after grouping"},
    "descending": {"type": "boolean"},
    "limit": {"type": "integer", "description": "rows to return (capped by the app)"},
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": "List every table (name, rows, columns) and JSON report the agent can read.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "describe_table",
        "description": "Column types, null counts, ranges or frequent values, and the first rows of one table.",
        "input_schema": {
            "type": "object",
            "properties": {"name": _QUERY_PROPS["name"]},
            "required": ["name"],
        },
    },
    {
        "name": "query_table",
        "description": "Query one table: filter rows, then group and aggregate or pick columns, sort, limit. "
        "Returns CSV and shows the result as a table on the page.",
        "input_schema": {"type": "object", "properties": _QUERY_PROPS, "required": ["name"]},
    },
    {
        "name": "plot_table",
        "description": "Same query as query_table, then draw a chart of the result on the page.",
        "input_schema": {
            "type": "object",
            "properties": {
                **_QUERY_PROPS,
                "x": {"type": "string", "description": "result column on the x axis"},
                "y": {"type": "array", "items": {"type": "string"}, "description": "result columns to plot"},
                "kind": {"type": "string", "enum": list(CHART_KINDS)},
            },
            "required": ["name", "x", "y", "kind"],
        },
    },
    {
        "name": "read_json",
        "description": "Read one JSON report (model parameters, metadata, projections) from reports/.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "e.g. 'reports/game_model_params.json'"}},
            "required": ["name"],
        },
    },
]


def dispatch(paths: Paths, tool: str, args: dict, max_rows: int) -> ToolResult:
    """Run one tool call; mistakes the agent can fix come back as error results."""
    try:
        if tool == "list_files":
            return list_files(paths)
        if tool == "describe_table":
            return describe_table(paths, args["name"])
        if tool == "query_table":
            return query_table(paths, max_rows, **args)
        if tool == "plot_table":
            return plot_table(paths, max_rows, **args)
        if tool == "read_json":
            return read_json(paths, args["name"])
        raise ToolError(f"unknown tool {tool!r}")
    except (ToolError, KeyError, TypeError) as e:
        return ToolResult(f"error: {e}", is_error=True)
