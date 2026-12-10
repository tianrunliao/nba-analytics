"""Data question agent: read-only tools on hand-written tables, and the tool loop with a
scripted client (no API call)."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from nba_sos.agent import llm
from nba_sos.agent import tools as T
from nba_sos.config import Paths

GAMES = pd.DataFrame(
    {
        "season": ["2023-24", "2023-24", "2024-25", "2024-25"],
        "game_date": [date(2023, 11, 1), date(2024, 1, 5), date(2024, 11, 2), date(2025, 2, 1)],
        "home_team": ["BOS", "LAL", "BOS", "BOS"],
        "home_score": [110, 100, 120, 90],
    }
)


@pytest.fixture
def paths(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    GAMES.to_parquet(tmp_path / "data" / "processed" / "games.parquet")
    pd.DataFrame({"team": ["BOS", "LAL"], "sos": [0.51, 0.49]}).to_csv(tmp_path / "reports" / "sos.csv", index=False)
    (tmp_path / "reports" / "params.json").write_text(json.dumps({"q": 0.5}))
    (tmp_path / "configs" / "secret.csv").write_text("api_key\nx\n")
    (tmp_path / "README.md").write_text("readme text")
    return Paths(tmp_path)


def test_list_files_names_only_reports_and_processed(paths):
    text = T.list_files(paths).text
    assert "reports/sos.csv | 2 | team, sos" in text
    assert "data/processed/games.parquet | 4 | season, game_date, home_team, home_score" in text
    assert "reports/params.json" in text
    assert "secret" not in text


@pytest.mark.parametrize("name", ["configs/secret.csv", "../configs/secret.csv", "reports/../configs/secret.csv"])
def test_other_files_are_refused(paths, name):
    r = T.dispatch(paths, "query_table", {"name": name}, max_rows=10)
    assert r.is_error and "unknown table" in r.text


def test_filter_on_date_group_and_aggregate(paths):
    args = {
        "name": "data/processed/games.parquet",
        "filters": [
            {"column": "home_team", "op": "==", "value": "BOS"},
            {"column": "game_date", "op": ">=", "value": "2024-01-01"},
        ],
        "group_by": ["season"],
        "aggregations": [{"column": "home_score", "func": "mean"}, {"column": "home_score", "func": "count"}],
    }
    r = T.dispatch(paths, "query_table", args, max_rows=10)
    assert not r.is_error
    assert r.table.to_dict("records") == [{"season": "2024-25", "mean_home_score": 105.0, "count_home_score": 2}]


def test_aggregate_without_group_and_count_by_group(paths):
    whole = T.run_query(paths, "data/processed/games.parquet", aggregations=[{"column": "home_score", "func": "max"}])[
        0
    ]
    assert whole.to_dict("records") == [{"max_home_score": 120}]
    counts = T.run_query(paths, "data/processed/games.parquet", group_by=["home_team"])[0]
    assert counts.to_dict("records") == [{"home_team": "BOS", "n_rows": 3}, {"home_team": "LAL", "n_rows": 1}]


def test_sort_limit_and_row_cap(paths):
    args = {
        "name": "data/processed/games.parquet",
        "columns": ["home_score"],
        "sort_by": ["home_score"],
        "descending": True,
    }
    r = T.dispatch(paths, "query_table", {**args, "limit": 3}, max_rows=2)
    assert r.table.home_score.tolist() == [120, 110]
    assert r.text.startswith("4 rows match; showing 2.")


def test_in_and_contains(paths):
    df, n = T.run_query(paths, "reports/sos.csv", filters=[{"column": "team", "op": "in", "value": ["LAL"]}])
    assert df.team.tolist() == ["LAL"]
    df, n = T.run_query(paths, "reports/sos.csv", filters=[{"column": "team", "op": "contains", "value": "bo"}])
    assert df.team.tolist() == ["BOS"]


def test_mistakes_come_back_as_errors(paths):
    bad = [
        ("query_table", {"name": "reports/sos.csv", "columns": ["nope"]}, "unknown column"),
        (
            "query_table",
            {"name": "reports/sos.csv", "filters": [{"column": "sos", "op": "~", "value": 1}]},
            "unknown op",
        ),
        (
            "query_table",
            {"name": "reports/sos.csv", "aggregations": [{"column": "sos", "func": "mode"}]},
            "unknown func",
        ),
        ("plot_table", {"name": "reports/sos.csv", "x": "team", "y": ["sos"], "kind": "pie"}, "unknown kind"),
        ("describe_table", {}, "name"),
        ("drop_table", {"name": "reports/sos.csv"}, "unknown tool"),
    ]
    for tool, args, msg in bad:
        r = T.dispatch(paths, tool, args, max_rows=10)
        assert r.is_error and msg in r.text, (tool, r.text)


def test_plot_and_json(paths):
    r = T.dispatch(paths, "plot_table", {"name": "reports/sos.csv", "x": "team", "y": ["sos"], "kind": "bar"}, 10)
    assert r.chart == {"kind": "bar", "x": "team", "y": ["sos"]} and len(r.table) == 2
    assert json.loads(T.dispatch(paths, "read_json", {"name": "reports/params.json"}, 10).text) == {"q": 0.5}


def test_load_settings_needs_local_key(paths):
    (paths.configs / "agent.yaml").write_text(
        "base_url: http://x\nmodel: m\nmax_tokens: 100\nrequest_timeout_s: 5\nmax_tool_rounds: 3\nmax_result_rows: 10\n"
    )
    with pytest.raises(FileNotFoundError, match="agent.local.yaml"):
        llm.load_settings(paths)
    (paths.configs / "agent.local.yaml").write_text('api_key: "sk-test"\n')
    s = llm.load_settings(paths)
    assert (s.api_key, s.model, s.max_tool_rounds) == ("sk-test", "m", 3)


def _settings(rounds=3):
    return llm.AgentSettings("http://x", "m", 100, 5.0, rounds, 10, "k")


class ScriptedClient:
    """Returns the given responses in order and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})
        return self.responses.pop(0)


def _tool_use(i, name, inp):
    return SimpleNamespace(type="tool_use", id=f"t{i}", name=name, input=inp)


def _text(t):
    return SimpleNamespace(type="text", text=t)


def test_ask_runs_tools_and_returns_all_results_in_one_message(paths):
    client = ScriptedClient(
        [
            SimpleNamespace(
                stop_reason="tool_use",
                content=[_tool_use(1, "list_files", {}), _tool_use(2, "query_table", {"name": "reports/sos.csv"})],
            ),
            SimpleNamespace(stop_reason="end_turn", content=[_text("BOS 0.51 (reports/sos.csv)")]),
        ]
    )
    ans = llm.ask(client, _settings(), paths, [], "hardest schedule?")
    assert ans.text == "BOS 0.51 (reports/sos.csv)" and ans.stop_reason == "end_turn"
    assert [c.tool for c in ans.calls] == ["list_files", "query_table"]
    second = client.requests[1]["messages"]
    results = second[-1]["content"]
    assert second[-1]["role"] == "user" and [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert all(r["type"] == "tool_result" and not r["is_error"] for r in results)
    assert "readme text" in client.requests[0]["system"]
    assert [m["role"] for m in ans.messages] == ["user", "assistant", "user", "assistant"]


def test_ask_stops_after_max_rounds(paths):
    loop = [SimpleNamespace(stop_reason="tool_use", content=[_tool_use(i, "list_files", {})]) for i in range(2)]
    ans = llm.ask(ScriptedClient(loop), _settings(rounds=2), paths, [], "q")
    assert "stopped after 2 model turns" in ans.text and len(ans.calls) == 2
