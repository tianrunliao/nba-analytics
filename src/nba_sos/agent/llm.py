"""Data question agent: DeepSeek, through its Anthropic-compatible endpoint, answers questions
about this project's reports and processed tables with the read-only tools of ``agent.tools``.

Settings come from ``configs/agent.yaml``; the API key from ``configs/agent.local.yaml``
(git-ignored). The client gets the key and base URL explicitly, so no ``ANTHROPIC_*``
environment variable is read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import anthropic

from ..config import Paths, load_yaml
from . import tools as T

LOCAL_FILE = "agent.local.yaml"

INSTRUCTIONS = """\
You answer questions about an NBA research project: team strength, single-game predictions,
player availability, remaining-season simulations, strength of schedule (D-SOS), playoff and
player-value analyses. The project README follows; it explains the methods, the commands and
which file holds which result.

Rules:
- Take every number from a tool result in this conversation and name the file it came from.
  Do not quote numbers from memory. If the files cannot answer the question, say so.
- Look at a table (describe_table) before filtering on its values; team columns hold
  tricodes such as BOS, and player names can be found with the 'contains' filter.
- The files are read-only. You cannot fetch new data or rerun a model; when a question needs
  that, name the pipeline command from the README that would produce it.
- Keep answers short and reply in the language of the question.
"""


@dataclass(frozen=True)
class AgentSettings:
    base_url: str
    model: str
    max_tokens: int
    request_timeout_s: float
    max_tool_rounds: int
    max_result_rows: int
    api_key: str


def load_settings(paths: Paths) -> AgentSettings:
    cfg = load_yaml(paths.configs / "agent.yaml")
    local = paths.configs / LOCAL_FILE
    if not local.exists():
        raise FileNotFoundError(f'{local} is missing; create it with one line:  api_key: "sk-..."  (DeepSeek key)')
    key = (load_yaml(local) or {}).get("api_key")
    if not key:
        raise ValueError(f"{local} has no api_key")
    return AgentSettings(
        base_url=cfg["base_url"],
        model=cfg["model"],
        max_tokens=int(cfg["max_tokens"]),
        request_timeout_s=float(cfg["request_timeout_s"]),
        max_tool_rounds=int(cfg["max_tool_rounds"]),
        max_result_rows=int(cfg["max_result_rows"]),
        api_key=str(key),
    )


def make_client(s: AgentSettings) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=s.api_key, base_url=s.base_url, timeout=s.request_timeout_s)


def system_prompt(paths: Paths) -> str:
    readme = (paths.root / "README.md").read_text(encoding="utf-8")
    return f"{INSTRUCTIONS}\n<readme>\n{readme}\n</readme>"


@dataclass
class ToolCall:
    tool: str
    args: dict
    result: T.ToolResult


@dataclass
class Answer:
    text: str
    calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str | None = None
    messages: list[dict] = field(default_factory=list)  # full history, for the next question


def ask(client: Any, s: AgentSettings, paths: Paths, history: list[dict], question: str) -> Answer:
    """One question: model turns and tool calls until the model answers, at most
    ``s.max_tool_rounds`` model turns."""
    system = system_prompt(paths)
    messages = [*history, {"role": "user", "content": question}]
    calls: list[ToolCall] = []
    stop = None
    for _ in range(s.max_tool_rounds):
        resp = client.messages.create(
            model=s.model, max_tokens=s.max_tokens, system=system, tools=T.TOOLS, messages=messages
        )
        messages.append({"role": "assistant", "content": resp.content})
        stop = resp.stop_reason
        text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
        if stop != "tool_use":
            if stop == "max_tokens":
                text += f"\n\n(answer cut at max_tokens = {s.max_tokens})"
            elif stop == "refusal":
                text = text or "(the model declined to answer)"
            return Answer(text, calls, stop, messages)
        results = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            r = T.dispatch(paths, b.name, dict(b.input or {}), s.max_result_rows)
            calls.append(ToolCall(b.name, dict(b.input or {}), r))
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": r.text, "is_error": r.is_error})
        messages.append({"role": "user", "content": results})
    note = f"(stopped after {s.max_tool_rounds} model turns without a final answer; ask again or narrow the question)"
    return Answer(note, calls, stop, messages)
