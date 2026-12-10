"""Data question page: ask about the project's results in plain language.

    uv run streamlit run app/agent_app.py

DeepSeek (configs/agent.yaml; key in the git-ignored configs/agent.local.yaml) answers with
read-only queries on reports/ and data/processed/ (nba_sos.agent). Every query result and
chart it used is shown under the answer. Nothing is fetched from the NBA and no file is written;
this page does not run the live projection of app/streamlit_app.py.
"""

from __future__ import annotations

import json

import anthropic
import streamlit as st

from nba_sos.agent import llm
from nba_sos.agent.tools import ToolResult
from nba_sos.config import PROJECT_ROOT, Paths

CHARTS = {"line": st.line_chart, "bar": st.bar_chart, "scatter": st.scatter_chart}

st.set_page_config(page_title="NBA D-SOS: data questions", layout="wide")
st.title("Ask the data")

paths = Paths(PROJECT_ROOT)
try:
    settings = llm.load_settings(paths)
except (FileNotFoundError, ValueError) as e:
    st.error(str(e))
    st.stop()
client = llm.make_client(settings)
st.caption(f"Model {settings.model} at {settings.base_url}. Reads reports/ and data/processed/ only.")

if st.sidebar.button("Clear conversation") or "history" not in st.session_state:
    st.session_state["history"] = []  # API messages
    st.session_state["chat"] = []  # what the page shows


def show_result(tool: str, args: dict, r: ToolResult) -> None:
    label = f"{tool}: {args.get('name', '')}" + (" (error)" if r.is_error else "")
    with st.expander(label):
        st.code(json.dumps(args, ensure_ascii=False, indent=1), language="json")
        if r.table is not None:
            st.dataframe(r.table, hide_index=True, width="stretch")
        else:
            st.text(r.text[:3000])
    if r.chart is not None and r.table is not None:
        CHARTS[r.chart["kind"]](r.table, x=r.chart["x"], y=r.chart["y"])


for entry in st.session_state["chat"]:
    with st.chat_message(entry["role"]):
        st.markdown(entry["text"])
        for c in entry.get("calls", []):
            show_result(c.tool, c.args, c.result)

if question := st.chat_input("e.g. Which teams had the hardest remaining schedule in 2025-26?"):
    st.session_state["chat"].append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Querying the tables..."):
                ans = llm.ask(client, settings, paths, st.session_state["history"], question)
        except anthropic.APIError as e:  # API or network failure: show it, keep the conversation
            st.session_state["chat"].pop()
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
        st.markdown(ans.text)
        for c in ans.calls:
            show_result(c.tool, c.args, c.result)
    st.session_state["history"] = ans.messages
    st.session_state["chat"].append({"role": "assistant", "text": ans.text, "calls": ans.calls})
