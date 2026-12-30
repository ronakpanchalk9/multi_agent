"""Streamlit chat interface for the existing main agent."""

from collections.abc import Mapping
from contextlib import contextmanager, redirect_stdout
import csv
from functools import wraps
import json
import os
from pathlib import Path
import subprocess
import sys

from langchain_core.messages import AIMessage, HumanMessage

PROJECT_ROOT = Path(__file__).resolve().parent
AGENT_DIRECTORY = PROJECT_ROOT / "agents"

SPECIALISTS = (
    {
        "name": "Data Lake Agent",
        "description": "Manage buckets, files, and directories.",
        "style": "lake",
        "icon": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12v7c0 1.7 3.6 3 8 3s8-1.3 8-3v-7"/>',
    },
    {
        "name": "Insights Analyst",
        "description": "Analyze data and uncover trends.",
        "style": "insights",
        "icon": '<path d="M4 20h16M7 16v-5M12 16V7M17 16V4"/>',
    },
    {
        "name": "Web Research Agent",
        "description": "Find and summarize web information.",
        "style": "web",
        "icon": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.5 2.5 4 5.5 4 9s-1.5 6.5-4 9c-2.5-2.5-4-5.5-4-9s1.5-6.5 4-9Z"/>',
    },
)

STARTERS = (
    ("List data lake buckets", "List the available data lake buckets."),
    ("Analyze bookings", "Analyze booking trends in ../uploads/bookings.csv."),
    ("Research logistics news", "Find recent news about logistics technology."),
)

STYLES = """
<style>
    .stApp { color: #20243b; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1060px; padding-top: 2.5rem; padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] { border-right: 1px solid #e4e5ee; }
    [data-testid="stSidebarUserContent"] { padding-top: 2rem; }
    .hub-brand { display: flex; align-items: center; gap: 12px; margin-bottom: 30px; }
    .hub-mark {
        width: 42px; height: 42px; flex: 0 0 42px; border-radius: 13px;
        display: grid; place-items: center; color: white;
        background: linear-gradient(135deg, #6138d8, #8b5cf6);
        box-shadow: 0 4px 12px #6842d52b;
    }
    .hub-brand-name { font-size: 1.06rem; font-weight: 750; letter-spacing: -.035em; }
    .hub-muted { color: #626a83; font-size: .82rem; line-height: 1.5; }
    .hub-section-label {
        color: #626a83; font-size: .72rem; font-weight: 750;
        letter-spacing: .12em; text-transform: uppercase; margin: 0 0 12px;
    }
    .hub-agent {
        display: flex; gap: 11px; align-items: flex-start; padding: 13px 11px;
        border: 1px solid #e4e5ee; border-radius: 14px; background: #fff;
        margin: 0 0 9px;
    }
    .hub-icon {
        width: 34px; height: 34px; flex: 0 0 34px; border-radius: 10px;
        display: grid; place-items: center;
    }
    .hub-icon.lake { color: #5c36cf; background: #eee8ff; }
    .hub-icon.insights { color: #a44b08; background: #fff0df; }
    .hub-icon.web { color: #087b77; background: #dff5f0; }
    .hub-agent-name { color: #242840; font-size: .89rem; font-weight: 700; line-height: 1.4; }
    .hub-agent-desc { color: #626a83; font-size: .78rem; line-height: 1.4; margin-top: 3px; }
    .hub-hero {
        position: relative; isolation: isolate; overflow: hidden; text-align: center;
        border: 1px solid #ddd2fa; border-radius: 26px; padding: 38px 24px;
        margin-bottom: 15px;
        background: radial-gradient(ellipse at 50% 110%, #d9c8ff 0%, transparent 58%),
                    linear-gradient(125deg, #fff 0%, #f9f6ff 42%, #e8ddff 100%);
        box-shadow: 0 8px 28px #5735a415;
    }
    .hub-hero::before, .hub-hero::after {
        content: ""; position: absolute; z-index: -1; width: 210px; height: 210px;
        border: 1px solid #9368ed35; border-radius: 50%; pointer-events: none;
        box-shadow: 0 0 0 18px #a17af00b, 0 0 0 36px #a17af00a;
    }
    .hub-hero::before { left: -100px; bottom: -100px; }
    .hub-hero::after {
        right: -90px; top: -100px;
    }
    .hub-eyebrow {
        display: inline-flex; align-items: center; gap: 7px; padding: 5px 10px;
        background: #e9e2ff; color: #5432b5; border-radius: 999px;
        font-size: .73rem; font-weight: 700; letter-spacing: .025em;
    }
    .hub-dot { width: 7px; height: 7px; border-radius: 50%; background: #7149dd; }
    .hub-hero h1 {
        font-family: "Avenir Next", "Segoe UI", sans-serif;
        font-size: clamp(3rem, 7vw, 5.25rem); line-height: 1.05;
        letter-spacing: -.075em; color: #592bc2; margin: 14px 0 10px; font-weight: 800;
        background: linear-gradient(110deg, #42208f 15%, #8151e8 48%, #5530b7 82%);
        -webkit-background-clip: text; background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hub-hero p {
        color: #535b76; margin: 0 auto; font-size: 1rem; line-height: 1.55; max-width: 650px;
    }
    .hub-start-title { font-size: 1.15rem; font-weight: 720; letter-spacing: -.025em; margin: 12px 0 2px; }
    .hub-start-caption { color: #626a83; font-size: .88rem; margin-bottom: 5px; }
    [data-testid="stMain"] [data-testid="stButton"] > button {
        border: 1px solid #dedbea; background: #fff; color: #403473;
        border-radius: 12px; min-height: 45px; font-weight: 600;
        box-shadow: 0 2px 6px #30206508;
    }
    [data-testid="stMain"] [data-testid="stButton"] > button:hover {
        border-color: #7954df; color: #5432b5; background: #f4f0ff;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid #e4e5ee; border-radius: 16px;
        background: #fff; padding: 16px; margin-bottom: 10px;
    }
    [data-testid="stChatInput"] { border-radius: 16px; }
</style>
"""


def _sidebar(st) -> None:
    with st.sidebar:
        st.markdown(
            '<div class="hub-brand"><div class="hub-mark">'
            '<svg width="25" height="25" viewBox="0 0 24 24" fill="none" '
            'stroke="currentColor" stroke-width="1.8" stroke-linecap="round">'
            '<circle cx="12" cy="12" r="3"/><circle cx="5" cy="5" r="2"/>'
            '<circle cx="19" cy="5" r="2"/><circle cx="12" cy="20" r="2"/>'
            '<path d="m7 7 3 3m7-3-3 3m-2 5v3"/></svg></div>'
            '<div><div class="hub-brand-name">RawNex</div>'
            '<div class="hub-muted">Agent workspace</div></div></div>'
            '<div class="hub-section-label">Available agents</div>',
            unsafe_allow_html=True,
        )
        for agent in SPECIALISTS:
            st.markdown(
                f'<div class="hub-agent"><div class="hub-icon {agent["style"]}">'
                '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" '
                'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
                f'stroke-linejoin="round">{agent["icon"]}</svg></div>'
                f'<div><div class="hub-agent-name">{agent["name"]}</div>'
                f'<div class="hub-agent-desc">{agent["description"]}</div></div></div>',
                unsafe_allow_html=True,
            )
        st.divider()
        st.caption("Each query is sent independently to the main agent.")
        st.caption("Data lake requests can modify or delete files. Review queries before sending.")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


def _message_text(content: object) -> str:
    """Read text from either a plain message or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block if isinstance(block, str) else block["text"]
            for block in content
            if isinstance(block, str)
            or (
                isinstance(block, Mapping)
                and block.get("type") in ("text", "output_text")
                and isinstance(block.get("text"), str)
            )
        )
    return ""


def _final_answer(result: object) -> str:
    """Find the final assistant answer in the main agent's nested response."""
    if isinstance(result, AIMessage):
        return "" if result.tool_calls else _message_text(result.content)
    if isinstance(result, Mapping):
        if result.get("role") == "assistant" or result.get("type") == "ai":
            return "" if result.get("tool_calls") else _message_text(result.get("content"))
        messages = result.get("messages", [])
        if isinstance(messages, list):
            for message in reversed(messages):
                answer = _final_answer(message)
                if answer:
                    return answer
    return ""


def _invoke_agent(query: str) -> str:
    from agents.main_agent import main_agent

    result = main_agent.invoke(
        {"messages": [HumanMessage(content=query)], "route": "pseudo"}
    )
    answer = _final_answer(result)
    if not answer:
        raise ValueError("The agent returned no final text answer.")
    return answer


def _ask_agent(query: str) -> str:
    # The analyst expects ../uploads relative to the agents directory.
    # A separate process keeps this working directory local to each request.
    process = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "frontend.py"), "--agent-worker"],
        input=json.dumps(query),
        cwd=AGENT_DIRECTORY,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if process.returncode != 0:
        raise RuntimeError("The agent process exited unexpectedly.")
    try:
        response = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("The agent process returned an invalid response.") from exc
    if "error" in response:
        raise RuntimeError(response["error"])
    return response["answer"]


def _has_semicolon_header(source, encoding: str) -> bool:
    """Check the first line without consuming a seekable input stream."""
    try:
        if isinstance(source, (str, os.PathLike)):
            with open(source, encoding=encoding, newline="") as handle:
                line = handle.readline()
        else:
            position = source.tell()
            try:
                line = source.readline()
            finally:
                source.seek(position)
        if isinstance(line, bytes):
            line = line.decode(encoding)
        semicolon_fields = next(csv.reader([line], delimiter=";"))
        comma_fields = next(csv.reader([line], delimiter=","))
        return len(semicolon_fields) > 1 and len(comma_fields) == 1
    except (AttributeError, OSError, ValueError, UnicodeError, csv.Error, StopIteration):
        return False


@contextmanager
def _csv_separator_fallback():
    """Retry comma parsing with a semicolon for semicolon-delimited CSVs."""
    import pandas as pd

    original_read_csv = pd.read_csv

    @wraps(original_read_csv)
    def read_csv_with_fallback(filepath_or_buffer, *args, **kwargs):
        source = filepath_or_buffer
        position = None
        if not isinstance(source, (str, os.PathLike)):
            try:
                position = source.tell()
            except (AttributeError, OSError, ValueError):
                pass
        try:
            return original_read_csv(source, *args, **kwargs)
        except pd.errors.ParserError:
            if (
                kwargs.get("sep", ",") not in (",", None)
                or kwargs.get("delimiter") is not None
                or kwargs.get("dialect") is not None
            ):
                raise
            if not isinstance(source, (str, os.PathLike)):
                if position is None:
                    raise
                try:
                    source.seek(position)
                except (AttributeError, OSError, ValueError):
                    raise
            if not _has_semicolon_header(source, kwargs.get("encoding") or "utf-8-sig"):
                raise
            return original_read_csv(source, *args, **{**kwargs, "sep": ";"})

    # This runs only in the per-request worker process.
    pd.read_csv = read_csv_with_fallback
    try:
        yield
    finally:
        pd.read_csv = original_read_csv


def _agent_worker() -> None:
    query = json.load(sys.stdin)
    try:
        # Agent nodes print progress. Keep stdout reserved for the response.
        with redirect_stdout(sys.stderr), _csv_separator_fallback():
            answer = _invoke_agent(query)
        response = {"answer": answer}
    except Exception as exc:
        response = {"error": str(exc)}
    print(json.dumps(response, ensure_ascii=False))


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="RawNex", page_icon="🌐", layout="wide")
    st.markdown(STYLES, unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    _sidebar(st)
    st.markdown(
        '<section class="hub-hero">'
        '<div class="hub-eyebrow"><span class="hub-dot"></span>'
        '1 orchestrator · 3 specialists</div>'
        '<h1>RawNex</h1>'
        '<p>Ask a question and the main agent will route it to the right specialist '
        'for data lake operations, insights, or web research.</p></section>',
        unsafe_allow_html=True,
    )

    starter_query = None
    if not st.session_state.chat_history:
        st.markdown(
            '<div class="hub-start-title">Explore the workspace</div>'
            '<div class="hub-start-caption">Choose a starter query or write your own below.</div>',
            unsafe_allow_html=True,
        )
        for column, (label, prompt) in zip(st.columns(3), STARTERS):
            with column:
                if st.button(label, use_container_width=True):
                    starter_query = prompt

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    query = st.chat_input("Ask RawNex") or starter_query
    if query and query.strip():
        query = query.strip()
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Running the agent..."):
                    answer = _ask_agent(query)
            except Exception as exc:
                answer = f"Agent request failed: {exc}"
                st.error(answer)
            else:
                st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    if "--agent-worker" in sys.argv:
        _agent_worker()
    else:
        main()
