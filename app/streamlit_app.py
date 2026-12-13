"""Streamlit chat demo: the three required models side by side (PLAN.md §17).

Run from the project root:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from inference import (LID_LABELS, SENTIMENT_LABELS, best_device, load_frequencies,  # noqa: E402
                       load_registry, registry_path, Runner)

REGISTRY = registry_path(APP)
GLOSSARY = ROOT / "data/lexicon/render_glossary.csv"
DATA = ROOT / "data/prepared_final_aug"
MAX_HISTORY = 30

SAMPLES = {
    "Egyptian (EESA)": "الفيلم ده حلو جدًا بس النهاية كانت سيئة",
    "Haifa Franco": "el movie كانت gamda gedan",
    "Sabty mixed": "I really liked the movie بس النهاية كانت وحشة",
    "Lebanese Arabizi": "انا lesa shayf movie helwa جدآ",
}

LID_COLORS = {"AR": "#0f766e", "EN": "#1d4ed8", "NE": "#6d28d9", "OTHER": "#9a3412"}
SENTIMENT_COLORS = {"POS": "#15803d", "NEG": "#b91c1c", "NEU": "#475569"}

st.set_page_config(page_title="Cross-Lingual Code-Switching Analyzer", page_icon="🌍",
                   layout="wide")
st.markdown(
    """
    <style>
    .chip { display:inline-block; padding:.12rem .42rem; margin:.08rem .12rem .08rem 0;
            border-radius:.55rem; color:white; font-size:.92rem; line-height:1.5; }
    .card-title { font-weight:700; font-size:1.02rem; margin-bottom:.1rem; }
    .badge { display:inline-block; padding:.14rem .5rem; border-radius:.5rem; color:white;
             font-weight:700; font-size:.85rem; }
    .meta { color:#64748b; font-size:.78rem; }
    .view { margin:.12rem 0; }
    .view b { color:#334155; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading checkpoints…")
def get_runner(key: str, device: str) -> Runner:
    entries = {entry.key: entry for entry in load_registry(REGISTRY)}
    return Runner(entries[key], device=device, glossary=GLOSSARY,
                  frequencies=load_frequencies(DATA))


@st.cache_data(show_spinner=False, max_entries=256)
def card(key: str, text: str, normalized: bool, device: str) -> dict:
    try:
        return get_runner(key, device).predict(text, normalized)
    except Exception as error:  # shown inside the card, never as a traceback
        return {"key": key, "error": str(error)}


def chips(tokens: list[dict]) -> str:
    pieces = []
    for token in tokens:
        lid = token.get("lid") or "OTHER"
        color = LID_COLORS.get(lid, "#6b7280")
        name = LID_LABELS.get(lid, lid)
        if lid == "AR" and token.get("script") == "latin":
            name = "Arabic/Arabizi"
        tooltip = f"{name} · normalized: {token.get('normalized') or token['surface']}"
        if token.get("changed"):
            tooltip += " (lexicon changed)"
        pieces.append(
            f'<span class="chip" style="background:{color}" title="{html.escape(tooltip)}">'
            f'{html.escape(token["surface"])}</span>'
        )
    return "".join(pieces)


def render_card(key: str, label: str, result: dict, device: str) -> None:
    st.markdown(f'<div class="card-title">{html.escape(label)}</div>', unsafe_allow_html=True)
    if "error" in result:
        st.error(result["error"])
        return
    st.markdown(
        f'<div class="meta">{html.escape(result.get("architecture", ""))} · '
        f'{result.get("parameters", 0) / 1e6:.1f}M params · '
        f'{html.escape(result.get("description", ""))}</div>', unsafe_allow_html=True)
    st.markdown(chips(result["tokens"]), unsafe_allow_html=True)
    st.markdown(
        f'<div class="view" dir="auto"><b>{result["input_view"].title()}:</b> '
        f'{html.escape(result["normalized_text"])}</div>', unsafe_allow_html=True)

    sentiment = result.get("sentiment")
    probabilities = result.get("sentiment_probabilities") or {}
    if sentiment:
        color = SENTIMENT_COLORS.get(sentiment, "#475569")
        st.markdown(
            f'<span class="badge" style="background:{color}">{sentiment} · '
            f'{SENTIMENT_LABELS.get(sentiment, sentiment)}</span>', unsafe_allow_html=True)
    for name in ("POS", "NEU", "NEG"):
        if name in probabilities:
            st.progress(probabilities[name], text=f"{name} {probabilities[name]:.1%}")

    with st.expander("🌐 Language views (deterministic, not a model)"):
        st.caption("Built from this card's LID + the frozen lexicon. The English row is an "
                   "illustrative glossary/template, not a translation model.")
        views = result.get("views") or {}
        st.markdown(f'<div class="view" dir="auto"><b>Arabic (lexicon):</b> '
                    f'{html.escape(views.get("arabic_lexicon_only", "—"))}</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="view" dir="auto"><b>Arabic (+glossary):</b> '
                    f'{html.escape(views.get("arabic_with_glossary", "—"))}</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="view" dir="auto"><b>Arabizi:</b> '
                    f'{html.escape(views.get("arabizi", "—"))}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="view" dir="auto"><b>English (illustrative):</b> '
                    f'{html.escape(views.get("english_glossary", "—"))}</div>',
                    unsafe_allow_html=True)

    st.caption(f"⏱ {result['latency_ms']:.0f} ms · {device} · "
               f"{len(result['tokens'])} tokens")


def availability() -> list[tuple[str, str, bool]]:
    rows = []
    for entry in load_registry(REGISTRY):
        ok = all(path.exists() for path in entry.checkpoints)
        rows.append((entry.key, entry.label, ok))
    return rows


# --- sidebar -----------------------------------------------------------------
device = best_device()
with st.sidebar:
    st.header("Settings")
    view = st.radio("Input view", ("Normalized (main matrix)", "Raw"), index=0)
    normalized = view.startswith("Normalized")
    st.caption(f"Device: `{device}` · registry: `{REGISTRY.name}`")

    st.subheader("Try a sample")
    for name, sample in SAMPLES.items():
        if st.button(name, use_container_width=True):
            st.session_state.pending = sample

    st.subheader("Checkpoints")
    for key, label, ok in availability():
        st.markdown(f"{'🟢' if ok else '🔴'} {label}")

    st.divider()
    if st.button("Reload models", use_container_width=True):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
    st.caption("Checkpoints are never committed. Set CODESWITCH_REGISTRY or add "
               "app/registry.local.json to point at Drive/local weights.")

# --- state -------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
pending = st.session_state.pop("pending", None)
if pending:
    st.session_state.messages.append(pending)

st.title("🌍 Cross-Lingual Code-Switching Analyzer")
st.caption("Scratch Transformer · XLM-R (separate) · XLM-R (shared encoder) — same post, "
           "three outputs. LID + sentiment are learned; the language views are deterministic "
           "post-processing.")

entries = load_registry(REGISTRY)
for text in st.session_state.messages:
    with st.chat_message("user"):
        st.markdown(f'<div dir="auto">{html.escape(text)}</div>', unsafe_allow_html=True)
    with st.chat_message("assistant"):
        columns = st.columns(len(entries), gap="large")
        for column, entry in zip(columns, entries, strict=True):
            with column:
                render_card(entry.key, entry.label, card(entry.key, text, normalized, device),
                            device)

prompt = st.chat_input("Type an Egyptian, Franco, English, or Lebanese Arabizi post…")
if prompt:
    st.session_state.messages.append(prompt)
    st.session_state.messages = st.session_state.messages[-MAX_HISTORY:]
    st.rerun()
