"""Streamlit UI: paste text or upload .md/.txt to find NHS names.

Inference runs in a separate process so PyTorch cannot segfault Streamlit on macOS.
Uploads are stored separately from the paste box (avoids Streamlit crashes on .md files).
"""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import streamlit as st

from result_filters import (
    clean_document_text,
    dedupe_unique_names,
    filter_entities,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "models" / "nhs_bert_ner"
DEFAULT_KB = PROJECT_ROOT / "NHS_KB.xlsx"
INFER_CLI = APP_DIR / "infer_cli.py"
PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
MAX_UPLOAD_CHARS = 200_000
HIGHLIGHT_CHAR_LIMIT = 40_000
SNIPPET_RADIUS = 140

SAMPLE_TEXT = """Patient Sarah Johnson attended Bradford Dct 26 after referral from primary care.

She subsequently received assessments at Bradford Dct 27 and Comm Mental Health (Nth3).

Community follow-up was coordinated by Airedale Fresh Start, and discharge planning was updated.
"""


def _entity_search_terms(entity: dict) -> list[str]:
    terms: list[str] = []
    for key in ("text", "canonical_name", "Detected as", "NHS name"):
        value = str(entity.get(key) or "").strip()
        if value and value not in terms:
            terms.append(value)
    # Prefer longer terms first for matching
    return sorted(terms, key=len, reverse=True)


def find_name_spans(text: str, names: list[str]) -> list[tuple[int, int]]:
    """Locate NHS names in text by string match (robust to offset drift)."""
    spans: list[tuple[int, int]] = []
    occupied = [False] * len(text)

    for name in sorted({n.strip() for n in names if n and n.strip()}, key=len, reverse=True):
        pattern = re.compile(re.escape(name), re.IGNORECASE)
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(occupied[start:end]):
                continue
            for idx in range(start, end):
                occupied[idx] = True
            spans.append((start, end))

    spans.sort(key=lambda item: item[0])
    return spans


def highlight_spans(text: str, spans: list[tuple[int, int]], color: str = "#b8f5c3") -> str:
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        if start < cursor or start >= len(text) or end > len(text) or start >= end:
            continue
        parts.append(html.escape(text[cursor:start]))
        parts.append(
            f"<mark style='background:{color};padding:0 2px;border-radius:3px;'>"
            f"{html.escape(text[start:end])}</mark>"
        )
        cursor = end
    parts.append(html.escape(text[cursor:]))
    return f"<pre style='white-space: pre-wrap; font-family: inherit;'>{''.join(parts)}</pre>"


def first_span_for_entity(text: str, entity: dict) -> tuple[int, int] | None:
    start = entity.get("start")
    end = entity.get("end")
    detected = str(entity.get("text") or "").strip()
    if (
        isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start < end <= len(text)
        and detected
        and text[start:end].casefold() == detected.casefold()
    ):
        return start, end

    spans = find_name_spans(text, _entity_search_terms(entity))
    return spans[0] if spans else None


def snippet_html(text: str, start: int, end: int, radius: int = SNIPPET_RADIUS) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    chunk = text[left:right]
    local_start = start - left
    local_end = end - left
    return (
        ("…" if left > 0 else "")
        + html.escape(chunk[:local_start])
        + "<mark style='background:#b8f5c3;padding:0 2px;border-radius:3px;'>"
        + html.escape(chunk[local_start:local_end])
        + "</mark>"
        + html.escape(chunk[local_end:])
        + ("…" if right < len(text) else "")
    )


def entity_row(entity: dict) -> dict:
    return {
        "NHS name": entity.get("canonical_name") or entity.get("text", ""),
        "Detected as": entity.get("text", ""),
        "Code": entity.get("code", ""),
        "Occurrences": entity.get("Occurrences", 1),
        "Confidence": entity.get("confidence", ""),
    }


def read_uploaded_file(uploaded) -> str:
    uploaded.seek(0)
    raw = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()
    if isinstance(raw, str):
        text = raw
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1", errors="replace")
    return clean_document_text(text)


def run_inference(
    text: str,
    model_dir: str,
    kb_path: str,
    min_confidence: float,
) -> dict:
    python = str(PYTHON if PYTHON.exists() else "python3")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
        text_path = Path(tmp.name)

    cmd = [
        python,
        str(INFER_CLI),
        "--text-file",
        str(text_path),
        "--model-dir",
        model_dir,
        "--kb-path",
        kb_path,
        "--min-confidence",
        str(min_confidence),
        "--no-full-kb-scan",
    ]
    env = os.environ.copy()
    env["NHS_NER_FORCE_CPU"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(APP_DIR),
            timeout=600,
            check=False,
        )
    finally:
        text_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Unknown inference error").strip()
        raise RuntimeError(err[-2000:] or f"Inference exited with code {proc.returncode}")

    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid inference output: {proc.stdout[:500]}") from exc


def render_results(result: dict, show_bio: bool, show_non_kb: bool) -> None:
    raw_confirmed = filter_entities(result.get("entities", []))
    raw_new = filter_entities(result.get("new_names", result.get("rejected", [])))
    confirmed_unique = dedupe_unique_names(raw_confirmed)
    # Keep original inference text so character offsets stay valid
    processed = result.get("text", "") or ""

    st.metric("Unique NHS names (Excel verified)", len(confirmed_unique))

    st.subheader("Found NHS names")
    st.caption("Duplicates removed — each Excel NHS service listed once.")
    if confirmed_unique:
        st.dataframe(
            [entity_row(e) for e in confirmed_unique],
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("No Excel-verified NHS names found.")

    if show_non_kb:
        st.subheader("Other model detections (not in Excel)")
        st.caption("Filtered to drop titles/people/meeting noise.")
        if raw_new:
            st.dataframe(
                [
                    {
                        "Detected": e.get("text", ""),
                        "Confidence": e.get("confidence", ""),
                    }
                    for e in dedupe_unique_names(raw_new)
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No extra detections after filtering.")

    st.subheader("Mentions in context")
    st.caption("Every listed NHS name is shown in surrounding text (green highlight).")
    if not confirmed_unique:
        st.info("No verified NHS names to highlight.")
    else:
        for entity in confirmed_unique:
            label = entity.get("canonical_name") or entity.get("text") or "NHS name"
            span = first_span_for_entity(processed, entity)
            if span is None:
                st.markdown(f"**{html.escape(str(label))}** — not found in document text")
                continue
            start, end = span
            st.markdown(
                f"**{html.escape(str(label))}** "
                f"<span style='color:#888'>(pos {start}–{end})</span><br>"
                f"<div style='padding:8px 10px;border-left:3px solid #7dcea0;"
                f"background:rgba(127,200,150,0.08);margin:4px 0 14px 0;'>"
                f"{snippet_html(processed, start, end)}</div>",
                unsafe_allow_html=True,
            )

    st.subheader("Document highlight")
    search_names: list[str] = []
    for entity in raw_confirmed:
        search_names.extend(_entity_search_terms(entity))
    all_spans = find_name_spans(processed, search_names)

    if len(processed) > HIGHLIGHT_CHAR_LIMIT:
        st.info(
            f"Document is {len(processed):,} characters — document highlight shows the first "
            f"{HIGHLIGHT_CHAR_LIMIT:,} characters. Use **Mentions in context** above for names "
            "that appear later in the file."
        )
        preview = processed[:HIGHLIGHT_CHAR_LIMIT]
        preview_spans = [(s, e) for s, e in all_spans if e <= HIGHLIGHT_CHAR_LIMIT]
        st.markdown(highlight_spans(preview, preview_spans), unsafe_allow_html=True)
    else:
        st.markdown(highlight_spans(processed, all_spans), unsafe_allow_html=True)

    if show_bio and result.get("ner_tags"):
        with st.expander("BIO tags"):
            st.json({"tokens": result.get("tokens", []), "ner_tags": result["ner_tags"]})

    with st.expander("Export JSON"):
        export = {
            "unique_nhs_names": confirmed_unique,
            "all_mentions": raw_confirmed,
            "char_count": len(processed),
        }
        st.code(json.dumps(export, indent=2, ensure_ascii=False, default=str), language="json")


def init_state() -> None:
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("loaded_upload_id", None)
    st.session_state.setdefault("upload_text", "")
    st.session_state.setdefault("upload_name", "")
    st.session_state.setdefault("paste_text", "")


def main() -> None:
    st.set_page_config(
        page_title="NHS Name Finder",
        page_icon=":material/local_hospital:",
        layout="wide",
    )
    init_state()

    st.title("NHS Name Finder")
    st.caption(
        "Paste text or upload a file. NHS names are found by the fine-tuned BERT model "
        "(inference runs in a separate process for stability on Mac)."
    )

    with st.sidebar:
        st.header("Settings")
        model_dir = st.text_input("Model path", value=str(DEFAULT_MODEL))
        kb_path = st.text_input("Knowledge base (Excel)", value=str(DEFAULT_KB))
        min_confidence = st.slider("Confidence threshold", 0.50, 0.99, 0.70, 0.01)
        show_bio = st.checkbox("Show BIO tags", value=False)
        show_non_kb = st.checkbox("Show non-KB detections", value=False)
        if st.button("Load sample text", width="stretch"):
            st.session_state["paste_text"] = SAMPLE_TEXT
            st.session_state["upload_text"] = ""
            st.session_state["upload_name"] = ""
            st.session_state["loaded_upload_id"] = None
            st.session_state["last_result"] = None

    st.subheader("Input")
    uploaded = st.file_uploader(
        "Upload a Markdown or text file",
        type=["md", "markdown", "mdx", "txt", "html", "htm"],
        key="md_uploader",
    )

    # Store upload in separate session keys — never write into the paste widget key.
    if uploaded is not None:
        upload_id = f"{uploaded.name}:{getattr(uploaded, 'size', 0)}"
        if st.session_state["loaded_upload_id"] != upload_id:
            try:
                content = read_uploaded_file(uploaded)
            except Exception as exc:
                st.error(f"Could not read upload: {exc}")
                content = ""
            if len(content) > MAX_UPLOAD_CHARS:
                st.error(
                    f"File is too large ({len(content):,} chars). "
                    f"Limit is {MAX_UPLOAD_CHARS:,}. Split the file or paste a section."
                )
                content = content[:MAX_UPLOAD_CHARS]
            st.session_state["upload_text"] = content
            st.session_state["upload_name"] = uploaded.name
            st.session_state["loaded_upload_id"] = upload_id
            st.session_state["last_result"] = None

    if st.session_state["upload_text"]:
        st.success(
            f"Loaded `{st.session_state['upload_name']}` "
            f"({len(st.session_state['upload_text']):,} characters). "
            "Click **Find NHS names** to analyze the file."
        )
        with st.expander("File preview (first 2,000 characters)"):
            st.text(st.session_state["upload_text"][:2000])
        if st.button("Clear uploaded file"):
            st.session_state["upload_text"] = ""
            st.session_state["upload_name"] = ""
            st.session_state["loaded_upload_id"] = None
            st.rerun()

    paste_text = st.text_area(
        "Or paste text here",
        height=220,
        placeholder="Paste clinical notes containing NHS service names...",
        key="paste_text",
    )

    analyze = st.button("Find NHS names", type="primary")

    # Prefer uploaded file content when present; otherwise use paste box.
    text_to_analyze = clean_document_text(
        st.session_state["upload_text"] or (paste_text or "")
    )

    if analyze:
        if not str(text_to_analyze).strip():
            st.warning("Please paste text or upload a file first.")
        elif not Path(model_dir).exists():
            st.error(f"Model not found at `{model_dir}`.")
        elif not Path(kb_path).exists():
            st.error(f"Knowledge base not found at `{kb_path}`.")
        elif not INFER_CLI.exists():
            st.error(f"Missing inference worker: `{INFER_CLI}`")
        else:
            with st.spinner(
                f"Running NHS BERT on {len(text_to_analyze):,} characters "
                "(separate process)..."
            ):
                try:
                    result = run_inference(
                        str(text_to_analyze),
                        model_dir=model_dir,
                        kb_path=kb_path,
                        min_confidence=min_confidence,
                    )
                    st.session_state["last_result"] = result
                except Exception as exc:
                    st.session_state["last_result"] = None
                    st.error("Inference failed.")
                    st.exception(exc)

    if st.session_state["last_result"] is None:
        st.info("Paste text or upload a `.md` / `.txt` file, then click **Find NHS names**.")
        return

    render_results(
        st.session_state["last_result"],
        show_bio=show_bio,
        show_non_kb=show_non_kb,
    )


if __name__ == "__main__":
    main()
