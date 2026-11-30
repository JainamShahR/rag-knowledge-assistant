"""
Headless UI tests with Streamlit's AppTest (no browser needed).
Run: python -m tests.test_app        (needs Ollama running)

Covers: Ollama not running, no index yet, a PDF without extractable text,
a normal question with sources, and that two users' sessions are isolated.
AppTest can't simulate file uploads, so tests use the "include sample PDFs
from data/" checkbox with DATA_DIR pointed at a temporary folder.
"""

import shutil
import tempfile
import time
from pathlib import Path
from unittest import mock

import pymupdf
from streamlit.testing.v1 import AppTest

import src.config
import src.rag


def new_app() -> AppTest:
    return AppTest.from_file("../app.py", default_timeout=600)  # path relative to this file


def build_with_samples(folder: Path) -> AppTest:
    """Start a session, tick 'include sample PDFs', click 'Build index'."""
    with mock.patch.object(src.config, "DATA_DIR", folder):
        at = new_app().run()
        at.sidebar.checkbox[0].check().run()
        at.sidebar.button[0].click().run()  # "Build index"
    return at


def test_ollama_not_running():
    with mock.patch.object(src.rag, "list_ollama_models", side_effect=ConnectionError("down")):
        at = new_app().run()
    assert any("Ollama is not running" in e.value for e in at.sidebar.error)
    print("✔ Ollama down -> sidebar error shown")


def test_no_index():
    at = new_app().run()
    at.chat_input[0].set_value("anything").run()
    assert any("No index yet" in w.value for w in at.warning)
    print("✔ no index -> warning shown")


def test_pdf_without_text():
    folder = Path(tempfile.mkdtemp())
    doc = pymupdf.open()
    doc.new_page().draw_rect(pymupdf.Rect(50, 50, 300, 300), fill=(0, 0, 0))  # only a shape, no text
    doc.save(folder / "scanned.pdf")
    try:
        at = build_with_samples(folder)
        assert any("no extractable text" in w.value for w in at.sidebar.warning)
        assert "store" not in at.session_state
        print("✔ text-less PDF -> skipped with warning, no index created")
    finally:
        shutil.rmtree(folder)


def test_question_and_session_isolation():
    folder = Path(tempfile.mkdtemp())
    shutil.copy(src.config.DATA_DIR / "2.pdf", folder)
    try:
        user_a = build_with_samples(folder)
        assert any("Your index: 2.pdf" in c.value for c in user_a.sidebar.caption)

        user_a.chat_input[0].set_value("What is DataMind and what challenges does it tackle?").run()
        answer = user_a.chat_message[1]
        text = answer.markdown[0].value
        assert "datamind" in text.lower(), text  # model varies casing: DataMind / DATAMIND / DataMIND
        assert answer.expander[0].label == "Sources (4)"
        print("✔ normal question:", text[:150].replace("\n", " "), "...")
        print("  ", [c.value for c in answer.caption if "⏱" in c.value][0])

        # A second, independent session must NOT see user A's index.
        user_b = new_app().run()
        user_b.chat_input[0].set_value("What is DataMind?").run()
        assert any("No index yet" in w.value for w in user_b.warning)
        print("✔ session isolation -> user B cannot query user A's documents")
    finally:
        shutil.rmtree(folder)


if __name__ == "__main__":
    for test in (test_ollama_not_running, test_no_index, test_pdf_without_text,
                 test_question_and_session_isolation):
        start = time.perf_counter()
        test()
        print(f"   ({time.perf_counter() - start:.1f}s)")
