"""Streamlit page for the spam classifier: paste an email, see the verdict.

Run from the repo root, after training the model:
    streamlit run app.py
"""

import html
from pathlib import Path

import streamlit as st

from src.predict import MODEL_PATH, classify
from src.preprocess import clean_text

STYLE = Path(__file__).parent / "static" / "style.css"
SCORE_RANGE = 2.0  # the score line is drawn from -2 to +2

EXAMPLES = {
    "Disguised spam": (
        "You are a W1NNER!!!\n\n"
        "Congratulations! You have w0n a FR3E prize. Cl1ck here to claim your "
        "c.a.s.h now: http://claim-prize.example.com\n\n"
        "No cred1t check. Offer ends today!!!"
    ),
    "Ordinary email": (
        "Re: kernel upgrade problem\n\n"
        "On Tuesday I wrote that the new kernel would not boot on my laptop. It "
        "turned out the module for the network card was missing, so I rebuilt it "
        "with the old config and it works now. Has anyone else seen this with the "
        "latest release?"
    ),
}


def use_example(name: str) -> None:
    st.session_state.email_text = EXAMPLES[name]


def score_line(score: float) -> str:
    """The SVM margin as a bar growing left (ham) or right (spam) from 0."""
    width = min(abs(score) / SCORE_RANGE, 1) * 50
    left = 50 if score > 0 else 50 - width
    return (
        f'<div class="score-line"><i style="left:{left:.1f}%;width:{width:.1f}%"></i><b></b></div>'
        '<div class="score-ends"><span>ham</span><span>0</span><span>spam</span></div>'
    )


def cleaned_text_html(text: str) -> str:
    """The text the model sees, with misspelling markers highlighted."""
    return " ".join(
        f"<mark>{html.escape(tok)}</mark>" if tok.startswith("obfuscated_") else html.escape(tok)
        for tok in clean_text(text).split()
    )


def show_verdict(text: str) -> None:
    if not text.strip():
        with st.container(key="verdict_idle"):
            st.html(
                '<p class="verdict-context">No email classified yet</p>'
                '<div class="verdict-word">Ready</div>'
            )
        return

    label, score = classify(text)
    word = "Spam" if label == "spam" else "Not spam"
    word_class = "verdict-word" if label == "spam" else "verdict-word long"
    with st.container(key=f"verdict_{label}"):
        st.html(f'<p class="verdict-context">This email is</p><div class="{word_class}">{word}</div>')
        with st.container(key="score"):
            st.metric("Decision score (SVM margin, above 0 is spam)", f"{score:+.3f}")
            st.html(score_line(score))
        st.html(
            '<p class="reads-title">What the model reads</p>'
            f'<p class="reads">{cleaned_text_html(text)}</p>'
        )


st.set_page_config(page_title="Spam classifier", page_icon="\u2709\ufe0f", layout="wide")
st.html(STYLE)

with st.container(key="page"):
    left, right = st.columns([5, 7])

with left, st.container(key="panel"):
    st.title("Spam classifier")
    st.caption(
        "Paste an email. A linear SVM on TF-IDF word vectors decides whether it is spam, "
        "after undoing disguised words such as fr3e and c.a.s.h. This is a demo trained on emails "
        "mostly from 2002, so it can misjudge modern ones. Text you paste is not saved."
    )
    if not MODEL_PATH.exists():
        st.error("No trained model found. Run `python -m src.train` first.")
        st.stop()

    for col, name in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        col.button(name, on_click=use_example, args=(name,), width="stretch")

    with st.form("email_form"):
        email_text = st.text_area("Email text", key="email_text", height=330)
        submitted = st.form_submit_button("Classify email", type="primary", width="stretch")

with right:
    show_verdict(email_text if submitted else "")
