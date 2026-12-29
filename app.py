"""The Editor's Desk: an AI-generated text detector built with Streamlit.

Run with:  streamlit run app.py
"""

import hashlib
import html
import math
import re
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
USE_REAL_MODEL = True                  # True = use your fine-tuned DistilBERT
MODEL_DIR = "models/distilbert_detector" if Path("models/distilbert_detector").exists() else "Derivative2005/ai-text-detector-distilbert"
MAX_LEN = 256
MIN_WORDS = 50
MAX_CHARS = 20_000
HUMAN_BELOW, AI_ABOVE = 0.50, 0.95      # verdict bands (from the threshold experiment)

SAMPLE_TEXT = (
    "I started baking bread during a long winter when the days felt identical. The first loaf "
    "came out flat and dense, and honestly I almost gave up right there. My grandmother laughed "
    "when I called her about it and told me the dough just needed more patience than I had.\n\n"
    "Bread making is a process that combines science and art in equal measure. Understanding the "
    "role of hydration, fermentation, and gluten development is essential for achieving consistent "
    "results. Furthermore, environmental factors such as temperature and humidity can significantly "
    "influence the final outcome. By carefully monitoring these variables, bakers can refine their "
    "technique and produce high-quality loaves.\n\n"
    "These days I bake every Sunday. Some loaves are still lopsided, but the kitchen smells "
    "incredible and my neighbors have stopped pretending they don't want a slice."
)

st.set_page_config(page_title="Who wrote this? | The Editor's Desk", page_icon="✒️", layout="wide")


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
def load_css(path: str = "styles.css") -> None:
    css = (Path(__file__).parent / path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def show_html(markup: str) -> None:
    """Render HTML without Markdown treating indented lines as code blocks."""
    flat = "".join(line.strip() for line in markup.splitlines())
    st.markdown(flat, unsafe_allow_html=True)


def esc(text: str) -> str:
    """Escape user text for HTML, and stop '$' from triggering Streamlit's math rendering."""
    return html.escape(text).replace("$", "&#36;")


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def split_sentences(text: str):
    """Return a list of (paragraph_index, sentence) pairs."""
    out = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    for p_idx, para in enumerate(paragraphs):
        para = re.sub(r"\s+", " ", para)
        for sent in re.split(r"(?<=[.!?…])[\"”’)]?\s+(?=[\"“‘(A-Z0-9])", para):
            if sent.strip():
                out.append((p_idx, sent.strip()))
    return out


def clean2(t: str) -> str:
    """Same cleaning the model was trained with."""
    t = re.sub(r"_?url_\d+_?", " ", t, flags=re.I)
    t = re.sub(r"\bcan not\b", "cannot", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()


def verdict_for(score: float):
    if score >= AI_ABOVE:
        return "Likely AI", "v-ai", "Reads strongly like machine-generated text."
    if score >= HUMAN_BELOW:
        return "Uncertain", "v-mid", "Some machine-like patterns, but not enough to be confident."
    return "Likely human", "v-human", "Reads more like the human writing the model learned from."


def band_class(score: float) -> str:
    if score >= 0.70:
        return "high"
    if score >= 0.40:
        return "mid"
    return "low"


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _mock_sentence_score(sentence: str) -> float:
    """Deterministic stand-in: long, formal, impersonal sentences score higher."""
    words = re.findall(r"[A-Za-z']+", sentence)
    if not words:
        return 0.1
    avg_len = sum(len(w) for w in words) / len(words)
    long_share = sum(len(w) >= 8 for w in words) / len(words)
    personal = sum(w.lower() in {"i", "me", "my", "we", "honestly", "lol", "kinda", "gonna", "pretty"}
                   for w in words) / len(words)
    contractions = sum("'" in w for w in words) / len(words)
    jitter = int(hashlib.md5(sentence.encode()).hexdigest()[:6], 16) / 0xFFFFFF - 0.5
    z = (avg_len - 4.7) * 1.4 + long_share * 5 - personal * 9 - contractions * 12 + jitter * 1.2
    return 1 / (1 + math.exp(-z))


@st.cache_resource(show_spinner=False)
def _load_model():
    import torch  # noqa: F401  (imported lazily so the mock runs without torch)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


def _model_scores(texts):
    import torch
    tokenizer, model = _load_model()
    scores = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tokenizer([clean2(t) for t in texts[i:i + 32]], truncation=True,
                            max_length=MAX_LEN, padding=True, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, dim=1)[:, 1]
            scores.extend(probs.tolist())
    return scores


def analyze_text(text: str) -> dict:
    """Return {"overall": float, "sentences": [{"text", "score", "para"}]}.

    Scores are the probability (0 to 1) that the text was written by AI.
    Swap the mock for your model by setting USE_REAL_MODEL = True above.
    """
    pairs = split_sentences(text)
    sentences = [s for _, s in pairs]

    if USE_REAL_MODEL:
        # Occlusion: how much does the overall score change when each sentence is removed?
        # Scoring sentences alone fails because the model rates any short text as human.
        overall = _model_scores([text])[0]
        if len(sentences) < 2:
            sent_scores = [overall] * len(sentences)
        else:
            without = [" ".join(sentences[:i] + sentences[i + 1:]) for i in range(len(sentences))]
            drops = [overall - p for p in _model_scores(without)]
            mean_drop = sum(drops) / len(drops)  # cancels the "shorter text looks more human" effect
            sent_scores = [min(max(overall + (d - mean_drop), 0.0), 1.0) for d in drops]
    else:
        time.sleep(0.6)  # lets the loading state show while using mock scores
        sent_scores = [_mock_sentence_score(s) for s in sentences]
        weights = [max(len(s.split()), 1) for s in sentences]
        overall = sum(w * sc for w, sc in zip(weights, sent_scores)) / sum(weights)

    return {
        "overall": float(overall),
        "sentences": [{"para": p, "text": s, "score": float(sc)}
                      for (p, s), sc in zip(pairs, sent_scores)],
    }


# ---------------------------------------------------------------------------
# HTML builders
# ---------------------------------------------------------------------------
def manuscript_html(result: dict) -> str:
    paras = {}
    for i, s in enumerate(result["sentences"]):
        score = s["score"]
        alpha = 0.05 + 0.9 * score ** 1.6   # faint for human-like text, strong for AI-like
        tip = f"Sentence {i + 1} · {score:.0%} AI-like"
        span = (f'<span class="s {band_class(score)}" tabindex="0" style="--a:{alpha:.2f};--i:{i}" '
                f'data-tip="{tip}" aria-label="{tip}">{esc(s["text"])}</span>')
        paras.setdefault(s["para"], []).append(span)
    body = "".join(f"<p>{' '.join(spans)}</p>" for spans in paras.values())
    legend = (
        '<div class="legend">'
        '<span><i class="k1"></i>Reads human</span>'
        '<span><i class="k2"></i>Mixed (dotted underline)</span>'
        '<span><i class="k3"></i>AI-like (solid underline)</span>'
        '</div>'
    )
    return f'<div class="manuscript">{body}</div>{legend}'


def score_html(result: dict, n_words: int) -> str:
    score = result["overall"]
    label, cls, explain = verdict_for(score)
    sents = result["sentences"]
    flagged = sum(s["score"] >= 0.70 for s in sents)
    pct = round(score * 100)
    pct_text = "&lt;1" if score < 0.005 else ("&gt;99" if score > 0.995 else str(pct))
    return f"""
    <div class="score">
      <div class="kicker">AI probability</div>
      <div class="big">{pct_text}<sup>%</sup></div>
      <div class="caption">chance this text was written by AI</div>
      <div class="verdict {cls}"><span class="tag">Verdict</span>{label}</div>
      <p class="explain">{explain}</p>
      <div class="scale" role="img" aria-label="Score {pct} percent on a scale from likely human to likely AI">
        <div class="track"><div class="z1"></div><div class="z2"></div><div class="z3"></div></div>
        <div class="pin" style="left:{score * 100:.1f}%"></div>
        <div class="labels"><span>0 · Human</span><span>50</span><span>95 · AI</span></div>
      </div>
      <div class="disclaimer">This is an estimate. Detectors can be wrong, so don't treat it as proof.</div>
      <div class="facts">
        <div><span>Words</span><span>{n_words:,}</span></div>
        <div><span>Sentences</span><span>{len(sents)}</span></div>
        <div><span>AI-like sentences</span><span>{flagged} of {len(sents)}</span></div>
      </div>
    </div>
    """


def strip_html(result: dict) -> str:
    bars = []
    for i, s in enumerate(result["sentences"]):
        h = max(s["score"] * 100, 3)
        bars.append(f'<div class="bar {band_class(s["score"])}" style="--h:{h:.1f}%;--i:{i}" '
                    f'data-tip="#{i + 1} · {s["score"]:.0%}" aria-label="Sentence {i + 1}: {s["score"]:.0%}"></div>')
    n = len(result["sentences"])
    return f"""
    <div class="strip-wrap">
      <div class="strip" role="img" aria-label="AI-likeness of each sentence, in order">
        <div class="line50"><span>50%</span></div>{''.join(bars)}
      </div>
      <div class="strip-axis"><span>Sentence 1</span><span>Sentence {n}</span></div>
    </div>
    """


def report_text(result: dict, n_words: int) -> str:
    label, _, explain = verdict_for(result["overall"])
    lines = [
        "# The Editor's Desk: AI-text report",
        f"Generated {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"**AI probability:** {result['overall']:.0%}",
        f"**Verdict:** {label}. {explain}",
        f"**Words:** {n_words} · **Sentences:** {len(result['sentences'])}",
        "",
        "> This is an estimate. Detectors can be wrong, so don't treat it as proof.",
        "",
        "## Sentence by sentence",
        "",
        "| # | AI-like | Sentence |",
        "|---|---|---|",
    ]
    for i, s in enumerate(result["sentences"], 1):
        lines.append(f"| {i} | {s['score']:.0%} | {s['text'].replace('|', '/')} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# State and callbacks
# ---------------------------------------------------------------------------
for key, default in {"text_input": "", "result": None, "error": None, "analyzed_words": 0}.items():
    st.session_state.setdefault(key, default)


def use_sample():
    st.session_state.text_input = SAMPLE_TEXT
    st.session_state.error = None


def load_upload():
    file = st.session_state.get("upload")
    if file is None:
        return
    try:
        st.session_state.text_input = file.getvalue().decode("utf-8")
        st.session_state.error = None
    except UnicodeDecodeError:
        st.session_state.error = "That file couldn't be read. Please upload a plain-text (.txt or .md) file."


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
load_css()

show_html("""
<div class="masthead"><span>The Editor's Desk</span><span>AI-text detector · DistilBERT</span></div>
<h1 class="headline">Who wrote this?</h1>
<p class="dek">Paste a passage and we'll mark it up like an editor, sentence by sentence, showing where it reads human and where it reads machine-made.</p>
""")

with st.container(key="sheet"):
    tab_paste, tab_upload = st.tabs(["Paste text", "Upload file"])
    with tab_paste:
        st.text_area("Your text", key="text_input", height=260, label_visibility="collapsed",
                     placeholder="Paste at least 50 words: an essay, an email, a paragraph you're unsure about...")
    with tab_upload:
        st.file_uploader("Upload a .txt or .md file", type=["txt", "md"], key="upload",
                         on_change=load_upload, label_visibility="collapsed")
        show_html('<p class="upload-note">The file\'s text is placed in the <b>Paste text</b> tab, where you can review or edit it.</p>')

    text = st.session_state.text_input
    n_words = len(text.split())
    c_meta, c_sample, c_go = st.columns([3.2, 1.3, 1.5], vertical_alignment="center")
    with c_meta:
        hint = " · the overall score reads the first ~200 words" if n_words > 200 and USE_REAL_MODEL else ""
        need = f" · {MIN_WORDS - n_words} more needed" if 0 < n_words < MIN_WORDS else ""
        show_html(f'<div class="meta"><b>{n_words:,}</b> words{need}{hint}</div>')
    with c_sample:
        st.button("Try a sample", on_click=use_sample, use_container_width=True)
    with c_go:
        analyze = st.button("Analyze text", type="primary", use_container_width=True)

show_html('<p class="scope">Trained on question-and-answer writing from early-2023 ChatGPT. Less reliable on stories, poems, and text from newer AI models.</p>')
error_slot = st.empty()
results_slot = st.empty()   # one slot for empty, loading and result states, so they replace each other

if analyze:
    if n_words < MIN_WORDS:
        st.session_state.error = (f"Please add a little more text. We need at least {MIN_WORDS} words "
                                  f"to make a fair estimate; you have {n_words}.")
    elif len(text) > MAX_CHARS:
        st.session_state.error = f"That's a long one. Please keep it under {MAX_CHARS:,} characters."
    else:
        st.session_state.error = None
        error_slot.empty()
        results_slot.markdown(
            '<div class="loading" role="status"><div class="msg">Reading your text...</div>'
            '<div class="ln"></div><div class="ln"></div><div class="ln"></div><div class="ln"></div></div>',
            unsafe_allow_html=True)
        try:
            st.session_state.result = analyze_text(text)
            st.session_state.analyzed_words = n_words
        except Exception as exc:  # show a designed error instead of a stack trace
            st.session_state.result = None
            st.session_state.error = f"Something went wrong while reading the text ({type(exc).__name__}). Please try again."

if st.session_state.error:
    error_slot.markdown(f'<div class="error" role="alert"><b>Hold on.</b> {esc(st.session_state.error)}</div>',
                        unsafe_allow_html=True)

result = st.session_state.result
with results_slot.container():
    if result is None:
        show_html("""
        <div class="empty">
          <div><h3>Your marked-up manuscript appears here</h3>
          <p>Each sentence gets highlighted. The stronger the marigold, the more machine-like it reads. Hover any sentence to see its score.</p></div>
          <div class="ghost"><div></div><div></div><div></div><div></div><div></div></div>
        </div>
        """)
    else:
        words = st.session_state.analyzed_words
        show_html('<div class="section-label"><span>The manuscript</span><span>Hover a sentence for its score</span></div>')
        col_doc, col_score = st.columns([2.3, 1], gap="large")
        with col_doc:
            show_html(manuscript_html(result))
        with col_score:
            show_html(score_html(result, words))

        show_html('<div class="section-label"><span>Sentence by sentence</span><span>How the score moves through the text</span></div>')
        show_html(strip_html(result))

        st.download_button("Download report", data=report_text(result, words),
                           file_name="editors-desk-report.md", mime="text/markdown", type="secondary")

show_html("""
<div class="footer"><span>The Editor's Desk · built by Ansh Kumar</span>
<span>Estimates only. Detectors are less reliable on formal writing and on non-native English.</span></div>
""")
