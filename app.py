"""
EmotionAI - Emotion Detection System
Streamlit front-end. All ML logic lives in predictor.py / preprocessing.py.
"""
import html
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from predictor import MAX_CHARS, EmotionPredictor

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="EmotionAI - Emotion Detection", page_icon="🧠",
                   layout="wide", initial_sidebar_state="auto")

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
EMOTIONS = {
    "joy":      {"icon": "😄", "color": "#F5A700", "desc": "Happiness, delight and contentment"},
    "sadness":  {"icon": "😢", "color": "#3B82F6", "desc": "Sorrow, loss and low mood"},
    "anger":    {"icon": "😠", "color": "#EF4444", "desc": "Frustration, irritation and rage"},
    "fear":     {"icon": "😨", "color": "#8B5CF6", "desc": "Anxiety, worry and being scared"},
    "love":     {"icon": "❤️", "color": "#EC4899", "desc": "Affection, care and warmth"},
    "surprise": {"icon": "😲", "color": "#F97316", "desc": "Shock, amazement and the unexpected"},
}
HOME, PREDICT, SAMPLES, INFO, HISTORY = ("🏠 Home", "🎯 Predict", "💬 Samples",
                                          "📊 Model Info", "🕘 History")
PAGES = [HOME, PREDICT, SAMPLES, INFO, HISTORY]

SAMPLE_SENTENCES = {
    "joy": ["I feel so happy and grateful for everything today",
            "I am thrilled that my hard work finally paid off"],
    "sadness": ["I feel lonely and miserable tonight",
                "I am heartbroken and cannot stop crying"],
    "anger": ["I am furious that they ignored my complaint again",
              "I feel irritated and fed up with this constant noise"],
    "fear": ["I am terrified of walking alone in the dark",
             "I feel anxious and worried about tomorrow's exam"],
    "love": ["I feel so much love and affection for my family",
             "I feel tender and caring towards my best friend"],
    "surprise": ["I am stunned and amazed by this unexpected news",
                 "I feel shocked that she showed up out of nowhere"],
}

# --------------------------------------------------------------------------- #
# Styling (uses translucent greys so it looks right in BOTH light and dark mode)
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
/* Font is set on the app root only, so Streamlit's own icon fonts keep working */
.stApp { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
footer { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1150px; }

.hero { padding: 2.6rem 2rem; border-radius: 24px; color: #fff; margin-bottom: 1.4rem;
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 45%, #EC4899 100%);
        box-shadow: 0 18px 50px -18px rgba(124,58,237,.65); }
.hero h1 { font-size: clamp(2rem, 5vw, 3.2rem); font-weight: 800; margin: 0; letter-spacing: -.02em; color: #fff; }
.hero .sub { font-size: clamp(1rem, 2.4vw, 1.3rem); font-weight: 500; opacity: .95; margin: .4rem 0 1rem; color: #fff; }
.hero p { max-width: 720px; line-height: 1.65; opacity: .92; margin: 0; color: #fff; }

.grid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); margin: .6rem 0 1.2rem; }
.card { border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.08); border-radius: 18px; padding: 1.1rem 1.2rem; }
.stat-val { font-size: 1.9rem; font-weight: 800; letter-spacing: -.02em; }
.stat-lbl { font-size: .82rem; opacity: .7; text-transform: uppercase; letter-spacing: .06em; }

.emo-grid { display: grid; gap: 14px; grid-template-columns: repeat(3, 1fr); margin: .6rem 0 1.2rem; }
.emo-card { border-radius: 18px; padding: 1.1rem 1rem; text-align: center; border: 1px solid var(--c);
            background: linear-gradient(160deg, var(--cs), rgba(128,128,128,.05)); transition: transform .15s ease; }
.emo-card:hover { transform: translateY(-4px); }
.emo-card .ic { font-size: 2.3rem; }
.emo-card .nm { font-weight: 700; font-size: 1.05rem; text-transform: capitalize; margin-top: .2rem; }
.emo-card .ds { font-size: .8rem; opacity: .75; margin-top: .25rem; line-height: 1.35; }

.section-title { font-size: 1.35rem; font-weight: 700; margin: 1.6rem 0 .6rem; letter-spacing: -.01em; }
.page-title { font-size: 2rem; font-weight: 800; letter-spacing: -.02em; margin-bottom: .2rem; }
.page-sub { opacity: .72; margin-bottom: 1.2rem; }

.result-card { display: flex; flex-wrap: wrap; align-items: center; gap: 1.3rem; padding: 1.5rem 1.7rem;
               border-radius: 22px; border: 2px solid var(--c); margin: 1rem 0;
               background: linear-gradient(135deg, var(--cs), rgba(128,128,128,.05));
               box-shadow: 0 14px 40px -20px var(--c); animation: pop .35s ease; }
@keyframes pop { from { opacity: 0; transform: translateY(8px) scale(.98); } to { opacity: 1; transform: none; } }
.result-emoji { font-size: 4rem; line-height: 1; }
.result-body { flex: 1 1 200px; }
.result-label { font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; opacity: .7; }
.result-emotion { font-size: clamp(1.8rem, 5vw, 2.6rem); font-weight: 800; color: var(--c); text-transform: capitalize; line-height: 1.1; }
.result-desc { opacity: .8; margin-top: .2rem; }
.result-conf { text-align: center; padding: .6rem 1.1rem; border-radius: 16px; background: rgba(128,128,128,.12); }
.conf-num { font-size: 2rem; font-weight: 800; color: var(--c); }
.conf-lbl { font-size: .75rem; opacity: .75; text-transform: uppercase; letter-spacing: .06em; }

.bar-row { display: grid; grid-template-columns: 110px 1fr 56px; align-items: center; gap: 10px; margin: 7px 0; }
.bar-name { font-weight: 600; text-transform: capitalize; font-size: .92rem; }
.bar-track { height: 12px; border-radius: 99px; background: rgba(128,128,128,.2); overflow: hidden; }
.bar-fill { height: 100%; border-radius: 99px; }
.bar-val { text-align: right; font-variant-numeric: tabular-nums; font-size: .88rem; opacity: .85; }

.hist { display: flex; gap: 14px; align-items: flex-start; padding: .9rem 1.1rem; margin-bottom: 10px;
        border-radius: 16px; border: 1px solid rgba(128,128,128,.28); border-left: 6px solid var(--c);
        background: rgba(128,128,128,.07); }
.hist .ic { font-size: 1.9rem; }
.hist .tx { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.hist .meta { font-size: .8rem; opacity: .7; margin-top: 3px; }
.badge { display: inline-block; padding: 2px 11px; border-radius: 99px; font-weight: 700; font-size: .78rem;
         color: #fff; background: var(--c); text-transform: capitalize; }

.step { display: flex; gap: 14px; margin: 10px 0; align-items: flex-start; }
.step .n { flex: 0 0 34px; height: 34px; border-radius: 50%; display: grid; place-items: center; font-weight: 800;
           color: #fff; background: linear-gradient(135deg, #4F46E5, #EC4899); }
.step .t { line-height: 1.55; }

section[data-testid="stSidebar"] .brand { font-size: 1.5rem; font-weight: 800; letter-spacing: -.02em; }
section[data-testid="stSidebar"] .tag { font-size: .8rem; opacity: .7; margin-bottom: 1rem; }
div.stButton > button { border-radius: 12px; font-weight: 600; }
textarea { border-radius: 14px !important; font-size: 1.02rem !important; }

@media (max-width: 640px) {
  .hero { padding: 1.7rem 1.2rem; }
  .result-card { padding: 1.1rem; }
  .result-emoji { font-size: 3rem; }
  .bar-row { grid-template-columns: 88px 1fr 48px; }
  .emo-grid { grid-template-columns: repeat(2, 1fr); }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def H(markup: str) -> str:
    """Flatten HTML to one line so Markdown never treats indented tags as a code block."""
    return " ".join(line.strip() for line in markup.splitlines())


def emo(name: str) -> dict:
    return EMOTIONS.get(name, {"icon": "❔", "color": "#888888", "desc": ""})


# --------------------------------------------------------------------------- #
# Load model (once per server process)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model...")
def load_predictor() -> EmotionPredictor:
    return EmotionPredictor.load(BASE_DIR)


try:
    predictor = load_predictor()
except FileNotFoundError as err:
    st.error(f"**Model files not found.** {err}")
    st.code("python train_model.py", language="bash")
    st.stop()
except Exception as err:  # corrupt pickle / version mismatch
    st.error("**The model could not be loaded.**")
    st.exception(err)
    st.info("This usually means the .pkl files were created with a different scikit-learn version. "
            "Re-run `python train_model.py` using the versions in requirements.txt, then commit the new files.")
    st.stop()

INFO_JSON = predictor.info
METRICS = INFO_JSON["metrics"]
ACCURACY_TXT = f"{METRICS['accuracy'] * 100:.2f}%"
EMOTION_NAMES = [predictor.labels[i] for i in sorted(predictor.labels)]

# --------------------------------------------------------------------------- #
# Session state + callbacks
# --------------------------------------------------------------------------- #
st.session_state.setdefault("nav", HOME)
st.session_state.setdefault("history", [])
st.session_state.setdefault("input_text", "")
st.session_state.setdefault("last_result", None)


def go(page: str):
    st.session_state.nav = page


def use_sample(sentence: str):
    st.session_state.input_text = sentence
    st.session_state.autorun = True
    st.session_state.nav = PREDICT


def clear_history():
    st.session_state.history = []


def run_prediction(text: str):
    result = predictor.analyze(text)
    st.session_state.last_result = result
    if result.ok:
        st.session_state.history.insert(0, {
            "time": datetime.now().strftime("%H:%M:%S"), "text": result.text,
            "emotion": result.emotion, "confidence": result.confidence})


# --------------------------------------------------------------------------- #
# Reusable UI pieces
# --------------------------------------------------------------------------- #
def confidence_level(p: float) -> str:
    return "High" if p >= 0.70 else "Moderate" if p >= 0.45 else "Low"


def render_result(res):
    e = emo(res.emotion)
    st.markdown(H(f"""
    <div class="result-card" style="--c:{e['color']};--cs:{e['color']}26">
      <div class="result-emoji">{e['icon']}</div>
      <div class="result-body">
        <div class="result-label">Predicted emotion</div>
        <div class="result-emotion">{html.escape(res.emotion)}</div>
        <div class="result-desc">{e['desc']}</div>
      </div>
      <div class="result-conf"><div class="conf-num">{res.confidence * 100:.1f}%</div>
        <div class="conf-lbl">{confidence_level(res.confidence)} confidence</div></div>
    </div>"""), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Probability for every emotion</div>', unsafe_allow_html=True)
    bars = ""
    for name, p in res.probabilities.items():
        c = emo(name)
        bars += (f'<div class="bar-row"><span class="bar-name">{c["icon"]} {html.escape(name)}</span>'
                 f'<div class="bar-track"><div class="bar-fill" style="width:{p * 100:.1f}%;background:{c["color"]}"></div></div>'
                 f'<span class="bar-val">{p * 100:.1f}%</span></div>')
    st.markdown(H(bars), unsafe_allow_html=True)
    st.caption("Confidence is the probability the Logistic Regression model assigns to this emotion. "
               "It is a useful guide, not a guarantee.")

    with st.expander("🔍 See how your sentence was processed"):
        st.write("**Cleaned text fed to the model:**")
        st.code(res.cleaned or "(empty)", language=None)
        st.write(f"**Words recognised by the model's vocabulary:** {res.known_words}")


def page_header(title: str, sub: str):
    st.markdown(f'<div class="page-title">{title}</div><div class="page-sub">{sub}</div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown('<div class="brand">🧠 EmotionAI</div><div class="tag">AI-Powered Emotion Detection</div>',
                unsafe_allow_html=True)
    st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
    st.divider()
    st.metric("Model test accuracy", ACCURACY_TXT)
    st.caption("Logistic Regression + TF-IDF")
    if predictor.version_mismatch:
        st.warning(f"Model was saved with scikit-learn {predictor.version_mismatch}.")
    st.caption("Tip: change Light/Dark mode from the ⋮ menu (top right) → Settings.")

page = st.session_state.nav

# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
if page == HOME:
    st.markdown(H(f"""
    <div class="hero">
      <h1>🧠 EmotionAI</h1>
      <div class="sub">AI-Powered Emotion Detection</div>
      <p>EmotionAI reads a sentence and tells you which emotion it expresses. It is powered by a
      machine-learning model (TF-IDF + Logistic Regression) trained on 16,000 labelled English
      messages, and it runs live on every sentence you type.</p>
    </div>"""), unsafe_allow_html=True)
    st.button("Try it now →", type="primary", on_click=go, args=(PREDICT,))

    ds = INFO_JSON["dataset"]
    st.markdown(H(f"""
    <div class="grid">
      <div class="card"><div class="stat-val">{ACCURACY_TXT}</div><div class="stat-lbl">Test accuracy</div></div>
      <div class="card"><div class="stat-val">{len(EMOTION_NAMES)}</div><div class="stat-lbl">Emotions detected</div></div>
      <div class="card"><div class="stat-val">{ds['rows']:,}</div><div class="stat-lbl">Training dataset size</div></div>
      <div class="card"><div class="stat-val">{INFO_JSON['vocabulary_size']:,}</div><div class="stat-lbl">Words in vocabulary</div></div>
    </div>"""), unsafe_allow_html=True)

    st.markdown('<div class="section-title">The six emotions EmotionAI understands</div>', unsafe_allow_html=True)
    cards = "".join(
        f'<div class="emo-card" style="--c:{emo(n)["color"]};--cs:{emo(n)["color"]}26">'
        f'<div class="ic">{emo(n)["icon"]}</div><div class="nm">{n}</div><div class="ds">{emo(n)["desc"]}</div></div>'
        for n in EMOTIONS if n in EMOTION_NAMES)
    st.markdown(H(f'<div class="emo-grid">{cards}</div>'), unsafe_allow_html=True)

elif page == PREDICT:
    page_header("🎯 Emotion Prediction", "Type any English sentence and let the model detect the emotion.")
    st.text_area("Your sentence", key="input_text", height=150, max_chars=MAX_CHARS,
                 placeholder="e.g. I feel so happy and grateful for everything today",
                 label_visibility="collapsed")
    clicked = st.button("Predict Emotion", type="primary", width="stretch")
    if clicked:
        run_prediction(st.session_state.input_text)
    elif st.session_state.pop("autorun", False):
        run_prediction(st.session_state.input_text)

    res = st.session_state.last_result
    if res is not None:
        if res.ok:
            render_result(res)
        else:
            st.warning(res.message)
    else:
        st.info("Enter a sentence above and press **Predict Emotion**, or pick one from **💬 Samples**.")

elif page == SAMPLES:
    page_header("💬 Sample Sentences", "Click any sentence to send it to the predictor and see the result.")
    cols = st.columns(2)
    for i, (name, sentences) in enumerate(SAMPLE_SENTENCES.items()):
        with cols[i % 2]:
            e = emo(name)
            st.markdown(f'<div class="section-title" style="color:{e["color"]}">{e["icon"]} '
                        f'{name.capitalize()}-sounding</div>', unsafe_allow_html=True)
            for j, s in enumerate(sentences):
                st.button(s, key=f"sample_{name}_{j}", on_click=use_sample, args=(s,), width="stretch")
    st.caption("These sentences are only examples - the model decides the final label, "
               "so it may occasionally disagree with the heading.")

elif page == INFO:
    page_header("📊 Model Information", "Everything below comes from the actual trained model and its test results.")
    hp = INFO_JSON["hyperparameters"]
    ds = INFO_JSON["dataset"]
    st.markdown(H(f"""
    <div class="grid">
      <div class="card"><div class="stat-lbl">Algorithm</div><div class="stat-val" style="font-size:1.25rem">Logistic Regression</div></div>
      <div class="card"><div class="stat-lbl">Feature extraction</div><div class="stat-val" style="font-size:1.25rem">TF-IDF</div></div>
      <div class="card"><div class="stat-lbl">Test accuracy</div><div class="stat-val">{ACCURACY_TXT}</div></div>
      <div class="card"><div class="stat-lbl">Cross-val accuracy</div><div class="stat-val">{METRICS['cv_accuracy'] * 100:.2f}%</div></div>
    </div>"""), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Precision, recall and F1-score (test set)</div>', unsafe_allow_html=True)
    rep = METRICS["report"]
    rows = [{"Emotion": f"{emo(n)['icon']} {n.capitalize()}", "Precision": rep[n]["precision"],
             "Recall": rep[n]["recall"], "F1-score": rep[n]["f1-score"], "Support": int(rep[n]["support"])}
            for n in EMOTION_NAMES]
    for label, key in (("Macro average", "macro avg"), ("Weighted average", "weighted avg")):
        rows.append({"Emotion": label, "Precision": rep[key]["precision"], "Recall": rep[key]["recall"],
                     "F1-score": rep[key]["f1-score"], "Support": int(rep[key]["support"])})
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(c, format="%.2f")
                                for c in ("Precision", "Recall", "F1-score")})
    st.caption(f"Evaluated on {ds['test_rows']:,} held-out sentences the model never saw during training "
               f"({ds['train_rows']:,} were used for training).")

    st.markdown('<div class="section-title">F1-score by emotion</div>', unsafe_allow_html=True)
    st.bar_chart(pd.DataFrame({"F1-score": [rep[n]["f1-score"] for n in EMOTION_NAMES]}, index=EMOTION_NAMES),
                 y="F1-score", height=260)

    st.markdown('<div class="section-title">How the model was chosen</div>', unsafe_allow_html=True)
    comp = pd.DataFrame(INFO_JSON["comparison"])
    comp["accuracy"] = (comp["accuracy"] * 100).map("{:.2f}%".format)
    st.dataframe(comp.rename(columns={"name": "Approach", "accuracy": "Test accuracy"}),
                 hide_index=True, width="stretch")
    st.caption(f"Final settings: C = {hp['C']:.4f}, class_weight = {hp['class_weight']}, "
               f"solver = {hp['solver']}, max_iter = {hp['max_iter']}.")

    st.markdown('<div class="section-title">How it works - in simple language</div>', unsafe_allow_html=True)
    st.markdown(H("""
    <div class="step"><div class="n">1</div><div class="t"><b>Clean the text.</b> The sentence is made lowercase and
    punctuation, numbers, emojis and very common words ("the", "is", "and") are removed, so only meaningful words remain.</div></div>
    <div class="step"><div class="n">2</div><div class="t"><b>Turn words into numbers (TF-IDF).</b> Computers can't read words,
    so each word gets a score. A word that is rare overall but appears in your sentence (like "furious") scores higher than a word
    that appears everywhere.</div></div>
    <div class="step"><div class="n">3</div><div class="t"><b>Score each emotion (Logistic Regression).</b> During training the model
    learned which words point to which emotion. It adds up the evidence from your words and produces a probability for each of the six emotions.</div></div>
    <div class="step"><div class="n">4</div><div class="t"><b>Pick the winner.</b> The emotion with the highest probability is shown as the prediction,
    and that probability is the confidence score.</div></div>"""), unsafe_allow_html=True)

    with st.expander("⚠️ Limitations to keep in mind"):
        st.markdown(
            "- The model only understands **English** and works best with short, first-person sentences "
            "like the tweets it was trained on.\n"
            "- It looks at **individual words, not full meaning**, so sarcasm, negation (\"not happy\") and "
            "mixed feelings can fool it.\n"
            "- It can only choose from the **six emotions** in its training data.\n"
            "- Rare emotions such as *surprise* and *love* have fewer training examples, so their scores are lower "
            "(see the table above).")

else:  # HISTORY
    page_header("🕘 Prediction History", "Predictions made in this browser session.")
    hist = st.session_state.history
    if not hist:
        st.info("No predictions yet. Head to **🎯 Predict** and try a sentence.")
    else:
        top = st.columns([3, 1, 1])
        top[0].markdown(f"**{len(hist)}** prediction{'s' if len(hist) != 1 else ''} this session")
        top[1].download_button("Download CSV", pd.DataFrame(hist).to_csv(index=False).encode(),
                               "emotionai_history.csv", "text/csv", width="stretch")
        top[2].button("🗑️ Clear history", on_click=clear_history, width="stretch")
        for h in hist:
            e = emo(h["emotion"])
            st.markdown(H(f"""
            <div class="hist" style="--c:{e['color']}">
              <div class="ic">{e['icon']}</div>
              <div class="tx">{html.escape(h['text'])}
                <div class="meta"><span class="badge">{html.escape(h['emotion'])}</span>
                &nbsp; {h['confidence'] * 100:.1f}% confidence &nbsp;·&nbsp; {h['time']}</div></div>
            </div>"""), unsafe_allow_html=True)
