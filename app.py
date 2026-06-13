import json
import os
import string

import joblib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import streamlit as st

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words('english'))

try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(page_title="Spam Detector", page_icon="🔍", layout="wide")

st.markdown("""
<style>
.badge-spam { background:#ff4b4b; color:white; padding:8px 24px;
              border-radius:8px; font-size:1.5rem; font-weight:bold; }
.badge-ham  { background:#21c55d; color:white; padding:8px 24px;
              border-radius:8px; font-size:1.5rem; font-weight:bold; }
.chip-spam  { background:#ffe4e4; color:#c0392b; border:1px solid #ffb3b3;
              padding:3px 12px; border-radius:12px; margin:3px;
              display:inline-block; font-weight:600; font-size:0.9rem; }
.chip-ham   { background:#e4f7e4; color:#1e8449; border:1px solid #b3e0b3;
              padding:3px 12px; border-radius:12px; margin:3px;
              display:inline-block; font-weight:600; font-size:0.9rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────
def clean_text(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(w for w in text.split() if w not in STOP_WORDS)


@st.cache_resource(show_spinner="Loading models…")
def load_models():
    if not os.path.exists('tfidf_vectorizer.pkl'):
        return None, {}
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    models = {}
    for name in ['Naive Bayes', 'Logistic Regression', 'SVM', 'Random Forest', 'XGBoost']:
        fname = name.lower().replace(' ', '_') + '.pkl'
        if os.path.exists(fname):
            models[name] = joblib.load(fname)
    return tfidf, models


@st.cache_data
def load_results():
    if not os.path.exists('model_results.json'):
        return None
    with open('model_results.json') as f:
        return json.load(f)


@st.cache_data
def build_word_clouds():
    if not (HAS_WORDCLOUD and os.path.exists('spam.csv')):
        return None, None
    df = pd.read_csv('spam.csv', encoding='latin-1')
    df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})
    return (
        ' '.join(df[df.label == 'spam'].message),
        ' '.join(df[df.label == 'ham'].message),
    )


def word_contributions(text, model, tfidf):
    """Return {word: score} where positive score → spam, negative → ham."""
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    feature_names = tfidf.get_feature_names_out()
    nonzero = vec.nonzero()[1]

    if hasattr(model, 'coef_'):
        # Logistic Regression, LinearSVC (direct)
        coefs = model.coef_[0]
        scores = {feature_names[i]: float(coefs[i]) for i in nonzero}

    elif hasattr(model, 'calibrated_classifiers_'):
        # CalibratedClassifierCV wrapping LinearSVC
        all_coefs = np.mean(
            [cc.estimator.coef_[0] for cc in model.calibrated_classifiers_], axis=0
        )
        scores = {feature_names[i]: float(all_coefs[i]) for i in nonzero}

    elif hasattr(model, 'feature_log_prob_'):
        # Naive Bayes — log P(word|spam) - log P(word|ham)
        lp = model.feature_log_prob_
        scores = {feature_names[i]: float(lp[1][i] - lp[0][i]) for i in nonzero}

    else:
        # Tree-based (RF, XGBoost) — feature importance × TF-IDF weight
        fi = model.feature_importances_
        tval = vec.toarray()[0]
        scores = {feature_names[i]: float(fi[i] * tval[i] * 100) for i in nonzero}

    return dict(sorted(scores.items(), key=lambda x: abs(x[1]), reverse=True)[:10])


# ── App ──────────────────────────────────────────────────────────
st.title("🔍 Spam Message Classifier")
st.caption("Educational Practice · Beknur Nurmukhan · Amina Temesh · Iltifat Yerkinkyzy")
st.divider()

tfidf, models = load_models()

if not models:
    st.error("No trained models found. Run `python main.py` first to train and save the models.")
    st.stop()

if 'msg' not in st.session_state:
    st.session_state.msg = ''

# ── Main layout ──────────────────────────────────────────────────
left, right = st.columns([5, 4], gap="large")

# ── Left column: input + result ──────────────────────────────────
with left:
    st.subheader("Classify a Message")

    user_input = st.text_area(
        "Message", key='msg', height=130,
        placeholder="e.g.  Congratulations! You've won a FREE iPhone. Click here now!",
        label_visibility="collapsed",
    )

    c1, c2 = st.columns([3, 1])
    with c1:
        model_name = st.selectbox("Model", list(models.keys()), label_visibility="collapsed")
    with c2:
        run = st.button("Analyze →", type="primary", use_container_width=True)

    if run:
        if not user_input.strip():
            st.warning("Enter a message first.")
        else:
            model = models[model_name]
            vec  = tfidf.transform([clean_text(user_input)])
            pred = model.predict(vec)[0]
            prob = model.predict_proba(vec)[0]
            conf = prob[pred] * 100

            st.markdown("---")

            if pred == 1:
                st.markdown('<span class="badge-spam">🚫 SPAM</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="badge-ham">✅ HAM</span>', unsafe_allow_html=True)

            st.progress(int(conf), text=f"Confidence: **{conf:.1f}%**")

            contribs = word_contributions(user_input, model, tfidf)
            if contribs:
                st.markdown("**Key words in this message:**")
                chips = "".join(
                    f'<span class="chip-spam">{w}</span>' if s > 0
                    else f'<span class="chip-ham">{w}</span>'
                    for w, s in contribs.items()
                )
                st.markdown(chips, unsafe_allow_html=True)
                st.caption("🔴 red → pushes toward SPAM · 🟢 green → pushes toward HAM")

                fig, ax = plt.subplots(figsize=(6, max(2.5, len(contribs) * 0.38)))
                words  = list(contribs.keys())
                vals   = list(contribs.values())
                colors = ['#ff4b4b' if v > 0 else '#21c55d' for v in vals]
                ax.barh(words[::-1], vals[::-1], color=colors[::-1])
                ax.axvline(0, color='black', lw=0.8)
                ax.set_xlabel("Influence score")
                ax.set_title("Word-level explanation")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close()

# ── Right column: model comparison ───────────────────────────────
with right:
    st.subheader("Model Comparison")
    results = load_results()
    if results:
        df_r = pd.DataFrame(results)
        x, w = np.arange(len(df_r)), 0.35

        fig, ax = plt.subplots(figsize=(6, 4))
        b1 = ax.bar(x - w/2, df_r['accuracy'], w, label='Accuracy', color='#4C78A8', alpha=0.85)
        b2 = ax.bar(x + w/2, df_r['f1'],       w, label='F1-score',  color='#F28E2B', alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(' ', '\n') for m in df_r['model']], fontsize=8)
        ax.set_ylim(0.88, 1.01)
        ax.set_ylabel("Score")
        ax.set_title("All Models — Accuracy & F1")
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        for b in (*b1, *b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.001,
                    f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=7)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        best = df_r.loc[df_r['f1'].idxmax()]
        st.success(f"🏆 Best: **{best['model']}** · F1 = {best['f1']:.4f}")

        with st.expander("Full results table"):
            display = df_r.drop(columns=[c for c in df_r.columns if c not in
                                         ['model', 'accuracy', 'precision', 'recall', 'f1']])
            st.dataframe(display.style.format({c: '{:.4f}' for c in display.columns if c != 'model'}),
                         use_container_width=True)
    else:
        st.info("Run `python main.py` to generate comparison data.")

# ── Example messages ─────────────────────────────────────────────
st.divider()
st.subheader("Try these examples")

examples = [
    "Congratulations! You've won a FREE iPhone. Click here now!",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT: Your bank account has been suspended. Verify now.",
    "Can you send me the homework for tomorrow please",
    "WIN £1000 cash! Text WIN to 87121 to claim your prize!",
    "I'll be home around 7, can you pick up some groceries?",
]

cols = st.columns(3)
for i, ex in enumerate(examples):
    with cols[i % 3]:
        label = ex[:48] + "…" if len(ex) > 48 else ex
        if st.button(label, key=f"ex{i}", use_container_width=True):
            st.session_state.msg = ex
            st.rerun()

# ── Word Clouds ───────────────────────────────────────────────────
spam_text, ham_text = build_word_clouds()
if spam_text:
    st.divider()
    st.subheader("Vocabulary: Spam vs Ham")
    wc1, wc2 = st.columns(2)

    for col, text, title, cmap in [
        (wc1, spam_text, "Spam messages", 'Reds'),
        (wc2, ham_text,  "Ham messages",  'Greens'),
    ]:
        with col:
            wc = WordCloud(
                width=600, height=300,
                background_color='white', colormap=cmap, max_words=80,
            ).generate(text)
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            ax.set_title(title, fontsize=13, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
elif HAS_WORDCLOUD:
    st.divider()
    st.info("Place `spam.csv` in the project folder to see word clouds.")
