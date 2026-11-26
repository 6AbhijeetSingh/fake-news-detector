import re
import numpy as np
import torch
import torch.nn.functional as F
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import streamlit as st

st.set_page_config(page_title="AI Fake News Detector", page_icon="📰", layout="centered")

MODEL_ID = "abhiMahi/roberta-fake-news-detector"

@st.cache_resource(show_spinner="Loading fine-tuned RoBERTa model...")
def load_resources():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    lemmatizer = WordNetLemmatizer()
    filtered_stop_words = set(stopwords.words("english")) - {"no", "not", "nor"}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model, lemmatizer, filtered_stop_words

tokenizer, model, lemmatizer, filtered_stop_words = load_resources()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in filtered_stop_words]
    return " ".join(tokens)

def predict(raw_text):
    cleaned = preprocess_text(raw_text)
    if not cleaned:
        return None
    inputs = tokenizer(
        cleaned,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(inputs["input_ids"], attention_mask=inputs["attention_mask"])
    probs = F.softmax(outputs.logits, dim=1)[0].numpy()
    return float(probs[0]), float(probs[1]), cleaned

SAMPLES = {
    "real1": (
        "Libya's eastern government suspects drone attack caused explosion on Russian ship. "
        "CAIRO (Reuters) - A suspected drone attack caused an explosion aboard a Russian ship "
        "docked at the Benghazi naval base in eastern Libya, the country's eastern-based "
        "government said on Sunday after a preliminary investigation. Ten people were slightly "
        "injured in the incident, medical sources said."
    ),
    "real2": (
        "Iraqi security forces take over positions in Jurf al-Sakhar in peaceful handover. "
        "BAGHDAD (Reuters) - Iraqi security forces deployed into Jurf al-Sakhar in Babil province "
        "on Friday, taking over security positions and reopening a 70-kilometer road to Karbala "
        "without resistance. The Iraqi News Agency reported that procedures for handing over "
        "positions to military units had been completed with no violations recorded."
    ),
    "fake1": (
        "BREAKING BOMBSHELL!! Secret White House Memo PROVES Politicians Planned To Shut Down "
        "The Internet Before Next Election!! You will NOT believe what insiders just leaked from "
        "Washington! Mainstream media is refusing to report this massive scandal. Watch the "
        "banned video before they scrub it from every platform!"
    ),
    "fake2": (
        "SHOCKING DISCOVERY: Doctors Furious After Simple Kitchen Spice Cures Every Chronic "
        "Illness In 48 Hours! Big Pharma executives have spent billions hiding this miracle "
        "formula from the American public so they can keep selling expensive pills."
    ),
}

if "news_text" not in st.session_state:
    st.session_state["news_text"] = ""

def set_text(val):
    st.session_state["news_text"] = val

# --- UI Layout ---
st.title("AI-Powered Fake News Detection System")
st.caption(
    "Major Project Part-I (KBM-8) | Abhijeet Singh (231B003, Batch B1) | "
    "Mentor: Dr. Kunj Bihari Meena | Dept. of CSE, JUET Guna"
)

m1, m2, m3 = st.columns(3)
m1.metric("Model", "RoBERTa-base")
m2.metric("Test Accuracy", "98.22%")
m3.metric("Dataset", "WELFake (72K)")

st.divider()

st.write("**Quick Test Samples for Live Demo:**")
b1, b2, b3, b4, b5 = st.columns(5)
b1.button("Real 1", on_click=set_text, args=(SAMPLES["real1"],), use_container_width=True)
b2.button("Real 2", on_click=set_text, args=(SAMPLES["real2"],), use_container_width=True)
b3.button("Fake 1", on_click=set_text, args=(SAMPLES["fake1"],), use_container_width=True)
b4.button("Fake 2", on_click=set_text, args=(SAMPLES["fake2"],), use_container_width=True)
b5.button("Clear", on_click=set_text, args=("",), use_container_width=True)

user_text = st.text_area(
    "Paste News Headline & Article Body:",
    key="news_text",
    height=180,
    placeholder="Paste a full news headline and article body here, or click a sample button above...",
)

if st.button("Analyze News Article", type="primary", use_container_width=True):
    if not user_text.strip():
        st.warning("Please enter or load a news article first.")
    else:
        with st.spinner("Analyzing text with fine-tuned RoBERTa..."):
            res = predict(user_text)
        if res is None:
            st.warning("Input became empty after text cleaning. Please enter a longer article.")
        else:
            real_p, fake_p, cleaned = res
            if fake_p >= real_p:
                st.error(f"### Prediction: FAKE NEWS (Class 1) — {fake_p * 100:.2f}% confidence")
            else:
                st.success(f"### Prediction: REAL NEWS (Class 0) — {real_p * 100:.2f}% confidence")

            c1, c2 = st.columns(2)
            c1.metric("Real News (0) Probability", f"{real_p * 100:.2f}%")
            c1.progress(real_p)
            c2.metric("Fake News (1) Probability", f"{fake_p * 100:.2f}%")
            c2.progress(fake_p)

            with st.expander("View Preprocessed Text Sent to RoBERTa"):
                st.code(cleaned)
