import gzip
import json
import os
import pickle
import re
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AI vs. Human Text Detector",
    page_icon="🔍",
    layout="centered",
)

st.markdown(
    """
    <style>
    .verdict-box {
        padding: 1.25rem;
        border-radius: 12px;
        margin-top: 0.75rem;
        margin-bottom: 1rem;
    }
    .verdict-ai {
        background-color: #FEF2F2;
        border-left: 6px solid #DC2626;
        color: #7F1D1D;
    }
    .verdict-human {
        background-color: #EFF6FF;
        border-left: 6px solid #2563EB;
        color: #1E3A8A;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def clean_text(text: str) -> str:
    text = re.sub(r"http\S+|www\.\S+", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sigmoid(z: float) -> float:
    z = float(np.clip(z, -35.0, 35.0))
    return float(1.0 / (1.0 + np.exp(-z)))


def predict_text(artifact: dict, text: str):
    cleaned = clean_text(text)
    token_re = re.compile(artifact["token_pattern"])
    stop = set(artifact.get("prompt_stopwords", []))
    tokens = [t for t in token_re.findall(cleaned.lower()) if len(t) >= 2 and t not in stop]
    ngrams = list(tokens)
    if len(tokens) > 1:
        ngrams.extend(f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1))
    counts = Counter(ngrams)

    vocab = artifact["vocab"]
    idf = artifact["idf"]
    model = artifact["model"]
    w = model["w"]

    dot = 0.0
    norm_sq = 0.0
    for term, cnt in counts.items():
        idx = vocab.get(term)
        if idx is not None:
            val = (1.0 + float(np.log(cnt))) * float(idf[idx])
            norm_sq += val * val
            dot += val * float(w[idx])
    if norm_sq > 0.0:
        dot /= float(np.sqrt(norm_sq))

    raw_score = dot + float(model["b"])
    if model["type"] == "linear_prob":
        ai_prob = sigmoid(raw_score)
    else:
        ai_prob = sigmoid(float(model["platt_a"]) * raw_score + float(model["platt_b"]))

    human_prob = 1.0 - ai_prob
    pred = 1 if ai_prob >= 0.5 else 0
    return pred, human_prob, ai_prob


def compute_text_stats(text: str) -> dict:
    words = text.split()
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    unique_words = len(set(w.lower().strip(".,!?;:\"'()") for w in words))
    avg_word_len = sum(len(w) for w in words) / max(len(words), 1)
    lexical_div = unique_words / max(len(words), 1)
    return {
        "Words": len(words),
        "Characters": len(text),
        "Sentences": len(sentences),
        "Avg Word Length": f"{avg_word_len:.1f}",
        "Vocab Richness": f"{lexical_div * 100:.0f}%",
    }


@st.cache_resource
def load_model():
    model_path = "ai_detector_model.pkl"
    if not os.path.exists(model_path):
        return None
    with gzip.open(model_path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_metrics():
    metrics_path = "model_metrics.json"
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


AI_SAMPLE = "Coding is an essential part of robotics that allows for the movement and actions of robots to be controlled. It involves programming the robot to move how the user intends, such as lifting an arm, turning its head, and more. In order to ensure accuracy, coding must be detailed and precise. Teams of people can collaborate to build robots, with each team member playing an important role. For instance, one team member might be responsible for coding, while another creates diagrams to represent wiring or designs. Some teams might also involve members who specialize in problem solving and working out complex engineering tasks. Working as a group allows for faster problem-solving and helps support coming up with innovative solutions. Group members can also offer feedback and input to each other to improve their designs or troubleshoot any issues that may arise. By combining individual efforts, teams are better equipped to build a functional, reliable robot."
HUMAN_SAMPLE = "In this story they talk about exploring space they siad that venus is called evening start somethimes . At night you can see it its the brightest one in the sky. Venus is the seound plant from the sun. And it has proved a very challeging place to examine more closely. Venus is referred to as earth too because its the cloest to the planet its about the same size as earth. Sometimes we are close to mars and sometimes to venus thier be some days around the corner. No space ship has touched down in venus more then three decades. On venus temperatures are average of 800 degrees fahrenheit and the atmospheric pressure is 90 more times grater then what we experience in earth. Its has the hottest surface temperature of any plant in our solor system. Venus was covered in largely with oceans and could of had life there. NASA are working on approaches on studying venus . A old project is looking back on an device called mechanical computers those devices where first envisioned in 1800s and they played a role in 1940s during world war 2 .Thier are builed useing gerars and levers. They are striving to meet the challenge."

st.title("🔍 AI vs. Human Text Detector")
st.caption(
    "COMSATS University Islamabad, Lahore Campus — Machine Learning Fundamentals (AIC354) | End-to-End NLP Classification System"
)

artifact = load_model()
metrics = load_metrics()

if artifact is None:
    st.error(
        "Model file `ai_detector_model.pkl` was not found in this directory. "
        "Please place `ai_detector_model.pkl` alongside `app.py`."
    )
    st.stop()

if "input_text" not in st.session_state:
    st.session_state["input_text"] = ""

col_s1, col_s2, col_s3 = st.columns([1, 1, 1])
with col_s1:
    if st.button("Load AI Sample", use_container_width=True):
        st.session_state["input_text"] = AI_SAMPLE
with col_s2:
    if st.button("Load Human Sample", use_container_width=True):
        st.session_state["input_text"] = HUMAN_SAMPLE
with col_s3:
    if st.button("Clear", use_container_width=True):
        st.session_state["input_text"] = ""

user_text = st.text_area(
    "Paste an essay, paragraph, or article excerpt (at least 20 words recommended):",
    key="input_text",
    height=210,
    placeholder="Paste text here to check whether it reads as AI-generated or human-written...",
)

if st.button("Analyze Text", type="primary", use_container_width=True):
    cleaned = clean_text(user_text)
    if len(cleaned.split()) < 10:
        st.warning("Please enter at least 10 words for a reliable prediction.")
    else:
        pred, human_prob, ai_prob = predict_text(artifact, cleaned)
        confidence = (ai_prob if pred == 1 else human_prob) * 100.0
        if ai_prob >= 0.65:
            st.markdown(
                f'<div class="verdict-box verdict-ai">'
                f'<h3 style="margin:0;">🤖 Likely AI-Generated</h3>'
                f'<p style="margin:0.4rem 0 0 0;">Confidence: <strong>{ai_prob * 100:.1f}%</strong></p>'
                f'</div>',
                unsafe_allow_html=True,
            )
        elif ai_prob <= 0.35:
            st.markdown(
                f'<div class="verdict-box verdict-human">'
                f'<h3 style="margin:0;">✍️ Likely Human-Written</h3>'
                f'<p style="margin:0.4rem 0 0 0;">Confidence: <strong>{human_prob * 100:.1f}%</strong></p>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            lean = "AI-Generated" if ai_prob >= 0.5 else "Human-Written"
            st.markdown(
                f'<div class="verdict-box" style="background-color:#FFFBEB;border-left:6px solid #D97706;color:#78350F;">'
                f'<h3 style="margin:0;">⚖️ Mixed / Uncertain (Leaning {lean})</h3>'
                f'<p style="margin:0.4rem 0 0 0;">Human: <strong>{human_prob * 100:.1f}%</strong> | AI: <strong>{ai_prob * 100:.1f}%</strong> — Longer essay paragraphs (80+ words) give higher accuracy.</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.subheader("Class Probabilities")
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.metric("Human-Written Probability", f"{human_prob * 100:.1f}%")
            st.progress(min(max(human_prob, 0.0), 1.0))
        with p_col2:
            st.metric("AI-Generated Probability", f"{ai_prob * 100:.1f}%")
            st.progress(min(max(ai_prob, 0.0), 1.0))

        st.subheader("Text Statistics")
        stats = compute_text_stats(cleaned)
        stat_cols = st.columns(len(stats))
        for col, (k, v) in zip(stat_cols, stats.items()):
            col.metric(k, v)

if metrics:
    with st.expander("📊 Model Benchmark & Evaluation Summary"):
        st.write(
            f"**Deployed Model:** {metrics.get('best_model', 'N/A')} | "
            f"**Dataset Size:** {metrics.get('dataset_rows', 0):,} unique essays | "
            f"**Test Accuracy:** {metrics.get('test_accuracy', 0)*100:.2f}% | "
            f"**5-Fold CV F1:** {metrics.get('cv_f1_mean', 0)*100:.2f}% (± {metrics.get('cv_f1_std', 0)*100:.2f}%)"
        )
        comp = metrics.get("comparison_table")
        if comp:
            st.dataframe(pd.DataFrame(comp), use_container_width=True, hide_index=True)
