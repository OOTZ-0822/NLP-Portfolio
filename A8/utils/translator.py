from __future__ import annotations

import torch
import streamlit as st
from transformers import pipeline


MODEL_NAME = "Helsinki-NLP/opus-mt-en-zh"


@st.cache_resource(show_spinner=False)
def load_model():
    """加载 Hugging Face 翻译模型，并通过 Streamlit 缓存避免重复加载。"""
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        task="translation",
        model=MODEL_NAME,
        tokenizer=MODEL_NAME,
        device=device,
    )


def translate_text(text: str) -> str:
    """将英文文本翻译为中文。"""
    source_text = text.strip()
    if not source_text:
        return ""

    translator = load_model()
    result = translator(source_text, max_length=256, truncation=True)
    if not result:
        return ""

    return result[0].get("translation_text", "").strip()
