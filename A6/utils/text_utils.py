"""文本处理工具函数。"""

import re


def get_sample_corpus() -> str:
    """返回侧边栏默认展示的示例语料。"""
    return "Language models learn patterns from text and predict the next token."


def clean_text(text: str) -> str:
    """对输入文本进行简单清洗并返回小写结果。"""
    lowered_text = text.lower()
    cleaned_text = re.sub(r"[^a-z0-9\s]", " ", lowered_text)
    normalized_text = re.sub(r"\s+", " ", cleaned_text).strip()
    return normalized_text

