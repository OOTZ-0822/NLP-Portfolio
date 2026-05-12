"""中文分词与词频统计工具。"""

from __future__ import annotations

from collections import Counter
import re
from typing import Iterable, Literal

import jieba
import pandas as pd


TokenMode = Literal["exact", "full", "search"]


STOPWORDS = {
    "的",
    "了",
    "和",
    "是",
    "在",
    "也",
    "有",
    "就",
    "都",
    "而",
    "及",
    "与",
    "或",
    "一个",
    "我们",
    "你们",
    "他们",
    "她们",
    "它们",
    "这",
    "那",
    "这个",
    "那个",
    "很",
    "更",
    "把",
    "被",
    "让",
    "从",
    "到",
    "对",
    "为",
    "中",
    "上",
    "下",
    "一起",
}

PUNCTUATION_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def ensure_jieba_ready() -> None:
    """初始化 jieba，确保首次运行时自动加载内置词典资源。"""
    if not jieba.dt.initialized:
        jieba.initialize()


def jieba_tokenize(text: str) -> list[str]:
    """使用 jieba 精确模式进行中文分词。"""
    return tokenize_by_mode(text, mode="exact")


def tokenize_by_mode(text: str, mode: TokenMode = "exact") -> list[str]:
    """按指定模式进行 jieba 分词。"""
    if not text:
        return []

    ensure_jieba_ready()
    if mode == "full":
        tokens = jieba.cut(text, cut_all=True)
    elif mode == "search":
        tokens = jieba.cut_for_search(text)
    else:
        tokens = jieba.cut(text, cut_all=False)

    return [token.strip() for token in tokens if token.strip()]


def is_punctuation_token(token: str) -> bool:
    """判断 token 是否为单字符标点或纯符号。"""
    return bool(token) and (len(token) == 1 and PUNCTUATION_RE.fullmatch(token) is not None)


def filter_tokens(tokens: Iterable[str]) -> list[str]:
    """过滤停用词、空白与单字符标点。"""
    filtered: list[str] = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if token in STOPWORDS:
            continue
        if is_punctuation_token(token):
            continue
        filtered.append(token)
    return filtered


def word_frequency_dataframe(tokens: Iterable[str], top_n: int = 5) -> pd.DataFrame:
    """生成 Top N 词频统计 DataFrame。"""
    filtered_tokens = filter_tokens(tokens)
    counter = Counter(filtered_tokens)
    data = counter.most_common(top_n)
    return pd.DataFrame(data, columns=["词语", "频次"])
