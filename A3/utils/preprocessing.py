"""文本预处理工具。

本模块负责 NLTK 资源自动下载、句子切分、分词和语料清洗。
所有函数都尽量保持轻量，适合课堂实验中反复调用。
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import List

import nltk


TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z\-']*")

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "then",
    "this",
    "to",
    "while",
    "with",
}


@lru_cache(maxsize=1)
def ensure_nltk_punkt() -> None:
    """确保 NLTK punkt 分句/分词资源可用。

    NLTK 新版本在部分环境中还会请求 punkt_tab，因此这里一并做兼容处理。
    如果 punkt_tab 不存在于旧版本 NLTK，也不会影响主流程。
    """
    resources = [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
    ]
    for package_name, resource_path in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                # punkt_tab 是兼容资源，下载失败时仍允许后续 fallback 分词。
                pass


def load_text_file(path: str | Path) -> str:
    """读取 UTF-8 文本文件。"""
    return Path(path).read_text(encoding="utf-8").strip()


def split_sentences(text: str) -> List[str]:
    """把英文语料切分为句子列表。"""
    ensure_nltk_punkt()
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    try:
        sentences = nltk.sent_tokenize(cleaned)
    except LookupError:
        # 极端情况下 NLTK 资源不可用时，用简单规则保证页面仍能运行。
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def tokenize_text(text: str, remove_stopwords: bool = False) -> List[str]:
    """把文本转成小写英文 token。"""
    ensure_nltk_punkt()
    try:
        tokens = nltk.word_tokenize(text)
    except LookupError:
        tokens = TOKEN_PATTERN.findall(text)

    normalized_tokens = []
    for token in tokens:
        matches = TOKEN_PATTERN.findall(token)
        for match in matches:
            normalized_token = match.lower()
            if remove_stopwords and normalized_token in STOP_WORDS:
                continue
            normalized_tokens.append(normalized_token)
    return normalized_tokens


def prepare_sentences(text: str) -> List[List[str]]:
    """把语料切分成 Word2Vec/FastText 可训练的分词句子。"""
    prepared_sentences: List[List[str]] = []
    for sentence in split_sentences(text):
        # 词向量课堂演示更关注内容词，过滤少量常见虚词后相似词更清晰。
        tokens = tokenize_text(sentence, remove_stopwords=True)
        if tokens:
            prepared_sentences.append(tokens)
    return prepared_sentences
