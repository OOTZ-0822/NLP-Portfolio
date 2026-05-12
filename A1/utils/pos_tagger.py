"""中文词性标注工具。"""

from __future__ import annotations

from typing import TypedDict

import jieba.posseg as pseg

from utils.tokenizer import ensure_jieba_ready


class PosToken(TypedDict):
    word: str
    flag: str
    category: str


def classify_pos(flag: str) -> str:
    """将 jieba 词性标签映射为课堂展示用的大类。"""
    if flag.startswith("n"):
        return "名词"
    if flag.startswith("v"):
        return "动词"
    if flag.startswith("a"):
        return "形容词"
    if flag.startswith("d"):
        return "副词"
    return "其他"


def pos_tagging(text: str) -> list[PosToken]:
    """使用 jieba.posseg 进行词性标注。"""
    if not text:
        return []

    ensure_jieba_ready()
    result: list[PosToken] = []
    for pair in pseg.cut(text):
        word = pair.word.strip()
        if not word:
            continue
        flag = pair.flag
        result.append(
            {
                "word": word,
                "flag": flag,
                "category": classify_pos(flag),
            }
        )
    return result
