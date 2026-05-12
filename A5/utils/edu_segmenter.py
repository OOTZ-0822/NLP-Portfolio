"""基于 spaCy dependency parsing 的 EDU 规则基线。

真实 NeuralEDUSeg 模型使用神经网络学习边界；这里的规则基线用于教学对比：
它只依赖标点、连接词、从属连词和从句依存关系，因此直观但不如神经模型稳健。
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Tuple

import spacy


SPACY_MODEL = "en_core_web_sm"

CLAUSE_DEPS = {
    "advcl",
    "acl",
    "relcl",
    "ccomp",
    "xcomp",
    "conj",
}
CONNECTIVE_CUES = {
    "although",
    "because",
    "since",
    "when",
    "after",
    "before",
    "while",
    "if",
    "whereas",
    "but",
    "and",
}
HARD_PUNCT = {".", "?", "!", ";", ":"}


@lru_cache(maxsize=1)
def load_spacy_model():
    """加载 spaCy 英文模型；缺失时自动下载。

    如果下载失败，回退到 `spacy.blank("en")`，这样应用仍然可以启动。
    回退模型没有 dependency parser，因此页面会显示降级提示。
    """

    try:
        nlp = spacy.load(SPACY_MODEL)
        return nlp, SPACY_MODEL, ""
    except OSError:
        try:
            from spacy.cli import download

            download(SPACY_MODEL)
            nlp = spacy.load(SPACY_MODEL)
            return nlp, f"{SPACY_MODEL}（首次运行已自动下载）", ""
        except Exception as exc:
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return nlp, "spacy.blank('en')", f"spaCy 模型下载失败，已启用轻量 fallback：{exc}"


def get_spacy_status() -> Dict[str, str | bool]:
    """返回页面展示用的模型状态。"""

    nlp, model_name, warning = load_spacy_model()
    return {
        "model": model_name,
        "has_parser": "parser" in nlp.pipe_names,
        "warning": warning,
    }


def _has_verb(tokens) -> bool:
    return any(token.pos_ in {"VERB", "AUX"} for token in tokens)


def _token_boundary_text(span) -> str:
    tokens = re.findall(r"\S+", span.text.strip())
    return tokens[-1] if tokens else ""


def rule_based_edu_segment(text: str) -> List[Dict[str, str | int]]:
    """使用浅层规则切分 EDU。

    规则信号：
    1. 句末和强标点通常形成边界；
    2. SCONJ / 显式连接词常引入新的话语单元；
    3. advcl、relcl、ccomp 等从句依存关系可能提示 EDU 边界；
    4. 逗号两侧若都包含谓词，倾向于在逗号后切分。
    """

    clean_text = text.strip()
    if not clean_text:
        return []

    nlp, _, _ = load_spacy_model()
    doc = nlp(clean_text)
    if not doc:
        return []

    cut_points = {0, len(doc)}

    for token in doc:
        lower = token.text.lower()

        if token.text in HARD_PUNCT:
            cut_points.add(token.i + 1)

        if token.text == ",":
            left_window = doc[max(0, token.i - 8) : token.i]
            right_window = doc[token.i + 1 : min(len(doc), token.i + 9)]
            right_has_clause_cue = any(
                t.pos_ in {"SCONJ", "VERB", "AUX"} or t.dep_ in CLAUSE_DEPS for t in right_window
            )
            if _has_verb(left_window) and right_has_clause_cue:
                cut_points.add(token.i + 1)

        if token.i > 0 and (token.pos_ == "SCONJ" or lower in CONNECTIVE_CUES):
            cut_points.add(token.i)

        if token.i > 0 and token.dep_ in CLAUSE_DEPS and token.pos_ in {"VERB", "AUX"}:
            cut_points.add(token.i)

    sorted_cuts = sorted(point for point in cut_points if 0 <= point <= len(doc))
    segments: List[Tuple[int, int]] = []
    for start, end in zip(sorted_cuts, sorted_cuts[1:]):
        if start >= end:
            continue
        span = doc[start:end]
        if span.text.strip():
            segments.append((start, end))

    # 规则切分可能产生过短碎片，将只有标点或 1 个 token 的碎片并回前一个 EDU。
    merged: List[Tuple[int, int]] = []
    for start, end in segments:
        span = doc[start:end]
        lexical_tokens = [token for token in span if not token.is_punct and not token.is_space]
        if merged and len(lexical_tokens) <= 1:
            prev_start, _ = merged[-1]
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    results: List[Dict[str, str | int]] = []
    for index, (start, end) in enumerate(merged, start=1):
        span = doc[start:end]
        edu_text = span.text.strip()
        results.append(
            {
                "id": index,
                "text": edu_text,
                "boundary_token": _token_boundary_text(span),
                "start_token": start,
                "end_token": end,
            }
        )

    return results
