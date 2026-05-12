from functools import lru_cache
from typing import Dict, List

import spacy


SPACY_MODEL = "en_core_web_sm"
TIME_ENTITY_LABELS = {"DATE", "TIME"}


@lru_cache(maxsize=1)
def load_spacy_model():
    """加载并缓存 spaCy 英文模型；缺失时自动下载。"""
    try:
        return spacy.load(SPACY_MODEL)
    except OSError:
        from spacy.cli import download

        download(SPACY_MODEL)
        return spacy.load(SPACY_MODEL)


def _span_text(token) -> str:
    """返回 token 所在子树的连续文本，用于保留复合名词和修饰语。"""
    left = token.left_edge.i
    right = token.right_edge.i + 1
    return token.doc[left:right].text


def _add_role(rows: List[Dict[str, str]], role: str, content: str) -> None:
    """去重添加角色，避免同一短语被多个规则重复写入。"""
    clean_content = content.strip()
    if not clean_content:
        return

    item = {"Role": role, "Content": clean_content}
    if item not in rows:
        rows.append(item)


def _token_is_time_entity(token) -> bool:
    """判断 token 是否属于 DATE / TIME 实体。"""
    return token.ent_type_ in TIME_ENTITY_LABELS


def extract_semantic_roles(text: str) -> List[Dict[str, str]]:
    """基于 spaCy dependency parsing 的启发式语义角色标注。

    规则:
        ROOT / VERB -> Predicate
        nsubj       -> A0 (Agent)
        dobj        -> A1 (Patient)
        prep + pobj -> AM-LOC
        时间实体     -> AM-TMP
    """
    nlp = load_spacy_model()
    doc = nlp(text)
    rows: List[Dict[str, str]] = []

    # 1. 谓词：优先取 ROOT 且词性为 VERB/AUX 的 token。
    predicates = [token for token in doc if token.dep_ == "ROOT" and token.pos_ in {"VERB", "AUX"}]
    if not predicates:
        predicates = [token for token in doc if token.pos_ == "VERB"]

    for token in predicates:
        _add_role(rows, "Predicate", token.text)

    # 2. A0 / A1：根据主语和宾语依存关系抽取。
    for token in doc:
        if token.dep_ in {"nsubj", "nsubjpass"}:
            _add_role(rows, "A0", _span_text(token))

        if token.dep_ in {"dobj", "obj", "attr", "oprd"}:
            _add_role(rows, "A1", _span_text(token))

    # 3. AM-LOC：把 prep + pobj 的介词宾语近似视为地点状语。
    for token in doc:
        if token.dep_ == "prep":
            for child in token.children:
                if child.dep_ == "pobj" and not _token_is_time_entity(child):
                    _add_role(rows, "AM-LOC", _span_text(child))

    # 4. AM-TMP：优先使用 spaCy NER 识别出的 DATE / TIME 实体。
    for ent in doc.ents:
        if ent.label_ in TIME_ENTITY_LABELS:
            _add_role(rows, "AM-TMP", ent.text)

    # 5. 兜底时间规则：处理 this year / today / yesterday 等常见表达。
    time_keywords = {
        "today",
        "yesterday",
        "tomorrow",
        "year",
        "month",
        "week",
        "day",
        "morning",
        "afternoon",
        "evening",
        "night",
    }
    for token in doc:
        if token.lower_ in time_keywords and not _token_is_time_entity(token):
            _add_role(rows, "AM-TMP", _span_text(token))

    if not rows:
        _add_role(rows, "提示", "未抽取到明确语义角色，请尝试输入包含动词、主语和宾语的英文句子。")

    return rows
