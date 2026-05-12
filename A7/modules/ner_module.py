"""NER 与 BIO Tagging 相关函数。"""

import pandas as pd
import spacy
from spacy import displacy


TARGET_ENTITIES = ["PERSON", "ORG", "GPE"]
BIO_LABEL_MAP = {
    "PERSON": "PER",
    "ORG": "ORG",
    "GPE": "GPE",
}

ENTITY_COLORS = {
    "PERSON": "#ffd6a5",
    "ORG": "#caffbf",
    "GPE": "#9bf6ff",
}


def load_spacy_model():
    """加载 spaCy 的 en_core_web_sm 英文模型。"""
    return spacy.load("en_core_web_sm")


def highlight_entities(doc):
    """高亮显示 PERSON、ORG、GPE 三类实体。"""
    options = {
        "ents": TARGET_ENTITIES,
        "colors": ENTITY_COLORS,
    }
    return displacy.render(doc, style="ent", options=options)


def get_bio_tag(token):
    """根据 spaCy token 信息生成单个 token 的 BIO 标签。"""
    if token.ent_type_ not in TARGET_ENTITIES:
        return "O"

    bio_label = BIO_LABEL_MAP[token.ent_type_]
    return f"{token.ent_iob_}-{bio_label}"


def create_bio_dataframe(doc):
    """将 spaCy 文档转换为 token 和 BIO tag 的表格。"""
    rows = []

    for token in doc:
        rows.append(
            {
                "Token": token.text,
                "BIO Tag": get_bio_tag(token),
                "token -> BIO tag": f"{token.text} -> {get_bio_tag(token)}",
            }
        )

    return pd.DataFrame(rows)
