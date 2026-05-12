"""核心论元提取工具。"""

from typing import Dict, List


CORE_DEPENDENCIES = {"ROOT", "nsubj", "dobj", "pobj"}


def extract_core_arguments(doc) -> List[Dict[str, str]]:
    """从 spaCy Doc 中提取 Root、nsubj、dobj、pobj。

    返回字段与页面表格保持一致：
    单词 | 依存关系 | Head
    """
    rows: List[Dict[str, str]] = []
    for token in doc:
        if token.dep_ in CORE_DEPENDENCIES:
            rows.append(
                {
                    "单词": token.text,
                    "依存关系": token.dep_,
                    "Head": "ROOT" if token.head == token else token.head.text,
                }
            )
    return rows

