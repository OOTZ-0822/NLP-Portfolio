"""浅层 PDTB 显式篇章关系分析。"""

from __future__ import annotations

import re
from typing import Dict, List


PDTB_CONNECTIVES = {
    "Temporal": ["when", "after", "before"],
    "Contingency": ["because", "since"],
    "Comparison": ["but", "although"],
    "Expansion": ["and", "or"],
}

CATEGORY_LABELS = {
    "Temporal": "TEMPORAL",
    "Contingency": "CONTINGENCY",
    "Comparison": "COMPARISON",
    "Expansion": "EXPANSION",
}


def _clean_argument(text: str) -> str:
    """清理 Arg1 / Arg2 边缘标点，保留主体内容。"""

    return text.strip().strip(" ,;:-")


def extract_discourse_relation(text: str) -> Dict[str, object]:
    """扫描显式连接词，并以第一个连接词为界抽取 Arg1 / Arg2。

    这是一个教学用浅层分析器，不做完整 PDTB 论元识别。它重点展示
    "显式连接词 -> 关系类别 -> Arg1/Arg2" 的基本流程。
    """

    matches: List[Dict[str, object]] = []
    for category, words in PDTB_CONNECTIVES.items():
        for word in words:
            pattern = rf"\b{re.escape(word)}\b"
            for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                ambiguous = match.group(0).lower() == "since"
                matches.append(
                    {
                        "connective": match.group(0),
                        "normalized": word,
                        "category": category,
                        "label": CATEGORY_LABELS[category],
                        "start": match.start(),
                        "end": match.end(),
                        "ambiguous": ambiguous,
                    }
                )

    matches.sort(key=lambda item: int(item["start"]))
    relation = None

    if matches:
        first = matches[0]
        arg1 = _clean_argument(text[: int(first["start"])])
        arg2 = _clean_argument(text[int(first["end"]) :])
        relation = {
            **first,
            "arg1": arg1,
            "arg2": arg2,
            "note": "since 可能表示时间关系，也可能表示因果关系。"
            if first["normalized"] == "since"
            else "",
        }

    return {
        "text": text,
        "connectives": matches,
        "relation": relation,
    }
