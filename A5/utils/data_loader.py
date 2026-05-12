"""NeuralEDUSeg 样例数据加载工具。

本模块负责从 PKU-TANGENT/NeuralEDUSeg 的 RST 数据目录中抓取一个小样本，
并解析官方 `.edus` 文件中的 Ground Truth EDU 边界。所有网络请求都有
fallback，保证课堂演示时即使离线也能正常运行。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import requests


RAW_BASE_URL = "https://raw.githubusercontent.com/PKU-TANGENT/NeuralEDUSeg/master/data/rst"
SAMPLE_TEXT_PATH = "DEV/wsj_0603.out"
SAMPLE_EDU_PATH = "DEV/wsj_0603.out.edus"

FALLBACK_EDUS = [
    "The Financial Accounting Standards Board's coming rule on disclosure",
    "involving financial instruments",
    "will be effective for financial statements with fiscal years",
    "ending after June 15, 1990.",
    "The date was misstated in Friday's edition.",
    "(See: \"FASB Plans Rule on Financial Risk of Instruments\"",
    "-- WSJ Oct. 27, 1989)",
]
FALLBACK_TEXT = " ".join(FALLBACK_EDUS)


@dataclass(frozen=True)
class EduSample:
    """EDU 展示所需的最小数据结构。"""

    text: str
    edus: List[str]
    source: str
    source_url: str
    used_fallback: bool
    error: str = ""


def normalize_space(text: str) -> str:
    """合并多余空白，避免网页卡片中出现不规则换行。"""

    return re.sub(r"\s+", " ", text).strip()


def parse_ground_truth_edus(raw_edu_text: str) -> List[str]:
    """解析 NeuralEDUSeg 的 `.edus` 文件。

    数据集中每一行对应一个人工标注的 EDU。这里额外兼容常见的
    "1: EDU text" 或 "1 EDU text" 形式，便于后续替换其他样例。
    """

    edus: List[str] = []
    for line in raw_edu_text.splitlines():
        cleaned = normalize_space(line)
        if not cleaned:
            continue
        cleaned = re.sub(r"^\d+\s*[:.\t-]\s*", "", cleaned)
        if cleaned:
            edus.append(cleaned)
    return edus


def get_boundary_token(edu_text: str) -> str:
    """返回一个 EDU 的边界 token，用于页面高亮。"""

    tokens = re.findall(r"\S+", edu_text)
    return tokens[-1] if tokens else ""


def load_neural_edu_sample(timeout: int = 8) -> EduSample:
    """抓取一个 NeuralEDUSeg RST 小样本，失败时自动返回本地 fallback。

    返回值中 `edus` 是 Ground Truth EDU 列表，`text` 是完整原文。
    """

    text_url = f"{RAW_BASE_URL}/{SAMPLE_TEXT_PATH}"
    edu_url = f"{RAW_BASE_URL}/{SAMPLE_EDU_PATH}"

    try:
        text_response = requests.get(text_url, timeout=timeout)
        text_response.raise_for_status()
        edu_response = requests.get(edu_url, timeout=timeout)
        edu_response.raise_for_status()

        edus = parse_ground_truth_edus(edu_response.text)
        if not edus:
            raise ValueError("远程 .edus 文件为空，无法解析 EDU。")

        raw_text = normalize_space(text_response.text) or normalize_space(" ".join(edus))
        return EduSample(
            text=raw_text,
            edus=edus,
            source="NeuralEDUSeg / RST / DEV / wsj_0603",
            source_url=edu_url,
            used_fallback=False,
        )
    except Exception as exc:
        return EduSample(
            text=FALLBACK_TEXT,
            edus=FALLBACK_EDUS,
            source="本地 fallback 样例",
            source_url="local fallback",
            used_fallback=True,
            error=str(exc),
        )
