"""依存句法分析工具。

本模块封装 spaCy 模型加载、依存句法解析以及 displaCy SVG 渲染。
首次运行时如果找不到 en_core_web_sm，会自动调用 spaCy 下载模型。
"""

from functools import lru_cache
import subprocess
import sys

import spacy
from spacy import displacy


SPACY_MODEL_NAME = "en_core_web_sm"


def ensure_spacy_model() -> None:
    """确保 spaCy 英文小模型已经安装。

    spaCy 模型不是普通 pip 包的一部分，课堂机器上经常会漏装。
    这里使用当前 Python 解释器执行下载命令，避免用户手工处理。
    """
    try:
        spacy.load(SPACY_MODEL_NAME)
    except OSError:
        subprocess.check_call(
            [sys.executable, "-m", "spacy", "download", SPACY_MODEL_NAME]
        )


@lru_cache(maxsize=1)
def load_spacy_model():
    """加载并缓存 spaCy 模型。"""
    ensure_spacy_model()
    return spacy.load(SPACY_MODEL_NAME)


def dependency_parse(text: str):
    """对输入文本进行依存句法分析，返回 spaCy Doc 对象。"""
    nlp = load_spacy_model()
    return nlp(text)


def render_dependency_svg(doc) -> str:
    """把 spaCy Doc 渲染为依存句法 SVG 字符串。"""
    options = {
        "compact": False,
        "bg": "transparent",
        "color": "#e5e7eb",
        "font": "Inter, Segoe UI, Microsoft YaHei, Arial, sans-serif",
        "distance": 115,
        "arrow_stroke": 2,
        "arrow_width": 8,
        "word_spacing": 45,
    }
    svg = displacy.render(doc, style="dep", options=options, jupyter=False)
    return svg if isinstance(svg, str) else "".join(svg)

