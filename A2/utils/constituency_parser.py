"""成分句法分析工具。

本模块使用 benepar 生成 Constituency Tree，并用 nltk.Tree 做结构化处理。
如果 benepar_en3 模型不存在，会在首次调用时自动下载。
"""

from functools import lru_cache
from typing import Any, Dict, List

import nltk
from nltk import Tree
import spacy

from utils.dependency_parser import SPACY_MODEL_NAME, ensure_spacy_model


BENEPAR_MODEL_NAME = "benepar_en3"


def _download_nltk_package(package_name: str, resource_path: str) -> None:
    """确保 NLTK 资源存在；不存在时静默下载。"""
    try:
        nltk.data.find(resource_path)
    except LookupError:
        try:
            nltk.download(package_name, quiet=True)
        except Exception:
            # punkt_tab 只在较新的 NLTK 中需要，旧版本没有也不影响本项目运行。
            pass


def _benepar_model_exists() -> bool:
    """检查 benepar 模型是否已经在 NLTK 数据目录中。"""
    candidate_paths = (
        f"models/{BENEPAR_MODEL_NAME}",
        f"models/{BENEPAR_MODEL_NAME}.zip",
    )
    for path in candidate_paths:
        try:
            nltk.data.find(path)
            return True
        except LookupError:
            continue
    return False


def _ensure_benepar_model() -> None:
    """确保 benepar_en3 模型已安装。"""
    import benepar

    if not _benepar_model_exists():
        benepar.download(BENEPAR_MODEL_NAME)


@lru_cache(maxsize=1)
def load_benepar_model():
    """加载带 benepar 管线的 spaCy 模型。"""
    import benepar  # noqa: F401  # 注册 spaCy 管线组件时需要导入

    # NLTK 资源较小，自动准备好更适合课堂环境。
    _download_nltk_package("punkt", "tokenizers/punkt")
    _download_nltk_package("punkt_tab", "tokenizers/punkt_tab")
    _ensure_benepar_model()

    ensure_spacy_model()
    nlp = spacy.load(SPACY_MODEL_NAME)

    # benepar 会把成分句法分析结果挂到 sentence._.parse_string 等扩展属性上。
    if "benepar" not in nlp.pipe_names:
        nlp.add_pipe("benepar", config={"model": BENEPAR_MODEL_NAME})
    return nlp


def parse_constituency(text: str) -> Dict[str, Any]:
    """生成成分句法树。

    返回值包含原始 doc、每个句子的 parse_string、nltk.Tree 和缩进文本树。
    """
    nlp = load_benepar_model()
    doc = nlp(text)
    parsed_trees: List[Dict[str, Any]] = []

    for sent in doc.sents:
        parse_string = sent._.parse_string
        tree = Tree.fromstring(parse_string)
        parsed_trees.append(
            {
                "sentence": sent.text,
                "parse_string": parse_string,
                "tree": tree,
                "pretty": tree.pformat(margin=90),
            }
        )

    return {"doc": doc, "trees": parsed_trees}

