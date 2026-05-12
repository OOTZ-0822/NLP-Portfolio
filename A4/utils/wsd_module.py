import re
from typing import Dict, List

import nltk
from nltk.corpus import wordnet as wn
from nltk.wsd import lesk


def ensure_nltk_data() -> None:
    """确保 WordNet 相关语料存在；缺失时自动下载。

    本项目只使用 WordNet 和 OMW，不依赖 punkt 分词模型，因此首次运行时
    下载内容更少，课堂演示也更稳定。
    """
    resources = [
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]

    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)

    # WordNet 是延迟加载的，主动加载可以让错误更早、更清楚地暴露。
    wn.ensure_loaded()


def simple_tokenize(text: str) -> List[str]:
    """使用正则进行轻量英文分词，避免额外下载 punkt。"""
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+|[^\w\s]", text)


def _synset_to_dict(synset) -> Dict[str, object]:
    """把 NLTK Synset 转成页面容易展示的字典。"""
    if synset is None:
        return {
            "found": False,
            "synset": "",
            "definition": "",
            "examples": [],
        }

    return {
        "found": True,
        "synset": synset.name(),
        "definition": synset.definition(),
        "examples": synset.examples(),
    }


def run_lesk(sentence: str, target_word: str) -> Dict[str, object]:
    """对目标词执行 Lesk 词义消歧。

    参数:
        sentence: 包含目标词的英文句子。
        target_word: 需要消歧的英文目标词。

    返回:
        包含 Synset、Definition、Examples 的字典。
    """
    ensure_nltk_data()

    clean_target = target_word.strip().lower()
    tokens = simple_tokenize(sentence)

    if not clean_target:
        return _synset_to_dict(None)

    # lesk 会根据上下文词与 WordNet 释义的重叠程度选择最可能的词义。
    synset = lesk(tokens, clean_target)
    return _synset_to_dict(synset)
