"""语义分析综合测试平台 Streamlit 主应用。"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
import streamlit as st

from utils.fasttext_module import (
    get_fasttext_similar_words,
    sentence_similarity,
    train_fasttext,
)
from utils.glove_module import analogy, cosine_similarity, load_glove_model
from utils.preprocessing import load_text_file, prepare_sentences, split_sentences
from utils.tfidf_lsa import (
    compute_lsa_coordinates,
    compute_tfidf,
    extract_keywords,
    summarize_documents,
)
from utils.visualization import create_lsa_scatter, create_similarity_bar
from utils.word2vec_module import get_similar_words, train_word2vec


BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CORPUS_PATH = BASE_DIR / "data" / "sample_corpus.txt"


st.set_page_config(
    page_title="语义分析综合测试平台",
    layout="wide",
)


def inject_style() -> None:
    """注入页面样式，形成适合课堂展示的现代科技风。"""
    st.markdown(
        """
        <style>
        .stApp {
            background:
                linear-gradient(135deg, #07111f 0%, #102033 46%, #151827 100%);
            color: #e5e7eb;
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 3rem;
            max-width: 1440px;
        }
        .hero {
            border: 1px solid rgba(34, 211, 238, 0.28);
            border-radius: 8px;
            padding: 24px;
            background:
                linear-gradient(120deg, rgba(14, 165, 233, 0.16), rgba(20, 184, 166, 0.10)),
                rgba(15, 23, 42, 0.74);
            box-shadow: 0 18px 52px rgba(0, 0, 0, 0.28);
        }
        .hero h1 {
            margin: 0 0 8px 0;
            color: #f8fafc;
            line-height: 1.08;
            letter-spacing: 0;
            font-size: clamp(2rem, 4vw, 3.25rem);
        }
        .hero p {
            margin: 0;
            color: #bae6fd;
            font-size: 1.08rem;
        }
        .chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 14px;
        }
        .chip {
            border: 1px solid rgba(45, 212, 191, 0.36);
            border-radius: 8px;
            padding: 6px 10px;
            background: rgba(13, 148, 136, 0.14);
            color: #ccfbf1;
            font-size: 0.88rem;
        }
        .tech-card {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 8px;
            padding: 16px 18px;
            background: rgba(15, 23, 42, 0.74);
            box-shadow: inset 0 0 0 1px rgba(255,255,255,0.025);
            min-height: 100%;
        }
        .tech-card h3 {
            margin: 0 0 10px 0;
            color: #e0f2fe;
            font-size: 1.05rem;
            letter-spacing: 0;
        }
        .tech-card p, .tech-card li {
            color: #cbd5e1;
            line-height: 1.68;
        }
        .metric-card {
            border: 1px solid rgba(125, 211, 252, 0.24);
            border-radius: 8px;
            padding: 14px 16px;
            background: rgba(8, 47, 73, 0.48);
        }
        .metric-card .label {
            color: #93c5fd;
            font-size: 0.86rem;
        }
        .metric-card .value {
            color: #f8fafc;
            font-size: 1.55rem;
            font-weight: 700;
            margin-top: 4px;
        }
        div[data-testid="stTabs"] button {
            border-radius: 8px 8px 0 0;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            overflow: hidden;
        }
        .small-note {
            color: #94a3b8;
            font-size: 0.92rem;
            line-height: 1.6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """渲染页面标题区。"""
    st.markdown(
        """
        <div class="hero">
            <h1>语义分析综合测试平台</h1>
            <p>TF-IDF｜Word2Vec｜GloVe｜FastText｜Sent2Vec</p>
            <div class="chip-row">
                <span class="chip">Statistical Semantics</span>
                <span class="chip">Distributional Semantics</span>
                <span class="chip">Word Embedding</span>
                <span class="chip">Word Analogies</span>
                <span class="chip">OOV Robustness</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str) -> None:
    """轻量指标卡。"""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def info_card(title: str, body_markdown: str) -> None:
    """说明卡片。

    使用 Streamlit 原生 Markdown 渲染正文，避免 HTML 标签被当作文本显示。
    """
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.markdown(body_markdown)


@st.cache_data(show_spinner=False)
def load_sample_corpus() -> str:
    """读取示例语料。"""
    return load_text_file(SAMPLE_CORPUS_PATH)


@st.cache_data(show_spinner=False)
def cached_documents(text: str) -> Tuple[str, ...]:
    """缓存句子切分结果。"""
    return tuple(split_sentences(text))


@st.cache_data(show_spinner=False)
def cached_tokenized_sentences(text: str) -> Tuple[Tuple[str, ...], ...]:
    """缓存分词后的训练语料。"""
    return tuple(tuple(sentence) for sentence in prepare_sentences(text))


@st.cache_resource(show_spinner=False)
def cached_word2vec_model(
    sentence_key: Tuple[Tuple[str, ...], ...],
    sg: int,
    window: int,
    vector_size: int,
):
    """缓存 Word2Vec 模型，避免交互时重复训练。"""
    return train_word2vec(sentence_key, sg=sg, window=window, vector_size=vector_size)


@st.cache_resource(show_spinner=False)
def cached_fasttext_model(sentence_key: Tuple[Tuple[str, ...], ...]):
    """缓存 FastText 模型。"""
    return train_fasttext(sentence_key, vector_size=100, window=5)


def reset_corpus() -> None:
    """恢复示例语料。"""
    st.session_state.corpus_text = load_sample_corpus()


def render_tfidf_lsa_tab() -> None:
    """Tab 1：TF-IDF 与 LSA。"""
    st.subheader("TF-IDF 与 LSA")
    st.text_area(
        "输入英文语料",
        key="corpus_text",
        height=260,
        help="系统会自动按句子切分，并基于句子集合计算 TF-IDF。",
    )
    st.button("恢复示例语料", on_click=reset_corpus)

    docs = list(cached_documents(st.session_state.corpus_text))
    if len(docs) == 0:
        st.warning("请输入至少一个英文句子。")
        return

    stats = summarize_documents(docs)
    metric_cols = st.columns(3)
    with metric_cols[0]:
        metric_card("句子数", str(stats["句子数"]))
    with metric_cols[1]:
        metric_card("粗略词数", str(stats["粗略词数"]))
    with metric_cols[2]:
        metric_card("展示词数上限", "80")

    st.divider()

    try:
        tfidf_matrix, vectorizer, matrix_df = compute_tfidf(docs)
    except ValueError as exc:
        st.error("TF-IDF 计算失败：语料中缺少可用英文词。")
        st.caption(str(exc))
        return

    feature_names = vectorizer.get_feature_names_out()
    keywords_df = extract_keywords(tfidf_matrix, feature_names=feature_names, top_n=5)
    lsa_df = compute_lsa_coordinates(tfidf_matrix, feature_names, max_words=40)

    left, right = st.columns([0.36, 0.64])
    with left:
        st.markdown("#### Top5 关键词")
        st.dataframe(keywords_df, use_container_width=True, hide_index=True)
        info_card(
            "教学说明",
            """
            **TF-IDF** 用词频和逆文档频率衡量词的重要性。

            **LSA** 能通过共现关系学习潜在语义，把高维词空间压缩到低维空间。
            """,
        )
    with right:
        if not lsa_df.empty:
            st.plotly_chart(create_lsa_scatter(lsa_df), use_container_width=True)
        else:
            st.info("当前语料太短，暂时无法绘制 LSA 散点图。")

    st.divider()
    st.markdown("#### TF-IDF 矩阵")
    st.caption("行代表句子，列代表词项；数值越高，表示该词对该句越有区分度。")
    st.dataframe(matrix_df.round(3), use_container_width=True)


def render_word2vec_tab() -> None:
    """Tab 2：Word2Vec。"""
    st.subheader("Word2Vec")
    sentence_key = cached_tokenized_sentences(st.session_state.corpus_text)
    if not sentence_key:
        st.warning("当前语料为空，无法训练 Word2Vec。")
        return

    control_col, result_col = st.columns([0.34, 0.66])
    with control_col:
        architecture = st.radio(
            "架构选择",
            ["CBOW (sg=0)", "Skip-Gram (sg=1)"],
            horizontal=False,
        )
        sg = 0 if architecture.startswith("CBOW") else 1
        window = st.slider("window", min_value=2, max_value=10, value=5, step=1)
        vector_size = st.slider("vector_size", min_value=50, max_value=200, value=100, step=10)
        query_word = st.text_input("输入一个单词", value="language")

        info_card(
            "模型说明",
            """
            - **CBOW** 更快，适合快速演示。
            - **Skip-Gram** 对低频词更敏感。
            """,
        )

    with result_col:
        with st.spinner("正在训练 Word2Vec 模型..."):
            try:
                model = cached_word2vec_model(sentence_key, sg=sg, window=window, vector_size=vector_size)
            except Exception as exc:
                st.error("Word2Vec 训练失败，请检查 gensim 与语料。")
                st.exception(exc)
                return

        st.markdown("#### Top5 最相似词")
        try:
            rows = get_similar_words(model, query_word, topn=5)
            similar_df = pd.DataFrame(rows, columns=["Word", "Similarity"])
            similar_df["Similarity"] = similar_df["Similarity"].round(4)
            st.dataframe(similar_df, use_container_width=True, hide_index=True)
            st.plotly_chart(
                create_similarity_bar(similar_df, title=f"Word2Vec 相似词：{query_word}"),
                use_container_width=True,
            )
        except KeyError:
            st.warning("该词不在当前 Word2Vec 词表中，请换一个语料中出现过的词。")


def render_glove_tab() -> None:
    """Tab 3：GloVe 与词类比。"""
    st.subheader("GloVe 与词类比")
    st.markdown(
        "<div class='small-note'>模型：glove-twitter-25。首次点击运行时会自动下载并缓存，后续不会重复下载。</div>",
        unsafe_allow_html=True,
    )

    analogy_col, similarity_col = st.columns(2)
    with analogy_col:
        st.markdown("#### 词类比")
        a = st.text_input("A", value="king")
        b = st.text_input("B", value="man")
        c = st.text_input("C", value="woman")
        st.caption("经典测试：king - man + woman")

        if st.button("执行词类比", use_container_width=True):
            with st.spinner("正在加载 GloVe 并计算词类比..."):
                try:
                    glove_model = load_glove_model()
                    rows = analogy(glove_model, a, b, c, topn=5)
                except Exception as exc:
                    st.error("GloVe 模型下载或加载失败，请检查网络后重试。")
                    st.caption(str(exc))
                else:
                    result_df = pd.DataFrame(rows, columns=["Word", "Similarity"])
                    result_df["Similarity"] = result_df["Similarity"].round(4)
                    st.dataframe(result_df, use_container_width=True, hide_index=True)

    with similarity_col:
        st.markdown("#### 词相似度")
        word1 = st.text_input("单词1", value="computer")
        word2 = st.text_input("单词2", value="technology")

        if st.button("计算 Cosine Similarity", use_container_width=True):
            with st.spinner("正在加载 GloVe 并计算相似度..."):
                try:
                    glove_model = load_glove_model()
                    score = cosine_similarity(glove_model, word1, word2)
                except KeyError as exc:
                    st.warning(f"词表中没有该单词：{exc}")
                except Exception as exc:
                    st.error("GloVe 模型下载或加载失败，请检查网络后重试。")
                    st.caption(str(exc))
                else:
                    st.metric("Cosine Similarity", f"{score:.4f}")

    st.divider()
    info_card(
        "教学说明",
        """
        **GloVe** 从全局共现统计中学习词向量。

        在一些嵌入空间中，语义关系会表现为近似线性方向，因此可以测试
        **vector(A) - vector(B) + vector(C)** 这样的词类比。
        """,
    )


def render_fasttext_tab() -> None:
    """Tab 4：FastText 与句向量。"""
    st.subheader("FastText 与句向量")
    sentence_key = cached_tokenized_sentences(st.session_state.corpus_text)
    if not sentence_key:
        st.warning("当前语料为空，无法训练 FastText。")
        return

    with st.spinner("正在训练 Word2Vec 与 FastText 对比模型..."):
        try:
            word2vec_model = cached_word2vec_model(sentence_key, sg=1, window=5, vector_size=100)
            fasttext_model = cached_fasttext_model(sentence_key)
        except Exception as exc:
            st.error("模型训练失败，请检查 gensim 与语料。")
            st.exception(exc)
            return

    left, right = st.columns([0.45, 0.55])
    with left:
        st.markdown("#### OOV 鲁棒性测试")
        oov_word = st.text_input("输入拼写错误词或未登录词", value="computeer")
        st.caption("示例：computeer")

        word2vec_rows = None
        try:
            word2vec_rows = get_similar_words(word2vec_model, oov_word, topn=5)
        except KeyError:
            st.warning("Word2Vec 查询结果：未登录词 OOV")

        if word2vec_rows:
            w2v_df = pd.DataFrame(word2vec_rows, columns=["Word", "Similarity"])
            w2v_df["Similarity"] = w2v_df["Similarity"].round(4)
            st.markdown("##### Word2Vec 查询")
            st.dataframe(w2v_df, use_container_width=True, hide_index=True)

        try:
            fasttext_rows = get_fasttext_similar_words(fasttext_model, oov_word, topn=5)
        except KeyError:
            fasttext_rows = []

        st.markdown("##### FastText 查询")
        if fasttext_rows:
            fasttext_df = pd.DataFrame(fasttext_rows, columns=["Word", "Similarity"])
            fasttext_df["Similarity"] = fasttext_df["Similarity"].round(4)
            st.dataframe(fasttext_df, use_container_width=True, hide_index=True)
        else:
            st.info("FastText 暂未返回相似词，请换一个包含更多熟悉子词的输入。")

    with right:
        st.markdown("#### Sent2Vec 简化实现")
        sentence1 = st.text_area(
            "句子1",
            value="Natural language processing models learn patterns from text.",
            height=92,
        )
        sentence2 = st.text_area(
            "句子2",
            value="Text analysis systems discover semantic patterns in language.",
            height=92,
        )
        score = sentence_similarity(fasttext_model, sentence1, sentence2)
        st.metric("Sentence Similarity", f"{score:.2f}")

        info_card(
            "教学说明",
            """
            **FastText** 使用字符子词 n-gram，因此对 OOV 更鲁棒。

            **Sent2Vec 简化版**：分词 → 获取词向量 → Average Pooling → 句向量 → 余弦相似度。
            """,
        )


def main() -> None:
    """应用入口。"""
    inject_style()
    render_header()

    if "corpus_text" not in st.session_state:
        st.session_state.corpus_text = load_sample_corpus()

    st.divider()
    tab_tfidf, tab_w2v, tab_glove, tab_fasttext = st.tabs(
        ["TF-IDF 与 LSA", "Word2Vec", "GloVe 与词类比", "FastText 与句向量"]
    )

    with tab_tfidf:
        render_tfidf_lsa_tab()
    with tab_w2v:
        render_word2vec_tab()
    with tab_glove:
        render_glove_tab()
    with tab_fasttext:
        render_fasttext_tab()


if __name__ == "__main__":
    main()
