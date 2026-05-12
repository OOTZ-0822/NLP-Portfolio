from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from utils.normalize import normalize_text
from utils.pos_tagger import pos_tagging
from utils.tokenizer import filter_tokens, jieba_tokenize, tokenize_by_mode, word_frequency_dataframe
from utils.visualization import build_word_frequency_bar


st.set_page_config(
    page_title="中文词法分析平台",
    layout="wide",
)


SAMPLE_TEXT = "南京市长江大桥是中国的著名桥梁。今天天气很好，我们一起学习自然语言处理。"
AMBIGUOUS_TEXT = "南京市长江大桥"

POS_COLORS = {
    "名词": "#ef4444",
    "动词": "#3b82f6",
    "形容词": "#22c55e",
    "副词": "#f97316",
    "其他": "#94a3b8",
}


def inject_style() -> None:
    """注入页面样式，形成现代科技风展示界面。"""
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(56, 189, 248, 0.20), transparent 34rem),
                radial-gradient(circle at top right, rgba(34, 197, 94, 0.12), transparent 30rem),
                linear-gradient(135deg, #08111f 0%, #0f172a 48%, #111827 100%);
            color: #e5e7eb;
        }
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        .hero {
            border: 1px solid rgba(125, 211, 252, 0.28);
            border-radius: 8px;
            padding: 1.4rem 1.6rem;
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.88), rgba(30, 41, 59, 0.72));
            box-shadow: 0 18px 48px rgba(2, 6, 23, 0.28);
            margin-bottom: 1rem;
        }
        .hero h1 {
            color: #f8fafc;
            margin: 0 0 0.45rem 0;
            font-size: 2.25rem;
            letter-spacing: 0;
        }
        .hero p {
            color: #bae6fd;
            font-size: 1.08rem;
            margin: 0;
        }
        .section-title {
            color: #f8fafc;
            font-size: 1.35rem;
            font-weight: 700;
            margin: 0.35rem 0 0.45rem 0;
        }
        .note {
            color: #cbd5e1;
            border-left: 4px solid #38bdf8;
            padding: 0.4rem 0 0.4rem 0.75rem;
            margin: 0.4rem 0 1rem 0;
        }
        .token-box {
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 8px;
            background: rgba(15, 23, 42, 0.66);
            padding: 1rem;
            min-height: 5rem;
            line-height: 2.1;
            color: #e5e7eb;
            word-break: break-word;
        }
        .pos-token {
            display: inline-block;
            margin: 0.18rem 0.22rem 0.18rem 0;
            padding: 0.18rem 0.46rem;
            border-radius: 6px;
            color: #ffffff;
            font-weight: 650;
            font-size: 0.95rem;
        }
        .legend-chip {
            display: inline-block;
            margin: 0.18rem 0.42rem 0.18rem 0;
            padding: 0.16rem 0.48rem;
            border-radius: 6px;
            color: #ffffff;
            font-size: 0.86rem;
        }
        .comparison-card {
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 8px;
            background: rgba(15, 23, 42, 0.70);
            padding: 1rem;
            min-height: 8rem;
        }
        .comparison-card h3 {
            color: #bae6fd;
            font-size: 1.05rem;
            margin: 0 0 0.75rem 0;
        }
        .comparison-card p {
            color: #e5e7eb;
            line-height: 1.9;
            word-break: break-word;
            margin: 0;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(125, 211, 252, 0.18);
            border-radius: 8px;
            background: rgba(15, 23, 42, 0.55);
            padding: 0.85rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: rgba(125, 211, 252, 0.20);
            background: rgba(15, 23, 42, 0.42);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_text_box(text: str) -> None:
    """统一渲染可换行文本块。"""
    safe_text = html.escape(text) if text else "暂无内容"
    st.markdown(f'<div class="token-box">{safe_text}</div>', unsafe_allow_html=True)


def render_pos_tokens(pos_tokens: list[dict[str, str]]) -> None:
    """彩色展示词性标注结果。"""
    if not pos_tokens:
        render_text_box("")
        return

    parts = []
    for item in pos_tokens:
        word = html.escape(item["word"])
        flag = html.escape(item["flag"])
        category = item["category"]
        color = POS_COLORS.get(category, POS_COLORS["其他"])
        parts.append(
            f'<span class="pos-token" style="background:{color};">[{word}/{flag}]</span>'
        )
    st.markdown(f'<div class="token-box">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_pos_legend() -> None:
    """展示词性颜色图例。"""
    chips = [
        f'<span class="legend-chip" style="background:{color};">{category}</span>'
        for category, color in POS_COLORS.items()
    ]
    st.markdown("".join(chips), unsafe_allow_html=True)


def show_comparison_card(title: str, tokens: list[str]) -> None:
    """展示一种分词模式的结果。"""
    result = " / ".join(tokens) if tokens else "暂无结果"
    st.markdown(
        f"""
        <div class="comparison-card">
            <h3>{html.escape(title)}</h3>
            <p>{html.escape(result)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_style()

    st.markdown(
        """
        <div class="hero">
            <h1>中文词法分析与分词可视化平台</h1>
            <p>文本规范化｜中文分词｜词性标注｜算法对比</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "input_text" not in st.session_state:
        st.session_state.input_text = SAMPLE_TEXT

    input_col, button_col = st.columns([7, 1.4], vertical_alignment="bottom")
    with input_col:
        st.text_area(
            "请输入中文长文本",
            key="input_text",
            height=160,
            placeholder="在这里输入需要分析的中文文本……",
        )
    with button_col:
        if st.button("示例文本", use_container_width=True):
            st.session_state.input_text = SAMPLE_TEXT
            st.rerun()

    raw_text = st.session_state.input_text
    normalized_text = normalize_text(raw_text)
    tokens = jieba_tokenize(normalized_text)
    filtered_tokens = filter_tokens(tokens)
    freq_df = word_frequency_dataframe(tokens, top_n=5)
    pos_tokens = pos_tagging(normalized_text)

    st.divider()
    analysis_tab, comparison_tab = st.tabs(["词法分析", "分词算法对比"])

    with analysis_tab:
        with st.container(border=True):
            st.markdown('<div class="section-title">文本规范化</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="note">文本规范化有助于降低 NLP 数据噪声。</div>',
                unsafe_allow_html=True,
            )
            original_col, normalized_col = st.columns(2)
            with original_col:
                st.markdown("**原文本**")
                render_text_box(raw_text)
            with normalized_col:
                st.markdown("**规范化后文本**")
                render_text_box(normalized_text)

        st.divider()

        with st.container(border=True):
            st.markdown('<div class="section-title">中文分词</div>', unsafe_allow_html=True)
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("分词总数", len(tokens))
            metric_col2.metric("过滤后词数", len(filtered_tokens))
            metric_col3.metric("Top 高频词数", len(freq_df))

            st.markdown("**分词结果**")
            render_text_box(" ".join(tokens))

            table_col, chart_col = st.columns([1, 1.3])
            with table_col:
                st.markdown("**Top5 高频词统计**")
                st.dataframe(freq_df, use_container_width=True, hide_index=True)
            with chart_col:
                st.plotly_chart(build_word_frequency_bar(freq_df), use_container_width=True)

        st.divider()

        with st.container(border=True):
            st.markdown('<div class="section-title">词性标注</div>', unsafe_allow_html=True)
            render_pos_legend()
            render_pos_tokens(pos_tokens)

            pos_df = pd.DataFrame(pos_tokens)
            if not pos_df.empty:
                pos_df = pos_df.rename(
                    columns={"word": "词语", "flag": "词性标签", "category": "词性类别"}
                )
            st.markdown("**标注明细**")
            st.dataframe(pos_df, use_container_width=True, hide_index=True)

    with comparison_tab:
        with st.container(border=True):
            st.markdown('<div class="section-title">分词算法对比</div>', unsafe_allow_html=True)
            compare_text = st.text_input("测试歧义句", value=AMBIGUOUS_TEXT)

            exact_tokens = tokenize_by_mode(compare_text, mode="exact")
            full_tokens = tokenize_by_mode(compare_text, mode="full")
            search_tokens = tokenize_by_mode(compare_text, mode="search")

            col1, col2, col3 = st.columns(3)
            with col1:
                show_comparison_card("jieba 精确模式", exact_tokens)
            with col2:
                show_comparison_card("jieba 全模式", full_tokens)
            with col3:
                show_comparison_card("jieba 搜索引擎模式", search_tokens)

            st.divider()
            st.markdown("**算法分析说明**")
            st.markdown(
                """
                - 不同分词算法适用于不同场景
                - 搜索模式适合搜索引擎
                - 精确模式适合 NLP 分析
                - 中文存在歧义切分问题
                """
            )


if __name__ == "__main__":
    main()
