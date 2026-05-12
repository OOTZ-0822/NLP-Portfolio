"""篇章分析综合平台 Streamlit 应用入口。"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.coref_module import highlight_clusters, resolve_coreference
from utils.data_loader import get_boundary_token, load_neural_edu_sample
from utils.discourse_parser import extract_discourse_relation
from utils.edu_segmenter import get_spacy_status, rule_based_edu_segment
from utils.visualization import (
    render_argument_card,
    render_cluster_summary,
    render_discourse_highlight,
    render_edu_cards,
)


st.set_page_config(
    page_title="篇章分析综合平台",
    layout="wide",
)


DEFAULT_DISCOURSE_TEXT = (
    "Third-quarter sales in Europe were exceptionally strong, boosted by promotional programs "
    "and new products - although weaker foreign currencies reduced the company's earnings."
)
DEFAULT_COREF_TEXT = (
    "Barack Obama was born in Hawaii. He was elected president in 2008. "
    "His presidency changed American politics."
)


def inject_style() -> None:
    """注入轻量 CSS，形成现代科技风 Dashboard。"""

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        .main-title {
            font-size: 2.45rem;
            font-weight: 800;
            letter-spacing: 0;
            margin-bottom: 0.25rem;
        }
        .subtitle {
            color: #64748b;
            font-size: 1.02rem;
            margin-bottom: 1.2rem;
        }
        .dashboard-panel {
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(255, 255, 255, 0.72);
            border-radius: 8px;
            padding: 1rem;
            margin: 0.7rem 0 1rem 0;
        }
        .metric-row {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1rem 0;
        }
        .mini-metric {
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 8px;
            padding: 0.75rem;
            background: rgba(248, 250, 252, 0.78);
        }
        .mini-metric-label {
            color: #64748b;
            font-size: 0.78rem;
            margin-bottom: 0.25rem;
        }
        .mini-metric-value {
            font-size: 1.35rem;
            font-weight: 750;
            color: #0f172a;
        }
        .edu-list-title {
            font-weight: 750;
            margin: 0.25rem 0 0.75rem 0;
        }
        .edu-list {
            display: flex;
            flex-direction: column;
            gap: 0.7rem;
        }
        .edu-card {
            border: 1px solid rgba(14, 165, 233, 0.32);
            border-left: 4px solid #0ea5e9;
            background: rgba(240, 249, 255, 0.88);
            border-radius: 8px;
            padding: 0.78rem 0.86rem;
            overflow-wrap: anywhere;
        }
        .edu-index {
            color: #0369a1;
            font-size: 0.78rem;
            font-weight: 750;
            margin-bottom: 0.25rem;
        }
        .edu-text {
            color: #0f172a;
            line-height: 1.55;
        }
        .boundary-token {
            background: #facc15;
            color: #111827;
            border-radius: 5px;
            padding: 0.05rem 0.25rem;
            font-weight: 750;
        }
        .highlight-box {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 8px;
            padding: 1rem;
            background: rgba(248, 250, 252, 0.86);
            color: #0f172a;
            line-height: 1.75;
            overflow-wrap: anywhere;
        }
        .connective-chip {
            color: #111827;
            border-radius: 6px;
            padding: 0.12rem 0.38rem;
            margin: 0 0.08rem;
            display: inline-block;
        }
        .argument-card {
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 8px;
            padding: 1rem;
            min-height: 135px;
            color: #0f172a;
            overflow-wrap: anywhere;
        }
        .argument-title {
            font-weight: 800;
            margin-bottom: 0.5rem;
        }
        .argument-text {
            line-height: 1.65;
        }
        .coref-mention {
            color: #0f172a;
            border-radius: 6px;
            padding: 0.08rem 0.3rem;
            font-weight: 750;
            border: 1px solid rgba(15, 23, 42, 0.14);
        }
        @media (prefers-color-scheme: dark) {
            .subtitle { color: #cbd5e1; }
            .dashboard-panel {
                background: rgba(15, 23, 42, 0.72);
                border-color: rgba(148, 163, 184, 0.28);
            }
            .mini-metric {
                background: rgba(30, 41, 59, 0.78);
                border-color: rgba(148, 163, 184, 0.22);
            }
            .mini-metric-value { color: #f8fafc; }
        }
        @media (max-width: 760px) {
            .metric-row { grid-template-columns: 1fr; }
            .main-title { font-size: 2rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False, ttl=3600)
def cached_edu_sample():
    """缓存远程样例，避免 Streamlit 每次交互都请求 GitHub。"""

    return load_neural_edu_sample()


def render_metric_row(items: list[tuple[str, str]]) -> None:
    """渲染顶部小指标。"""

    html = ["<div class='metric-row'>"]
    for label, value in items:
        html.append(
            "<div class='mini-metric'>"
            f"<div class='mini-metric-label'>{label}</div>"
            f"<div class='mini-metric-value'>{value}</div>"
            "</div>"
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def tab_edu() -> None:
    st.subheader("话语分割 EDU")
    st.markdown(
        "EDU 是最小话语单元。神经网络模型可以学习长距离依赖，"
        "Restricted Self-attention 可提升边界识别能力。"
    )

    sample = cached_edu_sample()
    status = get_spacy_status()
    if sample.used_fallback:
        st.warning(f"远程样例获取失败，已使用本地 fallback 文本。原因：{sample.error}")
    if status["warning"]:
        st.warning(status["warning"])

    with st.container(border=True):
        st.caption(f"数据来源：{sample.source}")
        st.write(sample.text)

    baseline_edus = rule_based_edu_segment(sample.text)
    ground_truth = [
        {"id": index, "text": edu, "boundary_token": get_boundary_token(edu)}
        for index, edu in enumerate(sample.edus, start=1)
    ]

    render_metric_row(
        [
            ("规则 Baseline EDU 数", str(len(baseline_edus))),
            ("Ground Truth EDU 数", str(len(ground_truth))),
            ("spaCy Parser", "可用" if status["has_parser"] else "fallback"),
        ]
    )

    left, right = st.columns(2)
    with left:
        st.markdown(render_edu_cards(baseline_edus, "规则 Baseline"), unsafe_allow_html=True)
    with right:
        st.markdown(render_edu_cards(ground_truth, "NeuralEDUSeg Ground Truth"), unsafe_allow_html=True)

    st.divider()
    st.markdown("**边界对照表**")
    max_len = max(len(baseline_edus), len(ground_truth))
    rows = []
    for index in range(max_len):
        rows.append(
            {
                "序号": index + 1,
                "规则 Baseline": baseline_edus[index]["text"] if index < len(baseline_edus) else "",
                "真实 EDU": ground_truth[index]["text"] if index < len(ground_truth) else "",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def tab_discourse() -> None:
    st.subheader("浅层篇章分析")
    st.markdown("基于 PDTB 显式连接词词典，演示连接词识别、关系类别标注和 Arg1 / Arg2 抽取。")

    text = st.text_area(
        "输入句子",
        value=DEFAULT_DISCOURSE_TEXT,
        height=120,
        key="discourse_text",
    )
    result = extract_discourse_relation(text)
    connectives = result["connectives"]
    relation = result["relation"]

    st.markdown("**显式连接词标注**")
    st.markdown(render_discourse_highlight(text, connectives), unsafe_allow_html=True)

    if not connectives:
        st.info("未发现当前词典中的显式连接词。")
        return

    connective_rows = [
        {
            "连接词": item["connective"],
            "PDTB 类别": item["category"],
            "标签": item["label"],
            "是否歧义": "是" if item["ambiguous"] else "否",
        }
        for item in connectives
    ]
    st.dataframe(pd.DataFrame(connective_rows), use_container_width=True, hide_index=True)

    if relation:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(render_argument_card("Arg1", str(relation["arg1"]), "#dbeafe"), unsafe_allow_html=True)
        with col2:
            st.markdown(render_argument_card("Arg2", str(relation["arg2"]), "#dcfce7"), unsafe_allow_html=True)

        if relation.get("ambiguous") or any(item["normalized"] == "since" for item in connectives):
            st.warning("显式连接词存在语义歧义问题。since 可能表示时间关系，也可能表示因果关系。")
        else:
            st.warning("显式连接词存在语义歧义问题。完整 PDTB 分析通常还需要上下文和语义判断。")

    st.divider()
    st.markdown(
        """
        **PDTB 连接词词典**

        Temporal：when, after, before  
        Contingency：because, since  
        Comparison：but, although  
        Expansion：and, or
        """
    )


def tab_coref() -> None:
    st.subheader("指代消解")
    st.markdown(
        "Coreference 用于识别同一实体，支持跨句回指。Mention Ranking 是现代方法核心思想之一："
        "模型为候选 mention 配对打分，并选择最可能共指的先行词。"
    )

    text = st.text_area(
        "输入文本",
        value=DEFAULT_COREF_TEXT,
        height=130,
        key="coref_text",
    )
    use_fastcoref = st.toggle("优先使用 fastcoref 模型", value=True)

    if st.button("运行指代消解", type="primary", use_container_width=True):
        with st.spinner("正在加载模型并分析 Coreference Clusters..."):
            result = resolve_coreference(text, use_fastcoref=use_fastcoref)
        st.session_state["coref_result"] = result
        st.session_state["coref_source_text"] = text

    result = st.session_state.get("coref_result")
    source_text = st.session_state.get("coref_source_text", text)
    if not result:
        st.info("点击按钮后将运行 fastcoref。首次使用可能需要下载模型，请稍等。")
        return

    if result["used_fallback"]:
        message = "fastcoref 不可用，已启用规则 fallback。"
        if result.get("error"):
            message += f" 原因：{result['error']}"
        st.warning(message)
    else:
        st.success("已使用 fastcoref 完成指代消解。")

    clusters = result["clusters"]
    render_metric_row(
        [
            ("分析引擎", str(result["engine"])),
            ("Cluster 数", str(len(clusters))),
            ("Mention 数", str(sum(len(cluster) for cluster in clusters))),
        ]
    )

    st.markdown("**Mention 高亮**")
    st.markdown(highlight_clusters(source_text, clusters), unsafe_allow_html=True)

    st.markdown("**Coreference Clusters**")
    st.code(render_cluster_summary(clusters), language="text")


def main() -> None:
    inject_style()
    st.markdown("<div class='main-title'>篇章分析综合平台</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>EDU Segmentation｜Discourse Parsing｜Coreference Resolution</div>",
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["话语分割 EDU", "浅层篇章分析", "指代消解"])
    with tabs[0]:
        tab_edu()
    with tabs[1]:
        tab_discourse()
    with tabs[2]:
        tab_coref()


if __name__ == "__main__":
    main()
