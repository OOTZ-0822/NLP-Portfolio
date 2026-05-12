import pandas as pd
import streamlit as st

from utils.charts import create_gauge, create_sentiment_bar, create_sentiment_pie
from utils.mock_data import generate_mock_comments
from utils.sentiment_model import predict_sentiment


st.set_page_config(
    page_title="细粒度情感分析与舆情监测平台",
    layout="wide",
)


LABEL_CN = {
    "Positive": "正向",
    "Negative": "负向",
    "Neutral": "中性",
}

LABEL_STYLE = {
    "Positive": ("#22c55e", "积极口碑"),
    "Negative": ("#ef4444", "风险信号"),
    "Neutral": ("#38bdf8", "客观中性"),
}


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 8% 12%, rgba(34, 211, 238, 0.12), transparent 28%),
                radial-gradient(circle at 90% 8%, rgba(59, 130, 246, 0.12), transparent 30%),
                linear-gradient(135deg, #020617 0%, #0f172a 48%, #111827 100%);
            color: #e5e7eb;
        }
        .main-header {
            padding: 1.4rem 1.2rem 1rem 1.2rem;
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 14px;
            background: rgba(15, 23, 42, 0.72);
            box-shadow: 0 18px 60px rgba(2, 6, 23, 0.32);
        }
        .main-header h1 {
            margin: 0;
            color: #f8fafc;
            font-size: 2.1rem;
            letter-spacing: 0;
        }
        .main-header p {
            margin-top: 0.55rem;
            color: #cbd5e1;
            font-size: 1.02rem;
        }
        .section-card {
            padding: 1rem 1.1rem;
            margin: 0.65rem 0;
            border: 1px solid rgba(148, 163, 184, 0.20);
            border-radius: 12px;
            background: rgba(15, 23, 42, 0.62);
        }
        .result-card {
            padding: 1rem;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            background: rgba(2, 6, 23, 0.36);
            min-height: 142px;
        }
        .result-label {
            font-size: 1.8rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }
        .subtle {
            color: #cbd5e1;
            line-height: 1.7;
        }
        .stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(34, 211, 238, 0.35);
            background: rgba(15, 23, 42, 0.72);
            color: #e2e8f0;
        }
        .stButton > button:hover {
            border-color: #22d3ee;
            color: #ffffff;
        }
        div[data-testid="stMetric"] {
            padding: 1rem;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            background: rgba(15, 23, 42, 0.58);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def label_badge(label: str, score: float) -> None:
    color, meaning = LABEL_STYLE.get(label, ("#38bdf8", "模型结果"))
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label" style="color:{color};">{label} / {LABEL_CN.get(label, label)}</div>
            <div class="subtle">模型置信度：<b>{score:.2%}</b></div>
            <div class="subtle">业务解释：{meaning}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def analyze_text(text: str, empty_warning: str = "请输入需要分析的文本。"):
    if not text.strip():
        st.warning(empty_warning)
        return None

    with st.spinner("模型正在分析文本情感，请稍候..."):
        return predict_sentiment(text)


def render_basic_tab() -> None:
    st.subheader("单文本情感分析")
    st.markdown(
        """
        <div class="section-card subtle">
        在真实商业系统中，不仅需要情感类别，还需要概率置信度，用于风险评估与决策。
        </div>
        """,
        unsafe_allow_html=True,
    )

    examples = {
        "好评示例": "这款手机真的太棒了，运行非常流畅。",
        "差评示例": "电池续航太差，用半小时就没电了。",
        "中性示例": "今天收到快递了。",
    }
    example_cols = st.columns(3)
    for col, (button_text, sample_text) in zip(example_cols, examples.items()):
        if col.button(button_text, use_container_width=True):
            st.session_state["basic_text"] = sample_text

    user_text = st.text_area(
        "输入中文商品评论",
        key="basic_text",
        height=135,
        placeholder="例如：这款手机真的太棒了，运行非常流畅。",
    )

    if st.button("开始分析", type="primary", use_container_width=True):
        result = analyze_text(user_text)
        if result:
            left, right = st.columns([0.9, 1.1])
            with left:
                label_badge(result["label"], result["score"])
                st.info("Positive 表示正向情绪，Negative 表示负向情绪，Neutral 表示中性或低置信度判断。")
            with right:
                st.plotly_chart(create_gauge(result["score"]), use_container_width=True)


def render_explicit_implicit_tab() -> None:
    st.subheader("显式 vs 隐式情感识别")
    st.markdown(
        """
        <div class="section-card subtle">
        <b>显式情感</b>：包含明显褒贬词，例如“太垃圾了”“非常满意”。<br>
        <b>隐式情感</b>：没有明显情绪词，但能反映用户态度，例如“手机玩游戏半小时就没电了”。
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("填入测试样例", use_container_width=True):
        st.session_state["explicit_text"] = "这屏幕画质太垃圾了"
        st.session_state["implicit_text"] = "在太阳底下根本看不清屏幕上的字"

    input_col1, input_col2 = st.columns(2)
    with input_col1:
        explicit_text = st.text_area(
            "显式情感评价",
            key="explicit_text",
            height=140,
            placeholder="例如：这屏幕画质太垃圾了",
        )
    with input_col2:
        implicit_text = st.text_area(
            "隐式客观描述",
            key="implicit_text",
            height=140,
            placeholder="例如：在太阳底下根本看不清屏幕上的字",
        )

    if st.button("对比分析", type="primary", use_container_width=True):
        if not explicit_text.strip() or not implicit_text.strip():
            st.warning("请同时填写显式情感评价和隐式客观描述。")
            return

        with st.spinner("模型正在进行对比分析..."):
            explicit_result = predict_sentiment(explicit_text)
            implicit_result = predict_sentiment(implicit_text)

        result_col1, result_col2 = st.columns(2)
        with result_col1:
            st.markdown("#### 显式情感评价")
            label_badge(explicit_result["label"], explicit_result["score"])
            st.caption(f"模型分析结果：{LABEL_CN.get(explicit_result['label'], explicit_result['label'])}，置信度 {explicit_result['score']:.2%}")
        with result_col2:
            st.markdown("#### 隐式客观描述")
            label_badge(implicit_result["label"], implicit_result["score"])
            st.caption(f"模型分析结果：{LABEL_CN.get(implicit_result['label'], implicit_result['label'])}，置信度 {implicit_result['score']:.2%}")

        st.warning("小型深度学习模型对隐式情感理解能力有限，真实系统通常会结合更大模型、领域词典和人工复核。")


def build_counts_df(result_df: pd.DataFrame) -> pd.DataFrame:
    order = ["Positive", "Negative", "Neutral"]
    counts = result_df["情感标签"].value_counts().reindex(order, fill_value=0)
    return pd.DataFrame(
        {
            "情感标签": order,
            "中文标签": [LABEL_CN[label] for label in order],
            "数量": [int(counts[label]) for label in order],
        }
    )


def render_dashboard_tab() -> None:
    st.subheader("Opinion Mining Dashboard")
    st.markdown(
        """
        <div class="section-card subtle">
        该模块模拟电商评论舆情监测流程：批量收集评论、调用情感模型、统计口碑结构，并用图表辅助业务决策。
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("生成测试舆情数据", type="primary", use_container_width=True):
        st.session_state["mock_comments"] = generate_mock_comments()

    comments = st.session_state.get("mock_comments", [])
    if not comments:
        st.info("点击上方按钮生成 10~15 条模拟商品评论。")
        return

    with st.spinner("正在批量分析评论情感..."):
        rows = []
        for index, comment in enumerate(comments, start=1):
            result = predict_sentiment(comment)
            rows.append(
                {
                    "序号": index,
                    "评论内容": comment,
                    "情感标签": result["label"],
                    "中文标签": LABEL_CN.get(result["label"], result["label"]),
                    "置信度": round(result["score"], 4),
                    "置信度百分比": f"{result['score']:.2%}",
                }
            )

    result_df = pd.DataFrame(rows)
    counts_df = build_counts_df(result_df)
    counts_map = dict(zip(counts_df["情感标签"], counts_df["数量"]))

    metric_cols = st.columns(3)
    metric_cols[0].metric("Positive 正向", counts_map.get("Positive", 0))
    metric_cols[1].metric("Negative 负向", counts_map.get("Negative", 0))
    metric_cols[2].metric("Neutral 中性", counts_map.get("Neutral", 0))

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(create_sentiment_pie(counts_df), use_container_width=True)
    with chart_col2:
        st.plotly_chart(create_sentiment_bar(counts_df), use_container_width=True)

    st.markdown("#### 批量情感分析结果")
    st.dataframe(
        result_df[["序号", "评论内容", "情感标签", "中文标签", "置信度百分比"]],
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    inject_style()
    st.markdown(
        """
        <div class="main-header">
            <h1>细粒度情感分析与舆情监测 Web 平台</h1>
            <p>基于 Hugging Face Transformers 的中文商品评论情感识别、显式/隐式情感对比与舆情可视化分析。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "基础情感分析",
            "显式 vs 隐式情感识别",
            "舆情分析可视化仪表盘",
        ]
    )

    with tab1:
        render_basic_tab()
    with tab2:
        render_explicit_implicit_tab()
    with tab3:
        render_dashboard_tab()


if __name__ == "__main__":
    main()
