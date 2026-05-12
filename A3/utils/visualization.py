"""Plotly 可视化模块。"""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go


def create_lsa_scatter(lsa_df):
    """创建 LSA 二维散点图。"""
    fig = px.scatter(
        lsa_df,
        x="维度1",
        y="维度2",
        text="词",
        size="平均TF-IDF",
        color="平均TF-IDF",
        color_continuous_scale=["#22d3ee", "#a7f3d0", "#facc15"],
        title="LSA 词语二维语义空间",
        template="plotly_dark",
        height=560,
    )
    fig.update_traces(
        textposition="top center",
        marker=dict(line=dict(width=1, color="rgba(255,255,255,0.35)")),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.65)",
        font=dict(color="#e5e7eb", family="Microsoft YaHei, Segoe UI, Arial"),
        title=dict(font=dict(size=20)),
        margin=dict(l=20, r=20, t=58, b=20),
        coloraxis_colorbar=dict(title="权重"),
    )
    return fig


def create_similarity_bar(df, x_col: str = "Word", y_col: str = "Similarity", title: str = "相似词"):
    """创建相似词柱状图。"""
    fig = go.Figure(
        data=[
            go.Bar(
                x=df[x_col],
                y=df[y_col],
                marker_color="#38bdf8",
                text=[f"{value:.3f}" for value in df[y_col]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.65)",
        font=dict(color="#e5e7eb", family="Microsoft YaHei, Segoe UI, Arial"),
        margin=dict(l=20, r=20, t=52, b=20),
        yaxis=dict(range=[0, 1]),
    )
    return fig

