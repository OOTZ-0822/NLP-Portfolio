"""词频可视化工具。"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_word_frequency_bar(freq_df: pd.DataFrame) -> go.Figure:
    """构建 Top5 高频词柱状图。"""
    if freq_df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="暂无可视化数据",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 18, "color": "#94a3b8"},
        )
    else:
        fig = px.bar(
            freq_df,
            x="词语",
            y="频次",
            text="频次",
            color="频次",
            color_continuous_scale=["#38bdf8", "#22c55e", "#f97316"],
        )
        fig.update_traces(
            marker_line_width=0,
            textposition="outside",
            hovertemplate="词语：%{x}<br>频次：%{y}<extra></extra>",
        )

    fig.update_layout(
        template="plotly_dark",
        title="Top5 高频词",
        title_font={"size": 20, "color": "#e5e7eb"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.48)",
        font={"color": "#e5e7eb", "family": "Microsoft YaHei, SimHei, sans-serif"},
        margin={"l": 20, "r": 20, "t": 56, "b": 20},
        height=360,
        coloraxis_showscale=False,
        xaxis_title="词语",
        yaxis_title="频次",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
    return fig
