import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


SENTIMENT_COLORS = {
    "Positive": "#22c55e",
    "Negative": "#ef4444",
    "Neutral": "#38bdf8",
}


def create_gauge(score: float, title: str = "模型置信度") -> go.Figure:
    """Create a technology-style confidence gauge chart."""
    percent = round(max(0.0, min(float(score), 1.0)) * 100, 2)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=percent,
            number={
                "suffix": "%",
                "font": {"size": 42, "color": "#f8fafc"},
            },
            title={
                "text": title,
                "font": {"size": 18, "color": "#cbd5e1"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#94a3b8",
                },
                "bar": {"color": "#22d3ee", "thickness": 0.24},
                "bgcolor": "rgba(15, 23, 42, 0.45)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.5)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(239, 68, 68, 0.30)"},
                    {"range": [50, 75], "color": "rgba(250, 204, 21, 0.28)"},
                    {"range": [75, 100], "color": "rgba(34, 197, 94, 0.30)"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 4},
                    "thickness": 0.72,
                    "value": percent,
                },
            },
        )
    )
    fig.update_layout(
        height=320,
        margin={"l": 24, "r": 24, "t": 44, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
    )
    return fig


def create_sentiment_pie(counts_df: pd.DataFrame) -> go.Figure:
    """Create a pie chart for overall public opinion distribution."""
    fig = px.pie(
        counts_df,
        names="中文标签",
        values="数量",
        hole=0.42,
        color="情感标签",
        color_discrete_map=SENTIMENT_COLORS,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        marker={"line": {"color": "rgba(15, 23, 42, 0.9)", "width": 2}},
    )
    fig.update_layout(
        title="整体口碑占比",
        height=390,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        legend_title_text="情感类别",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def create_sentiment_bar(counts_df: pd.DataFrame) -> go.Figure:
    """Create a bar chart for sentiment counts."""
    fig = px.bar(
        counts_df,
        x="中文标签",
        y="数量",
        color="情感标签",
        text="数量",
        color_discrete_map=SENTIMENT_COLORS,
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    fig.update_layout(
        title="各情感数量统计",
        height=390,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        xaxis_title="情感类别",
        yaxis_title="评论数量",
        showlegend=False,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.18)", rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return fig
