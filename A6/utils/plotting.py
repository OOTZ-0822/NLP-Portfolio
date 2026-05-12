"""绘图工具函数。"""

from typing import Iterable, List

import matplotlib.pyplot as plt


def create_placeholder_bar_chart(
    labels: Iterable[str],
    values: Iterable[float],
    title: str,
    ylabel: str,
):
    """创建占位柱状图并返回 matplotlib Figure。"""
    label_list: List[str] = list(labels)
    value_list: List[float] = list(values)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(label_list, value_list, color="#4C78A8")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def create_placeholder_line_chart(
    x_values: Iterable[int],
    y_values: Iterable[float],
    title: str,
    xlabel: str,
    ylabel: str,
):
    """创建占位折线图并返回 matplotlib Figure。"""
    x_list: List[int] = list(x_values)
    y_list: List[float] = list(y_values)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x_list, y_list, marker="o", color="#F58518")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig

