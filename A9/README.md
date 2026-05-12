# sentiment_dashboard

## 1. 项目简介

本项目是一个面向 NLP 课程实验的 Streamlit Web 应用：**细粒度情感分析与舆情监测 Web 平台**。系统支持中文商品评论情感分析、显式与隐式情感对比，以及批量评论舆情可视化展示。

## 2. 功能说明

- **基础情感分析**：输入单条中文商品评论，输出 Positive、Negative、Neutral 三类情感结果，并展示中文标签和模型置信度。
- **置信度仪表盘**：使用 Plotly Gauge Chart 展示模型 confidence score，适合课堂演示概率置信度的业务含义。
- **显式 vs 隐式情感识别**：对明显包含褒贬词的文本与客观描述类文本分别进行情感分析，帮助理解隐式情感识别难点。
- **舆情分析可视化仪表盘**：自动生成 10~15 条模拟商品评论，批量分析情感，统计三类情感数量，并绘制饼图和柱状图。

## 3. 技术栈

- Python 3.10+
- Streamlit
- Hugging Face Transformers
- PyTorch
- Plotly
- pandas

## 4. 安装方法

建议先进入项目目录：

```bash
cd D:\NLP\A9
```

安装依赖：

```bash
pip install -r requirements.txt
```

## 5. 运行方式

```bash
streamlit run app.py
```

运行后浏览器会自动打开本地页面。如果没有自动打开，可以根据终端提示访问类似地址：

```text
http://localhost:8501
```

## 6. 模型说明

项目默认使用 Hugging Face 模型：

```text
lxyuan/distilbert-base-multilingual-cased-sentiments-student
```

任务类型：

```text
sentiment-analysis
```

首次运行时，Transformers 会自动从 Hugging Face 下载模型并缓存到本机。后续运行会直接读取缓存。项目在 `utils/sentiment_model.py` 中使用 `lru_cache` 缓存 pipeline，避免 Streamlit 交互刷新时重复加载模型。

## 7. 情感分析原理简介

情感分析是自然语言处理中的经典任务，目标是判断文本表达的主观态度。常见输出包括：

- Positive：正向情感，例如满意、喜欢、推荐。
- Negative：负向情感，例如失望、差评、投诉。
- Neutral：中性表达，或模型置信度不足时的保守判断。

本项目使用基于 Transformer 的预训练语言模型。模型会把文本编码为语义向量，再通过分类层输出不同情感类别的概率分布。页面展示的置信度即模型对当前预测类别的 confidence score。

## 8. 舆情监测应用场景

舆情监测可以帮助企业和组织快速理解大量用户反馈，例如：

- 电商平台商品评论分析
- 新产品发布后的用户口碑跟踪
- 售后投诉和负面风险预警
- 品牌社交媒体情绪趋势观察
- 运营活动效果评估

在真实业务中，情感分析通常会结合时间趋势、关键词抽取、主题聚类、人工复核和告警策略，从而形成更完整的舆情监测系统。
