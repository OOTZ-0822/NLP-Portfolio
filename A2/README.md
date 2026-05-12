# 双视角句法透视仪 syntax_visualizer

这是一个面向 NLP 课程实验与课堂展示的 Streamlit Web 项目。系统围绕同一个英文句子，从依存句法和成分句法两个视角展示句法结构，并加入句法歧义观察与核心论元提取。

## 1. 项目简介

项目名称：`syntax_visualizer`

核心目标：帮助学习者直观看到英文句子的依存关系、成分短语结构、PP Attachment Ambiguity，以及从依存树中抽取核心论元的方法。

默认示例句：

```text
The boy saw the man with the telescope.
```

## 2. 功能说明

- 依存句法分析：使用 spaCy 和 displaCy 自动生成依存句法 SVG 图。
- 成分句法分析：使用 benepar 生成 Constituency Tree，并使用 svgling 尽量图形化展示。
- 自动降级展示：如果 svgling 图形化失败，系统会自动展示清晰的缩进文本树。
- 句法歧义分析：重点观察 `with the telescope` 修饰 `saw` 还是 `man`。
- 第二个歧义测试句：`Fruit flies like a banana.`
- 核心论元提取：自动抽取 `ROOT`、`nsubj`、`dobj`、`pobj`。

## 3. 技术栈

- Python 3.10+
- Streamlit
- spaCy
- benepar
- NLTK
- pandas
- svgling

## 4. 安装方法

进入项目目录：

```bash
cd D:\NLP\A2
```

安装依赖：

```bash
pip install -r requirements.txt
```

## 5. 运行方法

启动 Streamlit：

```bash
streamlit run app.py
```

首次运行时，程序会自动检查并下载：

- spaCy 模型：`en_core_web_sm`
- benepar 模型：`benepar_en3`

因此不需要手动下载模型。

## 6. 依存句法简介

依存句法关注词与词之间的支配关系。每个词通常会依附到另一个词上，形成以核心谓词为中心的结构。

常见关系：

- `ROOT`：句子核心谓词
- `nsubj`：主语
- `dobj`：直接宾语
- `pobj`：介词宾语

## 7. 成分句法简介

成分句法关注短语如何组合成更大的短语或句子。它通常使用树形结构表示句子的层级组成。

常见标签：

- `S`：句子
- `NP`：名词短语
- `VP`：动词短语
- `PP`：介词短语

## 8. 句法歧义简介

句法歧义指同一句子可能对应多种句法结构。例如：

```text
The boy saw the man with the telescope.
```

其中 `with the telescope` 可能表示：

- 男孩用望远镜看见了那个人。
- 男孩看见了那个拿着望远镜的人。

这种现象称为 PP Attachment Ambiguity，即介词短语附着歧义。

另一个经典句子：

```text
Fruit flies like a banana.
```

它可以用于观察 `flies` 与 `like` 的词性选择如何影响句法结构。

## 9. 核心论元简介

核心论元是围绕谓词展开的关键句法成分。本项目基于 spaCy 的依存句法结果，抽取：

- 谓词核心：`ROOT`
- 主语：`nsubj`
- 直接宾语：`dobj`
- 介词宾语：`pobj`

这些信息可以作为信息抽取、事件抽取和语义角色分析的入门基础。

