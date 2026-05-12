# Information Extraction & Knowledge Graph System

这是一个使用 Streamlit 构建的信息抽取与知识图谱教学项目。

当前已实现：

- NER 实体识别
- PERSON、ORG、GPE 实体高亮显示
- BIO Tagging 展示

## 运行方式

进入项目目录：

```bash
cd D:\NLP\A7
```

安装依赖：

```bash
pip install -r requirements.txt
```

启动项目：

```bash
streamlit run app.py
```

## 项目结构

```text
project/
├── app.py
├── requirements.txt
├── README.md
├── modules/
│   ├── ner_module.py
│   ├── relation_module.py
│   └── kg_module.py
└── assets/
```
