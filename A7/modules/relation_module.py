"""关系抽取模块。"""

import pandas as pd


TARGET_ENTITY_LABELS = ["PERSON", "ORG", "GPE"]


def extract_entities(doc):
    """从 spaCy 文档中提取 PERSON、ORG、GPE 实体。"""
    entities = []
    seen = set()

    for ent in doc.ents:
        if ent.label_ in TARGET_ENTITY_LABELS and ent.text not in seen:
            entities.append({"text": ent.text, "label": ent.label_})
            seen.add(ent.text)

    return entities


def sentence_has_word(sentence, words):
    """判断句子中是否包含某一组关键词。"""
    sentence_words = {token.text.lower() for token in sentence}
    sentence_lemmas = {token.lemma_.lower() for token in sentence}
    return bool(sentence_words.intersection(words) or sentence_lemmas.intersection(words))


def add_relation(relations, source, target, relation):
    """向关系列表中添加一条不重复的关系。"""
    item = {"source": source, "target": target, "relation": relation}

    if source != target and item not in relations:
        relations.append(item)


def extract_relations(doc):
    """基于已有实体和简单规则抽取实体关系。"""
    entities = extract_entities(doc)
    relations = []

    founder_words = {
        "found",
        "founded",
        "founder",
        "cofound",
        "cofounded",
        "created",
        "create",
        "started",
        "start",
        "launched",
        "launch",
    }
    location_words = {
        "in",
        "at",
        "from",
        "based",
        "located",
        "headquartered",
        "headquarter",
    }

    for sentence in doc.sents:
        sent_entities = [
            ent for ent in sentence.ents if ent.label_ in TARGET_ENTITY_LABELS
        ]
        persons = [ent.text for ent in sent_entities if ent.label_ == "PERSON"]
        orgs = [ent.text for ent in sent_entities if ent.label_ == "ORG"]
        gpes = [ent.text for ent in sent_entities if ent.label_ == "GPE"]

        if persons and orgs and sentence_has_word(sentence, founder_words):
            for person in persons:
                for org in orgs:
                    add_relation(relations, person, org, "FOUNDER_OF")

        if orgs and gpes and sentence_has_word(sentence, location_words):
            for org in orgs:
                for gpe in gpes:
                    add_relation(relations, org, gpe, "LOCATED_IN")

        if not relations and len(sent_entities) >= 2:
            add_relation(relations, sent_entities[0].text, sent_entities[1].text, "RELATED_TO")

    return entities, relations


def create_relation_dataframe(relations):
    """将关系列表转换为页面展示用的表格。"""
    rows = [
        {
            "Subject": relation["source"],
            "Relation": relation["relation"],
            "Object": relation["target"],
        }
        for relation in relations
    ]

    return pd.DataFrame(rows, columns=["Subject", "Relation", "Object"])
