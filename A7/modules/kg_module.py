"""知识图谱模块。"""


ENTITY_COLORS = {
    "PERSON": "#ffd6a5",
    "ORG": "#caffbf",
    "GPE": "#9bf6ff",
}


def get_entity_color(label):
    """根据实体类型返回节点颜色。"""
    return ENTITY_COLORS.get(label, "#e5e7eb")


def create_knowledge_graph_html(entities, relations):
    """根据实体和关系生成可交互的 pyvis 知识图谱 HTML。"""
    from pyvis.network import Network

    graph = Network(
        height="540px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#111827",
        cdn_resources="in_line",
    )

    for entity in entities:
        graph.add_node(
            entity["text"],
            label=entity["text"],
            title=entity["label"],
            color=get_entity_color(entity["label"]),
        )

    node_names = {entity["text"] for entity in entities}
    for relation in relations:
        if relation["source"] not in node_names:
            graph.add_node(relation["source"], label=relation["source"], color="#e5e7eb")
        if relation["target"] not in node_names:
            graph.add_node(relation["target"], label=relation["target"], color="#e5e7eb")

        graph.add_edge(
            relation["source"],
            relation["target"],
            label=relation["relation"],
            title=relation["relation"],
            arrows="to",
        )

    graph.set_options(
        """
        var options = {
            "interaction": {
                "dragNodes": true,
                "dragView": true,
                "hover": true,
                "zoomView": true
            },
            "edges": {
                "font": {
                    "align": "middle"
                },
                "smooth": true
            },
            "physics": {
                "enabled": true,
                "stabilization": {
                    "iterations": 120
                }
            }
        }
        """
    )

    return graph.generate_html()
