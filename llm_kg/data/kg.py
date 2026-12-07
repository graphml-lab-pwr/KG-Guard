def graph_desc_to_nodes_triples_desc(graph_desc: str):
    nodes_desc, triples_desc = graph_desc.split("\n\n")
    assert "index" not in nodes_desc.splitlines()[0], "Index column in nodes_desc"
    return nodes_desc, triples_desc


def desc_to_entries(desc: str):
    desc = desc.strip()
    return desc.split("\n")[1:] if desc else []


def nodes_desc_to_dict(nodes_desc: str) -> dict[str, str]:
    assert "index" not in nodes_desc.splitlines()[0], "Index column in nodes_desc"
    entries = desc_to_entries(nodes_desc)
    result = {}
    for entry in entries:
        split_entry = entry.split(",")
        node = split_entry[0]
        attr = ",".join(split_entry[1:])
        result[node] = attr
    return result
