from llm_kg.data.kg import graph_desc_to_nodes_triples_desc, nodes_desc_to_dict


def answer_set_metrics(
    pred_ids: list[str],
    gold_names: list[str],
    node_name_to_id: dict[str, str],
) -> dict[str, float]:
    gold_ids = {node_name_to_id[name] for name in gold_names if name in node_name_to_id}
    pred_set = set(pred_ids) - {"unknown"}

    if not gold_ids and not pred_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "accuracy": 1.0, "exact_match": 1.0}
    if not gold_ids or not pred_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0, "exact_match": 0.0}

    tp = len(pred_set & gold_ids)
    precision = tp / len(pred_set)
    recall = tp / len(gold_ids)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = 1.0 if tp > 0 else 0.0
    exact_match = 1.0 if pred_set == gold_ids else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy, "exact_match": exact_match}


def _parse_entry(entry: dict) -> tuple[list[str], dict[str, str]]:
    nodes_desc, _ = graph_desc_to_nodes_triples_desc(entry["desc"])
    name_to_id = {v: k for k, v in nodes_desc_to_dict(nodes_desc).items()}
    gold_names = entry["label"].split("|") if isinstance(entry["label"], str) else entry["label"]
    return gold_names, name_to_id


def compute_split_metrics(split_data: list[dict], pred_column: str) -> dict[str, float]:
    agg: dict[str, list[float]] = {"precision": [], "recall": [], "f1": [], "accuracy": [], "exact_match": []}
    for entry in split_data:
        gold_names, name_to_id = _parse_entry(entry)
        m = answer_set_metrics(entry[pred_column], gold_names, name_to_id)
        for k in agg:
            agg[k].append(m[k])
    return {k: sum(v) / len(v) for k, v in agg.items()}


def per_example_hits(split_data: list[dict], pred_column: str) -> list[float]:
    hits = []
    for entry in split_data:
        gold_names, name_to_id = _parse_entry(entry)
        hits.append(answer_set_metrics(entry[pred_column], gold_names, name_to_id)["exact_match"])
    return hits


def build_combined(graph_split, refined_preds) -> list[dict]:
    return [
        {
            "desc": graph_split[i]["desc"],
            "label": graph_split[i]["label"],
            "qa_answer_initial": refined_preds[i]["qa_answer_initial"],
            "qa_answer_refined": refined_preds[i]["qa_answer_refined"],
            "n_refinement_iterations": refined_preds[i]["n_refinement_iterations"],
            "qa_answers_per_step": refined_preds[i].get("qa_answers_per_step"),
        }
        for i in range(len(graph_split))
    ]


def compute_per_step_metrics(combined: list[dict]) -> list[dict]:
    per_step = combined[0].get("qa_answers_per_step")
    if per_step is None:
        return []
    n_steps = len(per_step)
    result = []
    for s in range(n_steps):
        augmented = [{**e, "_step_answers": e["qa_answers_per_step"][s]} for e in combined]
        result.append(compute_split_metrics(augmented, "_step_answers"))
    return result


def compute_refinement_metrics(combined: list[dict]) -> dict:
    initial_metrics = compute_split_metrics(combined, "qa_answer_initial")
    refined_metrics = compute_split_metrics(combined, "qa_answer_refined")
    delta = {k: refined_metrics[k] - initial_metrics[k] for k in initial_metrics}

    initial_hits = per_example_hits(combined, "qa_answer_initial")
    refined_hits = per_example_hits(combined, "qa_answer_refined")
    successfully_refined = sum(1 for ih, rh in zip(initial_hits, refined_hits) if ih == 0.0 and rh == 1.0)
    n_initially_wrong = sum(1 for h in initial_hits if h == 0.0)

    by_n: dict[int, list] = {}
    for entry in combined:
        by_n.setdefault(entry["n_refinement_iterations"], []).append(entry)

    by_n_iterations = {
        n: {
            "n": len(entries),
            "initial": compute_split_metrics(entries, "qa_answer_initial"),
            "refined": compute_split_metrics(entries, "qa_answer_refined"),
        }
        for n, entries in sorted(by_n.items())
    }

    return {
        "n": len(combined),
        "initial": initial_metrics,
        "refined": refined_metrics,
        "delta": delta,
        "successfully_refined": successfully_refined,
        "n_initially_wrong": n_initially_wrong,
        "by_n_iterations": by_n_iterations,
        "per_step": compute_per_step_metrics(combined),
    }
