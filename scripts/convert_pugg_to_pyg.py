import asyncio
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import aiohttp
from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_dataset
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_incrementing
from tqdm import tqdm

from llm_kg.defaults import ROOT_PATH

WIKIDATA_API = "https://www.wikidata.org/w/api.php"
OUTPUT_PATH = ROOT_PATH / "data/datasets/PUGG_PyG"
PID_CACHE_PATH = ROOT_PATH / "data/datasets/pid_labels_cache.json"
USER_AGENT = "PUGG-converter/1.0"
BATCH_SIZE = 10
MAX_CONCURRENCY = 2
BFS_HOPS = 2
MAX_NODE_DEGREE = 1000
VAL_SIZE = 700


@retry(stop=stop_after_attempt(5), wait=wait_incrementing(increment=4))
async def _fetch_batch(session: aiohttp.ClientSession, sem: asyncio.Semaphore, pids: list[str]) -> dict[str, str]:
    params = {
        "action": "wbgetentities",
        "ids": "|".join(pids),
        "props": "labels",
        "languages": "pl|en",
        "format": "json",
    }
    async with sem:
        async with session.get(WIKIDATA_API, params=params) as resp:
            resp.raise_for_status()
            data = await resp.json()
        await asyncio.sleep(1)
    return {
        pid: label
        for pid, entity in data.get("entities", {}).items()
        if (label := (entity.get("labels", {}).get("pl") or entity.get("labels", {}).get("en") or {}).get("value"))
    }


def _load_cache(path: Path) -> dict[str, str]:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def _save_cache(path: Path, data: dict[str, str]) -> None:
    logger.info(f"Saving {len(data)} PID labels to cache")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


async def fetch_pid_labels(pids: list[str]) -> dict[str, str]:
    cache = _load_cache(PID_CACHE_PATH)
    missing = [p for p in pids if p not in cache]
    if not missing:
        logger.info("All PID labels loaded from cache")
        return {p: cache[p] for p in pids if p in cache}

    logger.info(f"Fetching {len(missing)}/{len(pids)} PID labels from Wikidata API ({len(pids) - len(missing)} cached)")
    batches = [missing[i : i + BATCH_SIZE] for i in range(0, len(missing), BATCH_SIZE)]
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    async with aiohttp.ClientSession(headers={"User-Agent": USER_AGENT}) as session:
        tasks = [_fetch_batch(session, sem, batch) for batch in batches]
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Fetching PID labels"):
            cache.update(await coro)

    cache |= {p: p for p in missing if p not in cache}

    _save_cache(PID_CACHE_PATH, cache)
    return {p: cache[p] for p in pids}


def build_adj(triples_ds: Dataset, seeds: set[str]) -> dict[str, list[tuple[str, str, str]]]:
    hop1: set[str] = set()
    for row in tqdm(triples_ds, desc="Building 1-hop frontier"):
        h, t = row["head"], row["tail"]
        if h in seeds or t in seeds:
            hop1.add(h)
            hop1.add(t)

    relevant = seeds | hop1
    adj: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for row in tqdm(triples_ds, desc="Building adjacency index"):
        h, r, t = row["head"], row["relation"], row["tail"]
        if h in relevant or t in relevant:
            triple = (h, r, t)
            adj[h].append(triple)
            adj[t].append(triple)
    return dict(adj)


def _filter_chunk(args: tuple) -> list[tuple[str, list]]:
    items, high_degree = args
    return [
        (node, [t for t in triples if t[0] not in high_degree and t[2] not in high_degree])
        for node, triples in items
        if node not in high_degree
    ]


def filter_high_degree_nodes(
    adj: dict[str, list[tuple[str, str, str]]], max_degree: int = MAX_NODE_DEGREE
) -> dict[str, list[tuple[str, str, str]]]:
    high_degree = frozenset(node for node, triples in adj.items() if len(triples) > max_degree)
    total_nodes = len(adj)
    logger.info(
        f"Filtering {len(high_degree)}/{total_nodes} nodes ({100 * len(high_degree) / total_nodes:.1f}%) with degree > {max_degree}"
    )
    if not high_degree:
        return adj
    items = list(adj.items())
    n = 20
    chunk_size = max(1, len(items) // n)
    chunks = [(items[i : i + chunk_size], high_degree) for i in range(0, len(items), chunk_size)]
    with Pool(n) as pool:
        results = list(tqdm(pool.imap(_filter_chunk, chunks), total=len(chunks), desc="Filtering high-degree nodes"))
    filtered = dict(pair for chunk in results for pair in chunk)
    total_triples_before = sum(len(t) for t in adj.values()) // 2
    total_triples_after = sum(len(t) for t in filtered.values()) // 2
    removed_triples = total_triples_before - total_triples_after
    logger.info(
        f"Removed {removed_triples}/{total_triples_before} triples ({100 * removed_triples / total_triples_before:.1f}%), {total_nodes - len(filtered)} nodes removed"
    )
    return filtered


def bfs(seeds: list[str], adj: dict[str, list[tuple[str, str, str]]]) -> set[tuple[str, str, str]]:
    triples: set[tuple[str, str, str]] = set()
    frontier, visited = set(seeds), set(seeds)
    for _ in range(BFS_HOPS):
        next_frontier: set[str] = set()
        for node in frontier:
            for triple in adj.get(node, []):
                triples.add(triple)
                neighbor = triple[2] if triple[0] == node else triple[0]
                if neighbor not in visited:
                    next_frontier.add(neighbor)
                    visited.add(neighbor)
        frontier = next_frontier
    return triples


def build_row(
    row: dict,
    adj: dict[str, list[tuple[str, str, str]]],
    entity_labels: dict[str, str],
    pid_labels: dict[str, str],
) -> dict:
    topic_qids, answer_qids = row["topic"], row["answer"]

    def el(q: str) -> str:
        return entity_labels.get(q) or q

    def pl(p: str) -> str:
        return pid_labels.get(p) or p

    resolved_answers = [el(q) for q in answer_qids]
    graph = [[el(h), pl(r), el(t)] for h, r, t in bfs(topic_qids, adj)]
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": resolved_answers,
        "q_entity": [el(q) for q in topic_qids],
        "a_entity": resolved_answers,
        "graph": graph,
    }


def main() -> None:
    triples_ds = load_dataset("clarin-pl/PUGG_KG", "1H_triples", split="train")
    unique_pids = list({row["relation"] for row in tqdm(triples_ds, desc="Extracting PIDs")})
    logger.info(f"Found {len(unique_pids)} unique PIDs")

    pid_labels = asyncio.run(fetch_pid_labels(unique_pids))
    logger.info(f"Resolved {len(pid_labels)}/{len(unique_pids)} PID labels")

    entity_labels = {
        row["entity"]: row["label_pl"]
        for row in tqdm(load_dataset("clarin-pl/PUGG_KG", "1H_labels_pl", split="train"), desc="Loading entity labels")
    }
    logger.info(f"Loaded {len(entity_labels)} entity labels")

    kbqa = load_dataset("clarin-pl/PUGG_KBQA", "all")
    seeds = {qid for ds in kbqa.values() for row in ds for qid in row["topic"]}
    logger.info(f"Collected {len(seeds)} seed entities from KBQA")
    adj = filter_high_degree_nodes(build_adj(triples_ds, seeds))

    features = Features(
        {
            "id": Value("string"),
            "question": Value("string"),
            "answer": Sequence(Value("large_string")),
            "q_entity": Sequence(Value("large_string")),
            "a_entity": Sequence(Value("large_string")),
            "graph": Sequence(Sequence(Value("large_string"))),
        }
    )
    dataset_dict = DatasetDict(
        {
            split: Dataset.from_generator(
                lambda ds=ds, split=split: (
                    built
                    for row in tqdm(ds, desc=f"Processing {split}")
                    if (built := build_row(row, adj, entity_labels, pid_labels))["graph"]
                ),
                features=features,
            )
            for split, ds in kbqa.items()
        }
    )

    split = dataset_dict["train"].train_test_split(test_size=VAL_SIZE, seed=42)
    dataset_dict["train"] = split["train"]
    dataset_dict["validation"] = split["test"]

    dataset_dict.save_to_disk(str(OUTPUT_PATH))
    logger.info(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
