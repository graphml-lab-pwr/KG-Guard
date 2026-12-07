---
pretty_name: "KG-Guard: WebQuestionsSP Hallucination Detection"
license: cc-by-sa-4.0
language: [en]
task_categories: [graph-ml]
tags: [hallucination-detection, knowledge-graph, kbqa]
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.parquet
      - split: val
        path: data/val.parquet
      - split: test
        path: data/test.parquet
---

# KG-Guard: WebQuestionsSP

The WebQuestionsSP portion of Table 1 in *KG-Guard: Graph-Based Hallucination Detection for Knowledge Base Question Answering* (Albert Sawczyn, Piotr Bielak, and Tomasz Kajdanowicz). It contains 2,826 train, 246 validation (`val`), and 1,628 test questions. These are the original input splits; they exclude the separate validation resampling used in detector experiments.

Each row contains a release-local `id`, `question`, `gold_answers`, proposed `answers` (`node_id`, `text`, `label`), and the retrieved subgraph (`nodes` with `id` and `text`, and directed `triples` with `source`, `relation`, and `target`). Node IDs are graph references, not necessarily original Freebase identifiers.

The `default` configuration contains Llama 4 Scout predictions. Available `gemma-4-e4b-it` and `gpt-oss-20b` configurations use the same questions, split assignments, and retrieved graphs, with answers and labels from the named model.

We used structured KAPING on PCST-retrieved subgraphs. A proposal is `correct` if its node resolves from a gold answer by exact node-text match in the saved graph, and `hallucinated` otherwise. This label is relative to benchmark gold answers, not an independent judgment of truth. `unknown` is encoded as `abstained` with null node ID and text. Exclude abstentions when training a node classifier. For details on how the dataset was created, see the paper.

## Citation

```bibtex
@misc{sawczyn2026kgguard,
  title         = {{KG-Guard}: Graph-Based Hallucination Detection for Knowledge Base Question Answering},
  author        = {Albert Sawczyn and Piotr Bielak and Tomasz Kajdanowicz},
  year          = {2026},
  eprint        = {2606.00328},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2606.00328}
}
```

## License

[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Adapted from [WebQuestionsSP](https://www.microsoft.com/en-us/download/details.aspx?id=52763) via [RoG-webqsp](https://huggingface.co/datasets/rmanluo/RoG-webqsp), with graphs from [Freebase](https://developers.google.com/freebase/data) (CC BY 2.5).

See the [code and export instructions](https://github.com/graphml-lab-pwr/KG-Guard) and the [dataset collection](https://huggingface.co/collections/graphml-lab-pwr/kg-guard-datasets).
