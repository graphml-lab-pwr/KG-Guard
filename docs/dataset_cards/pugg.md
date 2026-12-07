---
pretty_name: "KG-Guard: PUGG Hallucination Detection"
license: cc-by-sa-4.0
language: [pl]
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

# KG-Guard: PUGG

The PUGG portion of Table 1 in *KG-Guard: Graph-Based Hallucination Detection for Knowledge Base Question Answering* (Albert Sawczyn, Piotr Bielak, and Tomasz Kajdanowicz). It contains 3,589 train, 700 validation (`val`), and 1,081 test questions.

The `default` configuration contains Llama 4 Scout predictions and is the configuration reported in Table 1. Available `gemma-4-e4b-it` and `gpt-oss-20b` configurations use the same questions, split assignments, and retrieved graphs, with answers and labels from the named model.

Each row contains a release-local `id`, `question`, `gold_answers`, proposed `answers` (`node_id`, `text`, `label`), and the retrieved subgraph (`nodes` with `id` and `text`, and directed `triples` with `source`, `relation`, and `target`). Node IDs are graph references, not necessarily original Wikidata identifiers.

We used structured KAPING on PCST-retrieved subgraphs. A proposal is `correct` if its node resolves from a gold answer by exact node-text match in the saved graph, and `hallucinated` otherwise. This label is relative to benchmark gold answers, not an independent judgment of truth. `unknown` is encoded as `abstained` with null node ID and text. Exclude abstentions when training a node classifier. For details on how the dataset was created, see the paper.

Some saved proposals do not resolve to a node in the graph. They retain the raw proposal in `node_id`, with null `text` and label `hallucinated`. They count in Table 1 but are not graph-node classification examples. To extract those examples, use only answers whose `node_id` appears in `nodes`.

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

@inproceedings{sawczyn2024pugg,
  title     = {Developing {PUGG} for {P}olish: A Modern Approach to {KBQA}, {MRC}, and {IR} Dataset Construction},
  author    = {Sawczyn, Albert and Viarenich, Katsiaryna and Wojtasik, Konrad and Domoga{\l}a, Aleksandra and
               Oleksy, Marcin and Piasecki, Maciej and Kajdanowicz, Tomasz},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2024},
  year      = {2024},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2024.findings-acl.652/},
  doi       = {10.18653/v1/2024.findings-acl.652},
  pages     = {10978--10996}
}
```

## License

[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Adapted from [PUGG KBQA](https://huggingface.co/datasets/clarin-pl/PUGG_KBQA/tree/2658e6038f63ed5cfd9d68ad6869af9938bb34ee) and [PUGG KG](https://huggingface.co/datasets/clarin-pl/PUGG_KG/tree/e542338780de6d55020f3d9ecdaa6a07138cb0c5) ([Sawczyn et al., 2024](https://aclanthology.org/2024.findings-acl.652/)).

See the [code and export instructions](https://github.com/graphml-lab-pwr/KG-Guard) and the [dataset collection](https://huggingface.co/collections/graphml-lab-pwr/kg-guard-datasets).
