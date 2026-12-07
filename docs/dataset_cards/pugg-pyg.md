---
pretty_name: "PUGG-PyG: Polish KBQA dataset for PyG"
license: cc-by-sa-4.0
language: [pl]
task_categories: [question-answering, graph-ml]
tags: [kbqa, knowledge-graph, pytorch-geometric]
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train-*.parquet
      - split: validation
        path: data/validation-*.parquet
      - split: test
        path: data/test-*.parquet
---

# PUGG-PyG

PUGG-PyG is a Polish knowledge base question answering (KBQA) dataset in PyTorch Geometric's
KBQA format. It is the graph input of KG-Guard, not the hallucination detection dataset. A row
contains the PUGG benchmark record `id`, `question`, `answer`, topic entities (`q_entity`),
answer entities (`a_entity`), and the graph as a list of `[head, relation, tail]` triples.
There are 3,589 train, 700 validation, and 1,081 test questions.

## Why this dataset

PyTorch Geometric's KBQA pipeline (`KGQABaseDataset`, used for WebQSP and CWQ) expects one row
per question with its own graph. PUGG ships questions and knowledge graph triples as separate
datasets, so we converted it to that format to run Polish KBQA through the same pipeline.

## Loading in PyG

Use `PUGGDataset` from the [KG-Guard repository](https://github.com/graphml-lab-pwr/KG-Guard):

```bash
git clone https://github.com/graphml-lab-pwr/KG-Guard
cd KG-Guard
pip install -r requirements.txt
```

```python
from llm_kg.data.pugg_dataset import PUGGDataset

train, val, test = (PUGGDataset("data/datasets/PUGG", split=split) for split in ("train", "val", "test"))
print(train[0])
```

Run it from the repository root. The first run downloads this dataset, embeds it with
[mmlw-retrieval-roberta-large](https://huggingface.co/sdadas/mmlw-retrieval-roberta-large) and
retrieves a PCST subgraph for each question. GPU is recommended.

## Conversion

The [conversion script](https://github.com/graphml-lab-pwr/KG-Guard/blob/master/scripts/convert_pugg_to_pyg.py)
uses the `all` configuration of
[PUGG KBQA](https://huggingface.co/datasets/clarin-pl/PUGG_KBQA/tree/2658e6038f63ed5cfd9d68ad6869af9938bb34ee)
and the `1H_triples` and `1H_labels_pl` configurations of
[PUGG KG](https://huggingface.co/datasets/clarin-pl/PUGG_KG/tree/e542338780de6d55020f3d9ecdaa6a07138cb0c5)
([Sawczyn et al., 2024](https://aclanthology.org/2024.findings-acl.652/)).
It resolves property labels using [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing)
(CC0 structured data), constructs two-hop graphs, filters nodes with degree above 1,000,
discards rows with empty graphs, and holds out a validation split from train with seed 42.

For details on how the dataset was created, see the paper *KG-Guard: Graph-Based Hallucination
Detection for Knowledge Base Question Answering*.

## Citation

```bibtex
@inproceedings{sawczyn-etal-2024-developing,
    title = "Developing {PUGG} for {P}olish: A Modern Approach to {KBQA}, {MRC}, and {IR} Dataset Construction",
    author = "Sawczyn, Albert  and
      Viarenich, Katsiaryna  and
      Wojtasik, Konrad  and
      Domoga{\l}a, Aleksandra  and
      Oleksy, Marcin  and
      Piasecki, Maciej  and
      Kajdanowicz, Tomasz",
    editor = "Ku, Lun-Wei  and
      Martins, Andre  and
      Srikumar, Vivek",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2024",
    month = aug,
    year = "2024",
    address = "Bangkok, Thailand",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.findings-acl.652/",
    doi = "10.18653/v1/2024.findings-acl.652",
    pages = "10978--10996"
}

@misc{sawczyn2026kgguardgraphbasedhallucinationdetection,
      title={KG-Guard: Graph-Based Hallucination Detection for Knowledge Base Question Answering},
      author={Albert Sawczyn and Piotr Bielak and Tomasz Kajdanowicz},
      year={2026},
      eprint={2606.00328},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2606.00328},
}
```

## License

[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), same as the upstream PUGG datasets.
