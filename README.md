# KG-Guard: Graph-Based Hallucination Detection for Knowledge Base Question Answering

🎉 **Our paper was accepted at NeurIPS 2026** 🎉

Albert Sawczyn, Piotr Bielak, Tomasz Kajdanowicz — Wrocław University of Science and Technology

KG-Guard detects hallucinated answers in knowledge base question answering (KBQA). A GNN
classifies each answer node proposed by an LLM, using the question and the retrieved
knowledge graph subgraph.

## Datasets

The hallucination detection datasets are available in the
[KG-Guard collection](https://huggingface.co/collections/graphml-lab-pwr/kg-guard-datasets) on Hugging Face:

- [`kg-guard-webqsp-hallu`](https://huggingface.co/datasets/graphml-lab-pwr/kg-guard-webqsp-hallu)
- [`kg-guard-cwq-hallu`](https://huggingface.co/datasets/graphml-lab-pwr/kg-guard-cwq-hallu)
- [`kg-guard-pugg-hallu`](https://huggingface.co/datasets/graphml-lab-pwr/kg-guard-pugg-hallu)

```python
from datasets import load_dataset

dataset = load_dataset("graphml-lab-pwr/kg-guard-webqsp-hallu")
```

## Setup

Python 3.13 is required.

```bash
git clone https://github.com/graphml-lab-pwr/KG-Guard.git
cd KG-Guard
conda create -n kg-guard python=3.13
conda activate kg-guard
make install
```

Training and local LLM inference require a GPU.

### Environment variables

Set them in the shell or in a `.env` file in the repository root:

```bash
SELFHOSTED_API_URL=...   # OpenAI-compatible endpoint
SELFHOSTED_API_KEY=...
HF_TOKEN=...             # needed for the gated Llama-2-7b-chat (G-Retriever)
```

All API models (Llama 4 Scout, Gemma 4, gpt-oss-20b, GPT-5 mini, GPT-5.4 nano) are called through
this endpoint. We recommend using [LiteLLM Proxy](https://docs.litellm.ai/docs/simple_proxy) to serve
self-hosted and commercial models behind a single OpenAI-compatible endpoint. Adjust the model
identifiers in `config/llm/api/` to match the model names in your proxy.

Training logs to [Weights & Biases](https://wandb.ai). Run `wandb login`, or `export WANDB_MODE=offline`.

## Reproducing the results

Intermediate data is not distributed (`dvc pull` is not available), so run the pipeline from scratch,
in this order:

```bash
# Datasets and subgraph retrieval
dvc repro process_datasets process_datasets_topk

# KBQA answers
dvc repro predict_qa predict_qa_topk

# Detector inputs
dvc repro preprocess_gnn preprocess_gnn_topk preprocess_gnn_gpt_oss preprocess_gnn_gemma_4_e4b_it

# KG-Guard and ablations
dvc repro new_variants_exp new_variants_exp_topk new_variants_exp_gpt_oss new_variants_exp_gemma_4_e4b_it
dvc repro ablation_exp_gnn ablation_modality_exp question_node_ablation_exp arch_ablation_exp

# Text encoder baseline
dvc repro text_encoder_exp text_encoder_exp_topk text_encoder_exp_gpt_oss text_encoder_exp_gemma_4_e4b_it

# LLM-as-judge baselines
dvc repro baseline_llm_llama_scout baseline_llm_llama_scout_topk \
    baseline_llm_llama_scout_gpt_oss baseline_llm_llama_scout_gemma_4_e4b_it \
    baseline_llm_gpt_5_mini baseline_llm_gpt_5_mini_topk \
    baseline_llm_gpt_5_mini_gpt_oss baseline_llm_gpt_5_mini_gemma_4_e4b_it

# SelfCheck baseline
dvc repro selfcheck_responses selfcheck_responses_topk selfcheck_responses_gpt_oss selfcheck_responses_gemma_4_e4b_it

# G-Retriever pipeline
dvc repro train_gretriever mark_qa_answer_nodes_gretriever preprocess_gnn_gretriever
dvc repro train_gnn_gretriever text_encoder_exp_gretriever \
    baseline_llm_llama_scout_gretriever baseline_llm_gpt_5_mini_gretriever

# Iterative answer refinement
dvc repro refine_qa

# GNN as a KBQA model
dvc repro preprocess_gnn_kbqa kbqa_exp_sampling
```

The notebooks in `notebooks/` generate the tables and figures. Notebooks `7`, `7b`, `8`, `8b`, `9`,
`9b`, `21` and `27` collect metrics into `data/results/`, so run them first. Then run `17` before `18`,
and run `28` after `17`, `19`, `25` and `26`.

| Notebook | Output in `data/tables/` and `data/figures/` |
|---|---|
| `13_paper_assets` | `dataset_overview`, `graph_stats`, `table_answers_per_ex`, `unknown_presence`, `unknown_by_presence`, `hallu_by_presence`, `graph_structure_histograms` |
| `17_results_summary` | `results_summary`, `results_{wqsp,cwq,pugg}_detailed` |
| `19_results_summary_all_llms` | `results_summary_additional_llms` |
| `26_topk_results` | `results_topk_summary` |
| `25_gretriever_results` | `results_gretriever_summary` |
| `11_ablation_exp_gnn` | `ablation_gnn` |
| `12_ablation_modality_exp` | `ablation_modality` |
| `22_virtual_node_ablation` | `ablation_virtual_node` |
| `23_gnn_architecture` | `ablation_gnn_architecture` |
| `14_kbqa_exp` | `kbqa_results`, `kbqa_dataset_stats` |
| `16_refinement_exp` | `refinement_kbqa_summary`, `refinement_kbqa` (detailed), `refinement_metrics_per_step`, `refinement_iter_distribution` |
| `18_model_size` | `results_model_size` |
| `20_calibration_analysis` | `calibration_reliability` |
| `28_avg_rank_all_pipelines` | average ranks, in `data/results/` |

## Repository structure

```
config/      Hydra configs (datasets, LLMs, models, sweeps)
llm_kg/      library code (data, models, utilities)
scripts/     pipeline entry points
notebooks/   result analysis, tables and figures
tests/       tests
dvc.yaml     experiment pipeline
```

## Development

```bash
make quality
make test
```

## Citation

```bibtex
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

[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Code adapted from PyTorch Geometric in
[`llm_kg/data/pugg_dataset.py`](llm_kg/data/pugg_dataset.py) and
[`llm_kg/data/topk_dataset.py`](llm_kg/data/topk_dataset.py) remains under the MIT license.
