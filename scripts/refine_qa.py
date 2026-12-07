from pathlib import Path

import hydra
import torch
from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch_geometric.llm.models.sentence_transformer import SentenceTransformer

from llm_kg.data.load import get_dataset
from llm_kg.data.transform import add_question_node, fix_desc
from llm_kg.defaults import ROOT_PATH
from llm_kg.models.gnn.inference import HallucinationClassifier
from llm_kg.models.qa.detector import GNNDetector
from llm_kg.models.qa.kaping import StructuredKaping
from llm_kg.models.qa.refinement import KapingRefiner
from llm_kg.utils.langchain import get_prompt, setup_langchain_llm_cache
from llm_kg.utils.langchain_config import get_llm_from_config
from scripts.predict_qa import PUGG_SYSTEM_PROMPT_SUFFIX

load_dotenv()


def load_test_graphs(cfg: DictConfig) -> list:
    preprocessed_path = Path(cfg.preprocessed_dir) / "preprocessed.pt"
    data_lists = torch.load(preprocessed_path, weights_only=False)
    graphs = data_lists["test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_model = SentenceTransformer(cfg.detector.text_model_path).to(device)
    text_model.eval()

    cfg_q_model = OmegaConf.select(cfg, "dataset.question_model", default=None)
    if cfg_q_model is not None:
        from scripts.method.train_gnn import init_text_model

        question_model = init_text_model(cfg_q_model).eval()
        query_prefix = cfg_q_model.get("query_prefix", "")
    else:
        question_model = text_model
        query_prefix = ""

    with torch.inference_mode():
        questions = [query_prefix + g.question for g in graphs]
        q_embs = question_model.encode(questions, batch_size=256, output_device="cpu")
        for i, g in enumerate(graphs):
            g.q_emb = q_embs[i].detach().clone()
        for g in graphs:
            add_question_node(g, cfg.detector.question_node)

    return graphs


def load_classifier(cfg: DictConfig) -> HallucinationClassifier:
    from scripts.method.train_gnn import init_graph_text_model

    ckpts = list(Path(cfg.detector.lookup_dir).glob("seed_1/best-epoch=*.ckpt"))
    assert ckpts, f"No checkpoint found in {cfg.detector.lookup_dir}/seed_1/"
    ckpt = ckpts[0]
    logger.info(f"Checkpoint: {ckpt}")
    model_cfg = OmegaConf.create(
        {
            "name": "GraphTransformer",
            "hidden_channels": 256,
            "out_channels": 256,
            "num_layers": 2,
            "dropout": 0.5,
            "num_heads": 8,
            "question_marking_strategy": "lookup",
            "answer_marking_strategy": "lookup",
            "reasoning_triples_marking_strategy": None,
            "q_emb_dim": cfg.detector.q_emb_dim,
            "question_node": cfg.detector.question_node,
            "question_node_edge_attr": "learnable",
            "per_layer_marking": False,
            "mark_emb_dim": 20,
        }
    )
    text_model_cfg = OmegaConf.create(
        {
            "q_emb_dim": cfg.detector.q_emb_dim,
            "text_input": "question",
            "classifier_hidden_dim": 500,
            "classifier_dropout": 0.5,
        }
    )
    gnn_model = init_graph_text_model(model_cfg, cfg.dataset.num_features, text_model_cfg)
    return HallucinationClassifier.from_checkpoint(ckpt, gnn_model)


def build_kaping_and_refiner(cfg: DictConfig) -> tuple[StructuredKaping, KapingRefiner]:
    llm = get_llm_from_config(cfg.llm)
    prompt_cfg = OmegaConf.load(ROOT_PATH / "config" / "prompt" / "qa" / "structured_kaping.yaml")
    refinement_cfg = OmegaConf.load(ROOT_PATH / "config" / "prompt" / "qa" / "refinement.yaml")

    system_prompt = prompt_cfg.system_prompt
    if cfg.dataset.name == "PUGG":
        system_prompt += PUGG_SYSTEM_PROMPT_SUFFIX
    human_prompt_template = prompt_cfg.human_prompt

    kaping = StructuredKaping(
        llm=llm,
        prompt=get_prompt(system_prompt, human_prompt_template),
        n_jobs=cfg.llm.num_proc,
        max_graph_tokens=cfg.llm.get("max_input_tokens", None),
        include_raw=True,
    )
    refiner = KapingRefiner(
        llm=llm,
        kaping=kaping,
        system_prompt=system_prompt,
        human_prompt_template=human_prompt_template,
        feedback_prompt_template=refinement_cfg.feedback_prompt,
    )
    return kaping, refiner


def predict_initial(kaping: StructuredKaping, dataset) -> tuple[list[str], list[list[str]], list[list[str]], list[str]]:
    predictions = kaping.predict_many(dataset["question"], dataset["desc"])
    reasonings, answers, triples, raws = zip(*predictions)
    return list(reasonings), list(answers), list(triples), list(raws)


def refinement_loop(
    detector,
    refiner: KapingRefiner,
    graphs: list,
    fixed_descs: list[str],
    questions: list[str],
    initial_answers: list[list[str]],
    initial_reasonings: list[str],
    initial_raws: list[str],
    max_iters: int,
) -> tuple[list, list, list, list, list, list, list, list]:
    n = len(graphs)
    current_answers = [list(a) for a in initial_answers]
    current_reasonings = list(initial_reasonings)
    current_raws = list(initial_raws)
    n_iterations = [0] * n
    flagged_initial: list[list[str]] = [[] for _ in range(n)]
    converged = [False] * n
    iteration_messages: list[list[dict]] = [[] for _ in range(n)]
    step_answers: list[list[list[str]]] = [[list(a) for a in initial_answers]]

    for iteration in range(max_iters):
        active = [i for i in range(n) if not converged[i]]
        if not active:
            break

        logger.info(f"Iteration {iteration + 1}: classifying {len(active)} examples")
        cached_flagged = detector.flag_batch(active, questions, graphs, fixed_descs, current_answers)
        for i in active:
            flagged = cached_flagged[i]
            if iteration == 0:
                flagged_initial[i] = flagged
            if not flagged:
                converged[i] = True

        still_active = [i for i in active if not converged[i]]
        if not still_active:
            break

        logger.info(f"Refining {len(still_active)} examples")
        refined = refiner.refine_batch(
            questions=[questions[i] for i in still_active],
            graphs=[fixed_descs[i] for i in still_active],
            raw_texts=[current_raws[i] for i in still_active],
            hallucinated_per_example=[cached_flagged[i] for i in still_active],
        )
        for k, i in enumerate(still_active):
            reasoning, answers, _triples, raw_new, feedback_text = refined[k]
            if answers:
                current_answers[i] = answers
            if reasoning:
                current_reasonings[i] = reasoning
            if raw_new:
                current_raws[i] = raw_new
            if feedback_text is not None or raw_new is not None:
                iteration_messages[i].append({"feedback": feedback_text, "response": raw_new})
            n_iterations[i] += 1

        step_answers.append([list(a) for a in current_answers])

    logger.info("Final classification pass")
    flagged_final = detector.flag_batch(list(range(n)), questions, graphs, fixed_descs, current_answers)

    return (
        current_answers,
        current_reasonings,
        current_raws,
        n_iterations,
        flagged_initial,
        flagged_final,
        iteration_messages,
        step_answers,
    )


@hydra.main(version_base="1.3", config_path=str(ROOT_PATH / "config"), config_name="refine_qa")
def main(cfg: DictConfig) -> None:
    setup_langchain_llm_cache()

    logger.info("Loading test dataset")
    dataset = get_dataset(cfg.dataset, return_hf_dataset=True)["test"].map(fix_desc)

    logger.info(f"Loading detector: {cfg.detector.type}")
    if cfg.detector.type == "gnn":
        graphs = load_test_graphs(cfg)
        detector = GNNDetector(load_classifier(cfg))
    else:
        raise ValueError(f"Unknown detector type: {cfg.detector.type}")

    logger.info("Building kaping and refiner")
    kaping, refiner = build_kaping_and_refiner(cfg)

    logger.info("Running initial QA predictions")
    reasonings, answers, _triples, raws = predict_initial(kaping, dataset)

    initial_failed = [r is None for r in raws]
    n_failed = sum(initial_failed)
    logger.info(f"Initial predictions: {n_failed}/{len(raws)} failed (empty raw output)")

    fixed_descs = dataset["desc"]

    logger.info("Running refinement loop")
    (
        final_answers,
        final_reasonings,
        final_raws,
        n_iterations,
        flagged_initial,
        flagged_final,
        iteration_messages,
        step_answers,
    ) = refinement_loop(
        detector=detector,
        refiner=refiner,
        graphs=graphs,
        fixed_descs=fixed_descs,
        questions=dataset["question"],
        initial_answers=answers,
        initial_reasonings=reasonings,
        initial_raws=raws,
        max_iters=cfg.refinement.max_iterations,
    )

    n = len(answers)
    qa_answers_per_step = [[step_answers[s][i] for s in range(len(step_answers))] for i in range(n)]

    result = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "qa_answer_initial": answers,
                    "qa_reasoning_initial": reasonings,
                    "qa_raw_output_initial": raws,
                    "qa_answer_refined": final_answers,
                    "qa_reasoning_refined": final_reasonings,
                    "qa_raw_output_refined": final_raws,
                    "n_refinement_iterations": n_iterations,
                    "flagged_initial": flagged_initial,
                    "flagged_final": flagged_final,
                    "iteration_messages": iteration_messages,
                    "qa_answers_per_step": qa_answers_per_step,
                    "initial_prediction_failed": initial_failed,
                }
            )
        }
    )

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.save_to_disk(str(output_dir))
    logger.info(f"Saved refined predictions to {output_dir}")


if __name__ == "__main__":
    main()
