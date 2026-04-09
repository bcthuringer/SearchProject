import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from app.chatbot import run_query
from retrieval.hybrid_retriever import retrieve
from retrieval.reranker import rerank
from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    question: str
    ground_truth: str
    answer: str = ""
    retrieved_chunks: list[str] = field(default_factory=list)
    context_precision: float = 0.0
    answer_relevance: float = 0.0
    faithfulness: float = 0.0


def score_context_precision(question: str, chunks: list[str],
                             ground_truth: str) -> float:
    """
    Fraction of retrieved chunks that are relevant to the ground truth.
    Uses simple keyword overlap as a proxy (replace with LLM-based scoring for production).
    """
    gt_words = set(ground_truth.lower().split())
    relevant = sum(
        1 for c in chunks
        if len(set(c.lower().split()) & gt_words) / max(len(gt_words), 1) > 0.1
    )
    return relevant / len(chunks) if chunks else 0.0


def score_answer_relevance(question: str, answer: str) -> float:
    """
    Proxy: ratio of question keywords present in the answer.
    For production, use an LLM to judge relevance.
    """
    q_words = {w for w in question.lower().split() if len(w) > 3}
    a_words = set(answer.lower().split())
    return len(q_words & a_words) / max(len(q_words), 1)


def score_faithfulness(answer: str, chunks: list[str]) -> float:
    """
    Proxy: fraction of answer sentences supported by at least one chunk.
    For production, use an LLM to verify each claim.
    """
    import nltk
    sentences = nltk.sent_tokenize(answer)
    if not sentences:
        return 0.0

    chunk_text = " ".join(chunks).lower()
    supported = sum(
        1 for s in sentences
        if any(w in chunk_text for w in s.lower().split() if len(w) > 4)
    )
    return supported / len(sentences)


def run_evaluation(eval_set_path: str, output_path: str = "eval_results.json") -> dict:
    """
    Run evaluation over a JSON file of {question, ground_truth} pairs.

    Example eval set format:
    [
      {"question": "What is ELSER?", "ground_truth": "ELSER is ..."},
      ...
    ]
    """
    eval_data = json.loads(Path(eval_set_path).read_text())
    results: list[EvalSample] = []

    for item in eval_data:
        question = item["question"]
        ground_truth = item["ground_truth"]

        logger.info(f"Evaluating: {question[:60]}")
        chunks = retrieve(question, top_k=settings.retrieval_top_k)
        top_chunks = rerank(question, chunks, top_n=settings.reranker_top_n)
        chunk_texts = [c.content for c in top_chunks]
        answer = run_query(question, stream=False)

        sample = EvalSample(
            question=question,
            ground_truth=ground_truth,
            answer=answer,
            retrieved_chunks=chunk_texts,
            context_precision=score_context_precision(question, chunk_texts, ground_truth),
            answer_relevance=score_answer_relevance(question, answer),
            faithfulness=score_faithfulness(answer, chunk_texts),
        )
        results.append(sample)

    avg_precision   = sum(r.context_precision for r in results) / len(results)
    avg_relevance   = sum(r.answer_relevance for r in results) / len(results)
    avg_faithfulness = sum(r.faithfulness for r in results) / len(results)

    summary = {
        "num_samples": len(results),
        "avg_context_precision": round(avg_precision, 4),
        "avg_answer_relevance": round(avg_relevance, 4),
        "avg_faithfulness": round(avg_faithfulness, 4),
        "samples": [asdict(r) for r in results],
    }

    Path(output_path).write_text(json.dumps(summary, indent=2))
    logger.info(f"Evaluation complete. Results saved to {output_path}")
    print(f"\n📊 Evaluation Results ({len(results)} samples)")
    print(f"  Context Precision : {avg_precision:.4f}")
    print(f"  Answer Relevance  : {avg_relevance:.4f}")
    print(f"  Faithfulness      : {avg_faithfulness:.4f}")
    return summary


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-set", required=True, help="Path to eval JSON file")
    parser.add_argument("--output", default="eval_results.json")
    args = parser.parse_args()
    run_evaluation(args.eval_set, args.output)
