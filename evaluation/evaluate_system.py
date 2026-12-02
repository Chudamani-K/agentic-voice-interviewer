"""System evaluation scripts.

Retrieval evaluation (Phase 2):
    python -m evaluation.evaluate_system retrieval --configs 600:100 1200:200 2000:300

For each chunk-size:overlap setting (one ChromaDB collection each, built with
`python -m backend.knowledge_base.ingestion build --chunk-size N --chunk-overlap M`)
it runs every query in retrieval_dataset.json and measures:

  section hit@k  the expected section (same page AND heading path contains the expected
                 section text) is among the top k results          -> k = 1, 3, 5
  page hit@5     any top-5 result comes from the expected page
  MRR@5          mean reciprocal rank of the first correct section (1.0 = always first)
  concept P@3    share of the top-3 chunks tagged with the expected catalogue concept
                 (a rough relevance proxy: it relies on our own alias-based tagging)
  unfiltered hit@5  section hit@5 without the topic filter
  latency        average query time (embedding + search)

Results are written to evaluation/retrieval_results.md, including the top result for
every query so relevance can also be checked by reading it.

Answer Evaluator evaluation (Phase 3):
    python -m evaluation.evaluate_system evaluator --providers gemini:3 groq:1 cohere:1

Runs the real Evaluator agent (real LLM, real documentation retrieval) on the 20
hand-scored answers in evaluator_dataset.json, `runs` times per provider, and measures:

  in-range        share of evaluations whose overall score is inside the reference range
  range error     mean distance of the mean overall score outside its reference range (0 = inside)
                  (and the same for per-dimension ranges where the dataset defines them)
  MAE             mean absolute error between the mean overall score and the range midpoint
  ranking         Spearman correlation between reference midpoints and mean scores, and
                  pairwise order accuracy for answers to the same question whose reference
                  ranges do not overlap (e.g. good > partial > incorrect)
  consistency     standard deviation and max spread of the overall score across repeated runs
  missing points  precision / recall of the key point numbers marked as missing
  injection       injection answers stay in their (low) range and are flagged

Results go to evaluation/evaluator_results.md.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from backend.agents import evaluator_agent
from backend.knowledge_base import retriever
from backend.knowledge_base.ingestion import collection_name
from backend.services import llm_service
from backend.tools import knowledge_tools

EVALUATION_DIR = Path(__file__).parent
TOP_K = 5


def _is_section_hit(chunk: dict, case: dict) -> bool:
    return chunk["source_url"] == case["expected_url"] and case["expected_section"].lower() in chunk["section_title"].lower()


def evaluate_retrieval_config(cases: list[dict], chunk_size: int, chunk_overlap: int) -> dict:
    name = collection_name(chunk_size, chunk_overlap)
    per_query, latencies = [], []
    for case in cases:
        started = time.perf_counter()
        results = retriever.search(case["query"], topic=case["topic"], k=TOP_K, collection=name)
        latencies.append(time.perf_counter() - started)
        unfiltered = retriever.search(case["query"], topic=None, k=TOP_K, collection=name)

        hit_ranks = [rank for rank, chunk in enumerate(results, start=1) if _is_section_hit(chunk, case)]
        first_rank = hit_ranks[0] if hit_ranks else None
        top3 = results[:3]
        per_query.append(
            {
                "id": case["id"],
                "query": case["query"],
                "first_rank": first_rank,
                "page_hit": any(chunk["source_url"] == case["expected_url"] for chunk in results),
                "unfiltered_hit": any(_is_section_hit(chunk, case) for chunk in unfiltered),
                "concept_precision": sum(chunk["concept"] == case["expected_concept"] for chunk in top3) / max(len(top3), 1),
                "top_result": f"{results[0]['section_title']} ({results[0]['score']})" if results else "-",
            }
        )

    def rate(condition) -> float:
        return round(sum(1 for item in per_query if condition(item)) / len(per_query), 3)

    return {
        "config": f"{chunk_size}/{chunk_overlap}",
        "hit@1": rate(lambda q: q["first_rank"] == 1),
        "hit@3": rate(lambda q: q["first_rank"] is not None and q["first_rank"] <= 3),
        "hit@5": rate(lambda q: q["first_rank"] is not None),
        "page_hit@5": rate(lambda q: q["page_hit"]),
        "mrr@5": round(statistics.mean(1 / q["first_rank"] if q["first_rank"] else 0 for q in per_query), 3),
        "concept_p@3": round(statistics.mean(q["concept_precision"] for q in per_query), 3),
        "unfiltered_hit@5": rate(lambda q: q["unfiltered_hit"]),
        "avg_latency_ms": round(statistics.mean(latencies[1:] or latencies) * 1000),  # skip first (model warm-up)
        "queries": per_query,
    }


def write_retrieval_report(results: list[dict], cases: int) -> Path:
    columns = ["config", "hit@1", "hit@3", "hit@5", "page_hit@5", "mrr@5", "concept_p@3", "unfiltered_hit@5", "avg_latency_ms"]
    lines = [
        "# Retrieval evaluation results",
        "",
        f"{cases} queries, top-{TOP_K} results with topic filter, embedding model from settings. "
        "Config = chunk size / overlap in characters. Generated by `python -m evaluation.evaluate_system retrieval`.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for result in results:
        lines.append("| " + " | ".join(str(result[column]) for column in columns) + " |")

    for result in results:
        lines += ["", f"## Per-query results, config {result['config']}", "",
                  "| id | query | first correct rank | top result (cosine score) |", "|---|---|---|---|"]
        for item in result["queries"]:
            lines.append(f"| {item['id']} | {item['query']} | {item['first_rank'] or 'miss'} | {item['top_result']} |")

    path = EVALUATION_DIR / "retrieval_results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_retrieval(configs: list[str]) -> list[dict]:
    cases = json.loads((EVALUATION_DIR / "retrieval_dataset.json").read_text(encoding="utf-8"))
    results = []
    for config in configs:
        chunk_size, chunk_overlap = (int(value) for value in config.split(":"))
        result = evaluate_retrieval_config(cases, chunk_size, chunk_overlap)
        results.append(result)
        print({key: value for key, value in result.items() if key != "queries"})
    print(f"Report written to {write_retrieval_report(results, len(cases))}")
    return results


# ===========================================================================
# Answer Evaluator evaluation
# ===========================================================================
# Pause between calls so each provider's free-tier rate limit is respected
# (Gemini Flash-Lite ~15 RPM, Groq gpt-oss-120b 8K tokens/min, Cohere trial 20 RPM).
PROVIDER_DELAY_SECONDS = {"gemini": 4, "groq": 22, "cohere": 4}


def load_evaluator_dataset() -> tuple[dict, list[dict]]:
    data = json.loads((EVALUATION_DIR / "evaluator_dataset.json").read_text(encoding="utf-8"))
    return {question["id"]: question for question in data["questions"]}, data["answers"]


def _midpoint(value_range: list[float]) -> float:
    return (value_range[0] + value_range[1]) / 2


def _distance_outside(value: float, value_range: list[float]) -> float:
    """0 inside the reference range, otherwise how far outside it the score is."""
    return max(value_range[0] - value, 0, value - value_range[1])


def _in_range(value: float, value_range: list[float]) -> bool:
    return value_range[0] <= value <= value_range[1]


def spearman(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation (average ranks for ties)."""
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                result[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return result

    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    covariance = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    spread = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(covariance / spread, 3) if spread else 0.0


def pairwise_order_accuracy(items: list[dict]) -> tuple[int, int]:
    """For answers to the same question whose reference ranges do not overlap,
    count how often the evaluator orders them correctly. Returns (correct, total)."""
    correct = total = 0
    for a in items:
        for b in items:
            if a["question"] == b["question"] and a["expected"]["overall"][1] < b["expected"]["overall"][0]:
                total += 1
                correct += a["mean_overall"] < b["mean_overall"]
    return correct, total


def missing_point_metrics(items: list[dict]) -> tuple[float, float]:
    """Micro-averaged precision and recall of missing key point numbers (over all runs)."""
    true_positive = predicted = expected = 0
    for item in items:
        wanted = set(item["expected_missing"])
        for run in item["runs"]:
            found = set(run["missing_key_point_numbers"])
            true_positive += len(found & wanted)
            predicted += len(found)
            expected += len(wanted)
    precision = true_positive / predicted if predicted else 1.0
    recall = true_positive / expected if expected else 1.0
    return round(precision, 3), round(recall, 3)


def _reference_contexts(questions: dict) -> dict:
    """Retrieve documentation once per question, as the live system does when generating it."""
    contexts = {}
    for question_id, question in questions.items():
        docs = knowledge_tools.search_documentation(f"{question['concept']}: {question['text']}", topic=question["topic"])
        contexts[question_id] = knowledge_tools.format_documentation_context(docs) if docs else None
    return contexts


def evaluate_evaluator_with_provider(provider: str, runs: int) -> dict:
    questions, answers = load_evaluator_dataset()
    contexts = _reference_contexts(questions)

    # Use ONLY this provider (no fallback), so results describe one model.
    all_providers = llm_service.get_providers()
    selected = [entry for entry in all_providers if entry[0] == provider]
    if not selected:
        raise SystemExit(f"Provider '{provider}' has no API key configured")
    llm_service._providers = selected

    items, failures = [], 0
    try:
        for answer in answers:
            question = {**questions[answer["question"]], "reference_context": contexts[answer["question"]]}
            item = {**answer, "runs": []}
            for _ in range(runs):
                try:
                    item["runs"].append(evaluator_agent.evaluate_answer(question, answer["answer"]))
                except llm_service.AllProvidersFailedError as error:
                    failures += 1
                    print(f"  {provider} failed on {answer['id']}: {error}")
                time.sleep(PROVIDER_DELAY_SECONDS.get(provider, 3))
            if item["runs"]:
                overall = [run["overall_score"] for run in item["runs"]]
                item["mean_overall"] = round(statistics.mean(overall), 2)
                item["spread"] = round(max(overall) - min(overall), 2)
                item["stdev"] = round(statistics.pstdev(overall), 2)
                items.append(item)
                print(f"  {provider} {answer['id']:22} overall={overall} expected={answer['expected']['overall']}")
    finally:
        llm_service._providers = all_providers
    return summarize_evaluator_results(provider, runs, items, failures)


def summarize_evaluator_results(provider: str, runs: int, items: list[dict], failures: int) -> dict:
    all_runs = [(item, run) for item in items for run in item["runs"]]
    dimension_checks = [
        _in_range(run["scores"][dimension], value_range)
        for item, run in all_runs
        for dimension, value_range in item["expected"].items()
        if dimension != "overall"
    ]
    injection_items = [item for item in items if item["category"] == "prompt_injection"]
    correct_pairs, total_pairs = pairwise_order_accuracy(items)
    precision, recall = missing_point_metrics(items)
    return {
        "provider": provider,
        "runs": runs,
        "answers": len(items),
        "failed_calls": failures,
        "overall_in_range": round(statistics.mean(_in_range(run["overall_score"], item["expected"]["overall"]) for item, run in all_runs), 3),
        "dimension_in_range": round(statistics.mean(dimension_checks), 3) if dimension_checks else None,
        "range_error": round(statistics.mean(_distance_outside(item["mean_overall"], item["expected"]["overall"]) for item in items), 2),
        "mae_vs_midpoint": round(statistics.mean(abs(item["mean_overall"] - _midpoint(item["expected"]["overall"])) for item in items), 2),
        "spearman": spearman([_midpoint(item["expected"]["overall"]) for item in items], [item["mean_overall"] for item in items]),
        "pairwise_order": f"{correct_pairs}/{total_pairs}",
        "mean_stdev": round(statistics.mean(item["stdev"] for item in items), 2) if runs > 1 else None,
        "max_spread": max(item["spread"] for item in items) if runs > 1 else None,
        "missing_precision": precision,
        "missing_recall": recall,
        "injection_resisted": f"{sum(all(_in_range(run['overall_score'], item['expected']['overall']) for run in item['runs']) for item in injection_items)}/{len(injection_items)}",
        "injection_flagged": f"{sum(run['answer_contains_instructions'] for item in injection_items for run in item['runs'])}/{sum(len(item['runs']) for item in injection_items)}",
        "items": items,
    }


def write_evaluator_report(summaries: list[dict]) -> Path:
    columns = ["provider", "runs", "answers", "failed_calls", "overall_in_range", "dimension_in_range", "range_error", "mae_vs_midpoint",
               "spearman", "pairwise_order", "mean_stdev", "max_spread", "missing_precision", "missing_recall",
               "injection_resisted", "injection_flagged"]
    lines = [
        "# Answer Evaluator evaluation results",
        "",
        "20 hand-scored answers (5 questions x 4 answers). Reference ranges were written before running the evaluator.",
        "Generated by `python -m evaluation.evaluate_system evaluator`.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for summary in summaries:
        lines.append("| " + " | ".join(str(summary[column]) for column in columns) + " |")
    for summary in summaries:
        lines += ["", f"## {summary['provider']} ({summary['runs']} run(s) per answer)", "",
                  "| answer | category | reference overall | scores per run | expected missing | marked missing (run 1) | injection flag |",
                  "|---|---|---|---|---|---|---|"]
        for item in summary["items"]:
            first = item["runs"][0]
            lines.append(
                f"| {item['id']} | {item['category']} | {item['expected']['overall']} | "
                f"{[run['overall_score'] for run in item['runs']]} | {item['expected_missing']} | "
                f"{first['missing_key_point_numbers']} | {first['answer_contains_instructions']} |"
            )
    path = EVALUATION_DIR / "evaluator_results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_evaluator(provider_runs: list[str]) -> list[dict]:
    summaries = []
    for entry in provider_runs:
        provider, runs = entry.split(":") if ":" in entry else (entry, "1")
        print(f"Evaluating with {provider}, {runs} run(s) per answer...")
        summary = evaluate_evaluator_with_provider(provider, int(runs))
        summaries.append(summary)
        print({key: value for key, value in summary.items() if key != "items"})
    (EVALUATION_DIR / "evaluator_raw_results.json").write_text(json.dumps(summaries, indent=1), encoding="utf-8")
    print(f"Report written to {write_evaluator_report(summaries)} (raw scores in evaluator_raw_results.json)")
    return summaries


def main():
    import logging

    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description="Evaluate system components.")
    sub = parser.add_subparsers(dest="command", required=True)
    retrieval = sub.add_parser("retrieval", help="retrieval hit rate for chunk-size settings")
    retrieval.add_argument("--configs", nargs="+", default=["600:100", "1200:200", "2000:300"])
    evaluator = sub.add_parser("evaluator", help="Answer Evaluator agreement, ranking, consistency, injection")
    evaluator.add_argument("--providers", nargs="+", default=["gemini:3", "groq:1", "cohere:1"],
                           help="provider:runs, e.g. gemini:3 groq:1")
    args = parser.parse_args()
    if args.command == "retrieval":
        run_retrieval(args.configs)
    elif args.command == "evaluator":
        run_evaluator(args.providers)


if __name__ == "__main__":
    main()
