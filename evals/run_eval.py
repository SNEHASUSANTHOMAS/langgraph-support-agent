import argparse
import json
import statistics
from pathlib import Path

from src.agent import run_agent
from src.db import hybrid_search, vector_search
from src.ingest import embed_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 100-question eval suite")
    parser.add_argument("--questions", default="evals/questions.jsonl")
    parser.add_argument("--mode", choices=["hybrid", "vector"], default="hybrid")
    parser.add_argument("--limit", type=int, default=20, help="Max questions to run")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only score Retrieval@5 (fast, no LLM calls)",
    )
    parser.add_argument("--min-routing-acc", type=float, default=0.70)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.questions).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.limit]

    retrieval_hits = 0
    retrieval_total = 0
    routing_correct = 0
    handoff_tp = 0
    handoff_fp = 0
    handoff_fn = 0
    latencies: list[float] = []

    for idx, item in enumerate(rows, 1):
        q = item["q"]
        expect = item["expect"]
        source = item.get("source")
        print(f"[{idx}/{len(rows)}] {q[:60]}", flush=True)

        if expect == "answer" and source:
            retrieval_total += 1
            vec = embed_text(q)
            docs = (
                hybrid_search(q, vec, top_k=5)
                if args.mode == "hybrid"
                else vector_search(vec, 5)
            )
            if any(source in d["url"] for d in docs):
                retrieval_hits += 1

        if args.retrieval_only:
            continue

        res = run_agent(q, search_mode=args.mode)
        latencies.append(res["latency_ms"])

        predicted = "hand_off" if res["handed_off"] else (
            "answer" if res["citations"] else "lookup_order"
        )
        if predicted == expect:
            routing_correct += 1
        if predicted == "hand_off" and expect == "hand_off":
            handoff_tp += 1
        elif predicted == "hand_off" and expect != "hand_off":
            handoff_fp += 1
        elif predicted != "hand_off" and expect == "hand_off":
            handoff_fn += 1

    retrieval_acc = (retrieval_hits / retrieval_total) if retrieval_total else 0.0
    routing_acc = routing_correct / len(rows) if rows else 0.0
    latencies_sorted = sorted(latencies)
    p50 = statistics.median(latencies_sorted) if latencies_sorted else 0.0
    p95 = latencies_sorted[int(0.95 * (len(latencies_sorted) - 1))] if latencies_sorted else 0.0

    print(f"Mode: {args.mode} | Questions: {len(rows)}")
    print(f"Retrieval@5: {retrieval_acc:.1%} ({retrieval_hits}/{retrieval_total})")
    if not args.retrieval_only:
        handoff_prec = handoff_tp / (handoff_tp + handoff_fp) if (handoff_tp + handoff_fp) else 0.0
        handoff_rec = handoff_tp / (handoff_tp + handoff_fn) if (handoff_tp + handoff_fn) else 0.0
        print(f"Routing Acc: {routing_acc:.1%} ({routing_correct}/{len(rows)})")
        print(f"Hand-off Precision: {handoff_prec:.1%} | Recall: {handoff_rec:.1%}")
        print(f"Latency p50: {p50:.1f} ms | p95: {p95:.1f} ms")

        if routing_acc < args.min_routing_acc:
            raise SystemExit(
                f"Eval gate failed: routing accuracy {routing_acc:.1%} < {args.min_routing_acc:.1%}"
            )


if __name__ == "__main__":
    main()

