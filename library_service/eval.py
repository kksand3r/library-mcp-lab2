"""Evaluation script for the 4 retrieval modes + multilingual-e5-small prefix ablation."""

from __future__ import annotations

import json
from pathlib import Path

from .config import BASE_DIR, settings
from .corpus import is_chunk_allowed, load_corpus
from .retrieval import VALID_MODES, Retriever


def evaluate_modes(
    eval_path: Path | None = None,
    output_path: Path | None = None,
) -> dict:
    eval_file = eval_path or settings.eval_set_path
    out_file = output_path or (BASE_DIR / "eval_results.json")

    questions = [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunks = load_corpus(settings.docs_dir)

    retriever_prefixed = Retriever(chunks=chunks, load_models=True, use_e5_prefixes=True)
    retriever_no_prefix = Retriever(chunks=chunks, load_models=True, use_e5_prefixes=False)

    results: dict[str, dict] = {}
    for mode in VALID_MODES:
        hits: list[float] = []
        rrs: list[float] = []
        leaks = 0
        per_question: dict[str, list[str]] = {}

        for q in questions:
            res = retriever_prefixed.search(q["question"], q["role"], mode=mode, top_k=3)
            retrieved = [c.chunk_id for c in res.chunks]
            per_question[q["id"]] = retrieved
            for c in res.chunks:
                if not is_chunk_allowed(c, q["role"], settings.role_audiences, settings.today):
                    leaks += 1
            if q["relevant"]:
                hits.append(1.0 if any(cid in q["relevant"] for cid in retrieved[:3]) else 0.0)
                rrs.append(next((1.0 / i for i, cid in enumerate(retrieved, 1) if cid in q["relevant"]), 0.0))

        results[mode] = {
            "hit@3": round(sum(hits) / len(hits), 3) if hits else 0.0,
            "mrr": round(sum(rrs) / len(rrs), 3) if rrs else 0.0,
            "leaks": leaks,
            "per_question": per_question,
        }

    # Ablation: vector without query:/passage: prefixes
    hits_np: list[float] = []
    rrs_np: list[float] = []
    leaks_np = 0
    for q in questions:
        res = retriever_no_prefix.search(q["question"], q["role"], mode="vector", top_k=3)
        retrieved = [c.chunk_id for c in res.chunks]
        for c in res.chunks:
            if not is_chunk_allowed(c, q["role"], settings.role_audiences, settings.today):
                leaks_np += 1
        if q["relevant"]:
            hits_np.append(1.0 if any(cid in q["relevant"] for cid in retrieved[:3]) else 0.0)
            rrs_np.append(next((1.0 / i for i, cid in enumerate(retrieved, 1) if cid in q["relevant"]), 0.0))

    results["vector_no_e5_prefix"] = {
        "hit@3": round(sum(hits_np) / len(hits_np), 3) if hits_np else 0.0,
        "mrr": round(sum(rrs_np) / len(rrs_np), 3) if rrs_np else 0.0,
        "leaks": leaks_np,
    }

    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> None:
    res = evaluate_modes()
    print(f"{'Mode':<22} {'hit@3':>8} {'MRR':>8} {'Leaks':>8}")
    print("-" * 48)
    for mode, m in res.items():
        print(f"{mode:<22} {m['hit@3']:>8.3f} {m['mrr']:>8.3f} {m['leaks']:>8d}")


if __name__ == "__main__":
    main()
