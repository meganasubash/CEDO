"""Run with python -m cedo; all runtime outputs stay in ignored directories by default."""

import argparse
import json
import sys

sys.dont_write_bytecode = True


def main():
    from cedo.config import REPO, local_root
    parser = argparse.ArgumentParser(description="CEDO local knowledge repository")
    parser.add_argument("command", choices=["download-model", "ingest", "rebuild", "status", "retrieve", "ask"])
    parser.add_argument("--manifest", default=str(REPO / "data/manifest.json"))
    parser.add_argument("--local-dir", help="Optional external runtime directory")
    parser.add_argument("--question", help="Question for retrieve or ask")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--max-distance", type=float, default=None)
    args = parser.parse_args()
    try:
        root = local_root(args.local_dir)
        if args.command == "download-model":
            from cedo.embeddings import download_model
            from cedo.reranking import download_reranker
            result = download_model(root)
            result["reranker"] = download_reranker(root)
            from cedo.verification import download_checks
            result["evidence_models"] = download_checks(root)
        elif args.command == "status":
            from cedo.store import Store
            result = Store(root).status()
        elif args.command == "retrieve":
            from cedo.retrieval import Retriever, DEFAULT_TOP_K, DEFAULT_MAX_DISTANCE
            result = Retriever(root).search(args.question,
                       top_k=args.top_k if args.top_k is not None else DEFAULT_TOP_K,
                       max_distance=args.max_distance if args.max_distance is not None else DEFAULT_MAX_DISTANCE)
        elif args.command == "ask":
            from cedo.chat import Chat
            from cedo.retrieval import DEFAULT_TOP_K, DEFAULT_MAX_DISTANCE
            result = Chat(root).answer(args.question,
                       top_k=args.top_k if args.top_k is not None else DEFAULT_TOP_K,
                       max_distance=args.max_distance if args.max_distance is not None else DEFAULT_MAX_DISTANCE)
        else:
            from cedo.ingestion import ingest
            result = ingest(args.manifest, root, rebuild=args.command == "rebuild")
        print(json.dumps(result, indent=2))
        return 1 if result.get("status") in {"blocked", "failed", "model_error", "retrieval_error", "input_or_index_error", "unverified_answer"} else 0
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
