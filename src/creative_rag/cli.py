"""Command-line interface for Creative Project RAG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chunker import load_and_chunk_sources
from .index import HybridRAGIndex
from .server import run_server
from .synthesizer import generate_blueprint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = PROJECT_ROOT / "index" / "rag_index.json"
DEFAULT_SOURCES = [
    PROJECT_ROOT / "knowledge",
]


def _resolve_index(index_path: Path) -> HybridRAGIndex:
    if not index_path.exists():
        raise SystemExit(f"Index not found at {index_path}. Run `index` first.")
    return HybridRAGIndex.load(index_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="creative-rag", description="Hybrid RAG for generating new creative projects.")
    parser.add_argument("--index-path", type=Path, default=DEFAULT_INDEX, help="Path to persisted JSON index.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Index one or more directories/files into the RAG store.")
    p_idx.add_argument("--source", type=Path, action="append", help="Source directory or file (repeatable).")
    p_idx.add_argument("--max-files", type=int, default=180, help="Maximum files to index.")

    p_search = sub.add_parser("search", help="Search the hybrid BM25 + TF-IDF + MMR index.")
    p_search.add_argument("query", type=str, help="Search query.")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--cross-domain", action="store_true")
    p_search.add_argument("--json", action="store_true")

    p_idea = sub.add_parser("ideate", help="Generate a grounded creative project blueprint.")
    p_idea.add_argument("theme", type=str, help="Project theme or creative prompt.")
    p_idea.add_argument("--top-k", type=int, default=5)
    p_idea.add_argument("--no-llm", action="store_true")
    p_idea.add_argument("--json", action="store_true")

    p_serve = sub.add_parser("serve", help="Start the local Creative Project RAG web UI.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8787)

    args = parser.parse_args(argv)

    if args.cmd == "index":
        sources = args.source if args.source else DEFAULT_SOURCES
        chunks = load_and_chunk_sources(sources, max_files=args.max_files)
        idx = HybridRAGIndex(chunks=chunks)
        idx.save(args.index_path)
        print(json.dumps({"saved_to": str(args.index_path), **idx.stats()}, indent=2))
        return 0

    if args.cmd == "search":
        idx = _resolve_index(args.index_path)
        hits = idx.search(args.query, top_k=args.top_k, prefer_cross_domain=args.cross_domain)
        if args.json:
            print(json.dumps(hits, indent=2))
        else:
            for i, h in enumerate(hits, 1):
                print(f"[{i}] ({h['score']:.5f}) [{h['domain']}] {h['title']}  — {h['source_path']}:L{h['start_line']}-L{h['end_line']}")
                snippet = " ".join(str(h["text"]).splitlines())[:180]
                print(f"    {snippet}...\n")
        return 0

    if args.cmd == "ideate":
        idx = _resolve_index(args.index_path)
        res = generate_blueprint(idx, args.theme, top_k=args.top_k, use_llm=not args.no_llm)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(res["blueprint_md"])
        return 0

    if args.cmd == "serve":
        run_server(index_path=args.index_path, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
