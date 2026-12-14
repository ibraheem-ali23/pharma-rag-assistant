"""Build the persistent hybrid index (Chroma vectors + BM25) from data/leaflets/.

Usage:  .venv\\Scripts\\python scripts\\build_index.py [--query "..."]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.indexing.hybrid_index import HybridIndex  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", action="append", default=[], help="run sample queries after building")
    parser.add_argument("--skip-build", action="store_true", help="load existing index instead of rebuilding")
    args = parser.parse_args()

    if args.skip_build:
        index = HybridIndex.load()
        manifest = index.manifest()
    else:
        index = HybridIndex()
        manifest = index.build()
    print(json.dumps(manifest, indent=2))

    for q in args.query:
        a = index.analyze(q)
        print(f"\nQ: {q}\n   drugs={a.drugs} sections={a.sections} lang={a.language}")
        for r in index.search(q, top_k=5):
            c = r.chunk
            print(f"   {r.score:.4f} d={r.dense_rank} s={r.sparse_rank} [{c.drug_generic}/{c.section}] {c.text[:90]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
