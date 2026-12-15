"""Show the best paragraphs for one question.

Usage: python -m aufenthalt_rag.ask "Which salary do I need for an EU Blue Card?"
"""

import argparse

from .chunk import load_chunks
from .retrieve import build_searchers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--method", choices=["keyword", "dense", "hybrid"], default="dense")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    searcher = build_searchers(load_chunks(), (args.method,))[args.method]
    hits = searcher.search(args.question, args.k)
    if not hits:
        print("Nothing found. Keyword search needs German words.")
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        print(f"\n{n}. {c.paragraph_id} {c.title}  (score {hit.score:.3f})\n   {c.url}")
        print("   " + c.text[:400].replace("\n", " ") + (" ..." if len(c.text) > 400 else ""))
    print(
        "\nNot legal advice. Law text as of 29 March 2026; the linked page is the current version."
    )


if __name__ == "__main__":
    main()
