"""Show the law paragraphs for one question, and on request an answer written by a model.

Usage: python -m aufenthalt_rag.ask "Which salary do I need for an EU Blue Card?" [--answer]
"""

import argparse

from .chunk import load_chunks
from .retrieve import METHODS, Hit, build_searchers

NOTE = "Not legal advice. Law text as of 29 March 2026; the linked page is the current version."


def show(hits: list[Hit], labels: list[int] | None = None, length: int = 400) -> None:
    for n, hit in zip(labels or range(1, len(hits) + 1), hits, strict=True):
        c = hit.chunk
        print(f"\n[{n}] {c.paragraph_id} {c.title}\n   {c.url}")
        print("   " + c.text[:length].replace("\n", " ") + (" ..." if len(c.text) > length else ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--method", choices=METHODS, default="rerank")
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--answer", action="store_true", help="let a small local model answer")
    args = parser.parse_args()
    method = "rerank" if args.answer else args.method
    searcher = build_searchers(load_chunks(), (method,))[method]

    if args.answer:
        from .answer import Answerer

        answer = Answerer(searcher)(args.question)
        if not answer.refused_because:
            print(f"\n{answer.text}\n\nWritten by a small model and wrong in about one of four")
            print("cases in our test. Check it against the law text it cites:")
            show(answer.sources, answer.cited, length=1200)
            print("\n" + NOTE)
            return
        print(f"\nNo answer: {answer.refused_because}. These paragraphs may still help:")

    hits = searcher.search(args.question, args.k)
    if not hits:
        print("Nothing found. Keyword search needs German words.")
    show(hits)
    print("\n" + NOTE)


if __name__ == "__main__":
    main()
