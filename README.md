# aufenthalt-rag

Ask a question in English, find the paragraph of German residence or work law that answers it.

**Status:** step 1 of 3, retrieval only. It finds paragraphs; it does not write answers yet.
This is a study project and not legal advice.

## Why this is hard

The law is in German legal language. The people who need it often ask in English, in everyday
words. "Can my wife join me?" shares no word with "Ehegattennachzug".

## Results so far

36 questions with a known correct paragraph, 391 paragraphs to choose from.

| Method | All, hit@1 / hit@5 | English (26) | German (10) | Time per question |
|---|---|---|---|---|
| Keyword (BM25) | 6% / 14% | 0% / 0% | 20% / 50% | 3 ms |
| Dense (multilingual-e5-base) | 39% / 69% | 27% / 62% | 70% / 90% | 85 ms |
| Hybrid (keyword + dense) | 22% / 56% | 8% / 50% | 60% / 70% | 65 ms |
| Dense, question + German translation | 42% / 78% | 31% / 73% | 70% / 90% | 0.7 s |
| **Translation + reranker** | **64% / 89%** | **62% / 85%** | **70% / 100%** | 2.7 s |

hit@5 = the correct paragraph is among the first five results. Times are medians on a two-core
CPU. Details per question: [eval/results/rerank.json](eval/results/rerank.json).

**What this shows**

- Reranking helped most. Dense search had the right paragraph somewhere in its top 30 for most
  questions but ranked it too low. A model that reads question and text together fixes the order.
- Translating the question into German helped a little on its own. It also gives the reranker a
  German question to compare with German text.
- The gain costs time: 2.7 seconds instead of 0.1.
- Hybrid search is often recommended as the default. Here it was worse than dense search alone,
  because keyword search found no correct paragraph for any English question.
- A question that names its paragraph ("Was regelt § 18c AufenthG?") is now looked up directly.
  Embeddings are bad at paragraph numbers.

**Still wrong (4 of 36):** pension contributions for the settlement permit (§ 9 AufenthG),
visa-free long stays (§ 41 AufenthV), work without approval after some years (§ 9 BeschV), and
whether a spouse may work (§ 4a AufenthG). Dense search alone gets the last one right.

**Limits of these numbers**

- The method was chosen by looking at these same questions, and the paragraph lookup was added
  after one of them failed. New questions would probably score lower.
- 36 questions are few: one question is almost 3 points.
- Each question has one gold paragraph, although a second one is sometimes also useful.
- The score checks the paragraph, not the Absatz.

### First experiment: small or base embedding model?

Run on the first 26 questions with dense search
([small](eval/results/baseline.json), [base](eval/results/e5-base.json)).

- A larger embedding model helped a little. multilingual-e5-base found the right paragraph in
  the top five for 16 of 26 questions, the small model for 14. The total hides changes in both
  directions: five questions were gained and three were lost. I kept the larger model because
  the net gain was in English questions, which this project is mainly for, although the download
  is 1.1 GB instead of 471 MB. This is too small a difference to prove that it is better.

## Run it

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dense,dev]"

python -m aufenthalt_rag.ask "Which salary do I need for an EU Blue Card?"
python -m aufenthalt_rag.evaluate
pytest
```

The first run downloads three models (about 2 GB) and encodes the corpus, which takes a few minutes
on a CPU. Later runs read the saved vectors.

## How it works

```
raw dataset -> ingest.py -> data/laws.jsonl   one record per paragraph
            -> chunk.py                       one chunk per Absatz, max. 1,200 characters
            -> translate.py                   English question to German
            -> retrieve.py                    keyword | dense | hybrid | translated | rerank
            -> evaluate.py                    hit@1, hit@5, MRR on eval/questions.jsonl
```

Laws covered: AufenthG, AufenthV, BeschV, StAG, as of 29 March 2026. See [data/SOURCE.md](data/SOURCE.md).

## Next

1. Answers with citations, and "not in these laws" for the four questions that have no answer here.
2. A second set of questions that is not used for choosing methods.
3. FastAPI service, Docker, live demo.

## How AI was used

Claude (Anthropic) wrote the code, the test questions and most of this README. Mohsin Raza owns
the project, set its direction and ran the embedding model comparison. The commit history shows
who made each change.

## License

Code: MIT. The law texts are official works and the dataset they come from is CC0.
