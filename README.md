# aufenthalt-rag

Ask a question in English, find the paragraph of German residence or work law that answers it.

**Status:** step 1 of 3, retrieval only. It finds paragraphs; it does not write answers yet.
This is a study project and not legal advice.

## Why this is hard

The law is in German legal language. The people who need it often ask in English, in everyday
words. "Can my wife join me?" shares no word with "Ehegattennachzug".

## Results so far

26 questions with a known correct paragraph, 391 paragraphs to choose from.

| Method | All, hit@5 | English (20), hit@1 / hit@5 | German (6), hit@1 / hit@5 |
|---|---|---|---|
| Keyword (BM25) | 12% | 0% / 0% | 33% / 50% |
| Dense (multilingual-e5-small) | **54%** | **30% / 45%** | 50% / 83% |
| Dense (multilingual-e5-base) | 62% | 35% / 55% | 50% / 83% |
| Hybrid (both, rank fusion) | 54% | 10% / 45% | **83% / 83%** |

hit@5 = the correct paragraph is among the first five results. Details per question:
[eval/results/baseline.json](eval/results/baseline.json).

**What this shows**

- A larger embedding model helped a little. multilingual-e5-base found the right paragraph in
  the top five for 16 of 26 questions, the small model for 14. The total hides changes in both
  directions: five questions were gained and three were lost. I kept the larger model because
  the net gain was in English questions, which this project is mainly for, although the download
  is 1.1 GB instead of 471 MB. This is too small a difference to prove that it is better.
- Hybrid search is often recommended as the default. Here it made English questions worse:
  hit@1 fell from 30% to 10%. Keyword search found no correct paragraph for any English
  question, so fusing its list only added noise.
- For German questions hybrid had the best hit@1. "Was regelt § 18c AufenthG?" moved from
  rank 4 to rank 1. Six questions are too few to be sure.
- 54% is not good enough to build answers on. Retrieval has to improve first.

**Limits of these numbers:** the test set is small, one question moves the English score by
5 points. The questions are drafts and still need a human review. Each question has one gold
paragraph, although a second one is sometimes also useful. The score checks the paragraph, not
the Absatz: for "Which salary do I need for an EU Blue Card?" the top result is the right
paragraph (§ 18g) but shows Absatz 5 instead of Absatz 1, where the salary rule is.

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

The first run downloads the embedding model and encodes the corpus, which takes a few minutes
on a CPU. Later runs read the saved vectors.

## How it works

```
raw dataset -> ingest.py -> data/laws.jsonl   one record per paragraph
            -> chunk.py                       one chunk per Absatz, max. 1,200 characters
            -> retrieve.py                    keyword | dense | hybrid
            -> evaluate.py                    hit@1, hit@5, MRR on eval/questions.jsonl
```

Laws covered: AufenthG, AufenthV, BeschV, StAG, as of 29 March 2026. See [data/SOURCE.md](data/SOURCE.md).

## Next

1. Better retrieval: a larger embedding model, translating the question into German, a reranker.
2. Answers with citations, and "not in these laws" for the four questions that have no answer here.
3. FastAPI service, Docker, live demo.

## How AI was used

Claude (Anthropic) wrote the code, the test questions and most of this README. Mohsin Raza owns
the project, set its direction and ran the embedding model comparison. The commit history shows
who made each change.

## License

Code: MIT. The law texts are official works and the dataset they come from is CC0.
