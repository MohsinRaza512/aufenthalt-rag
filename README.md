# aufenthalt-rag

Ask a question in English, find the paragraph of German residence or work law that answers it.

Finding the paragraph works well: it is in the top five for 89% of the test questions. Letting a
small local model write the answer does not work well enough yet: 8 of 34 answers were wrong.
So the tool shows the law text by default, and a written answer only on request.

This is a study project and not legal advice.

## Why this is hard

The law is in German legal language. The people who need it often ask in English, in everyday
words. "Can my wife join me?" shares no word with "Ehegattennachzug".

## Results: finding the paragraph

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

## Results: writing an answer

A model with 2 billion parameters (Qwen3.5-2B) gets the six best passages and writes one or two
sentences with a source. It runs on a normal CPU without an API key. 48 questions: 36 with an
answer in these laws, 12 without.

| Questions with an answer (36) | | Questions without an answer (12) | |
|---|---|---|---|
| Correct | 14 | Correctly refused | 10 |
| Partly correct | 12 | Answered anyway | 2 |
| **Wrong** | **8** | | |
| Refused | 2 | | |

Claude graded the answers by reading each one next to the law text. No lawyer checked them. All
answers and grades: [eval/results/answers.jsonl](eval/results/answers.jsonl). The median time is
20 seconds per question on a two-core CPU.

**What this shows**

- The wrong answers sound as sure as the right ones. One says that the approval of the Federal
  Employment Agency ends after five years of work; the law says two.
- Two checks in plain code run before an answer is shown: it must cite a source it was given, and
  every number must be in that source. The second check caught an invented "40 hours per day".
  It cannot catch a real number from the wrong rule.
- Which passages the model gets matters. With the best passage from each of four paragraphs, the
  right Absatz reached the model for 19 of 34 questions. With the six best passages, even if
  several come from one paragraph, it was 27 of 34.
- The reranker's score does not tell whether an answer exists. Some questions without an answer
  score higher than questions with one. The model has to decide that itself.

Two smaller models, Qwen2.5-1.5B and Qwen3-1.7B, gave clearly worse answers. The instructions were
improved after reading answers to these same questions, so new questions would probably do worse.

## Run it

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dense,dev]"

python -m aufenthalt_rag.ask "Which salary do I need for an EU Blue Card?"
python -m aufenthalt_rag.ask "Which salary do I need for an EU Blue Card?" --answer
python -m aufenthalt_rag.evaluate
pytest
```

`--answer` downloads another 4.5 GB and needs about 8 GB of memory.

The first run downloads three models (about 2 GB) and encodes the corpus, which takes a few minutes
on a CPU. Later runs read the saved vectors.

## How it works

```
raw dataset -> ingest.py -> data/laws.jsonl   one record per paragraph
            -> chunk.py                       one chunk per Absatz, max. 1,200 characters
            -> translate.py                   English question to German
            -> retrieve.py                    keyword | dense | hybrid | translated | rerank
            -> answer.py                      short answer with sources, checked by code
            -> evaluate.py                    hit@1, hit@5, MRR on eval/questions.jsonl
            -> evaluate_answers.py            refusals, citations, facts, grades
```

Laws covered: AufenthG, AufenthV, BeschV, StAG, as of 29 March 2026. See [data/SOURCE.md](data/SOURCE.md).

## Next

1. A stronger model for the answers, measured on the same questions.
2. A second set of questions that is not used for choosing methods.
3. FastAPI service, Docker, live demo of the search.

## How AI was used

Claude (Anthropic) wrote the code, the test questions, the grades and most of this README. Mohsin Raza owns
the project, set its direction and ran the embedding model comparison. The commit history shows
who made each change.

## License

Code: MIT. The law texts are official works and the dataset they come from is CC0.
