"""Write a short answer from the retrieved paragraphs, or say that they do not contain one.

A small model makes things up. So its text is only shown after two checks in plain code:
it must cite a source that was really given to it, and every number in it must stand in a
cited source.
"""

import re
from dataclasses import dataclass, field

from .retrieve import Hit
from .translate import is_german

MODEL = "Qwen/Qwen3.5-2B"
SOURCES = 6
NOT_FOUND = "NOT_FOUND"

SYSTEM = f"""You answer questions about German residence law for people without legal training.
Use only the numbered sources. Never use other knowledge.

- Pick the one source that answers the question. The others may be about different cases.
- If no source answers it, write only {NOT_FOUND}. A source that merely mentions the topic is
  not enough.
- Otherwise write one or two short sentences, at most 50 words. Give the exact number, time
  limit or condition from the source. Name the normal case first, not a special case.
- End every sentence with its source number in square brackets, like this: [2]."""

# Small models often explain that they found nothing instead of writing NOT_FOUND.
SOFT_REFUSAL = re.compile(
    r"not found|not (directly |explicitly )?(specified|mentioned|addressed|stated|provided)"
    r"|no (direct |explicit )?(mention|information|source)"
    r"|(does|do) not (provide|contain|answer|mention)"
    r"|nicht (in|durch) [^.]*(angegeben|genannt|erwähnt|enthalten|geregelt)"
    r"|nicht (direkt |ausdrücklich )?(angegeben|genannt|erwähnt|enthalten)"
    r"|keine (angabe|information|regelung)",
    re.IGNORECASE,
)

NUMBER_WORDS = {
    "1": "ein eine einem einen einer eines one",
    "2": "zwei two",
    "3": "drei three",
    "4": "vier four",
    "5": "fünf five",
    "6": "sechs six",
    "7": "sieben seven",
    "8": "acht eight",
    "9": "neun nine",
    "10": "zehn ten",
    "12": "zwölf twelve",
}
WORD_TO_NUMBER = {word: n for n, words in NUMBER_WORDS.items() for word in words.split()}


@dataclass
class Answer:
    text: str
    sources: list[Hit] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)  # the [n] of each source in the text
    refused_because: str = ""  # empty if the answer passed all checks


def build_prompt(question: str, hits: list[Hit]) -> str:
    sources = "\n\n".join(f"[{n}] {h.chunk.search_text}" for n, h in enumerate(hits, 1))
    language = "German" if is_german(question) else "English"
    return f"Sources:\n\n{sources}\n\nQuestion: {question}\nAnswer in {language}."


def numbers_in(text: str) -> set[str]:
    """Digits and number words in one form: "45,3" and "45.3" match, so do "fünf" and "5"."""
    text = text.lower()
    digits = {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", text)}
    return digits | {WORD_TO_NUMBER[w] for w in re.findall(r"\w+", text) if w in WORD_TO_NUMBER}


def check(raw: str, hits: list[Hit], question: str = "") -> Answer:
    if NOT_FOUND in raw or not raw.strip() or SOFT_REFUSAL.search(raw):
        return Answer(raw.strip(), refused_because="the model found no answer in the sources")
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", raw) if 0 < int(n) <= len(hits)})
    if not cited:
        return Answer(raw.strip(), refused_because="the answer cites no source")
    sources = [hits[n - 1] for n in cited]
    claim = re.sub(r"\[\d+\]", " ", raw)
    # Only digits are checked in the answer: "one" and "ein" are too often not a number.
    claimed = {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", claim)}
    known = numbers_in(" ".join([question, *(h.chunk.search_text for h in sources)]))
    unknown = claimed - known
    if unknown:
        reason = f"these numbers are not in the cited source: {', '.join(sorted(unknown))}"
        return Answer(raw.strip(), sources, cited, reason)
    return Answer(raw.strip(), sources, cited)


class Answerer:
    def __init__(self, searcher, generate=None, sources: int = SOURCES):
        self.searcher, self.sources = searcher, sources
        self.generate = generate or load_model()

    def __call__(self, question: str) -> Answer:
        hits = self.searcher.passages(question, self.sources)
        if not hits:
            return Answer("", refused_because="the search found nothing")
        return check(self.generate(SYSTEM, build_prompt(question, hits)), hits, question)


def load_model(name: str = MODEL):
    """bfloat16 halves the memory, so the model fits into a computer with 8 GB."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)

    def generate(system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        output = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        new = output[0][inputs.input_ids.shape[1] :]
        return tokenizer.decode(new, skip_special_tokens=True).strip()

    return generate
