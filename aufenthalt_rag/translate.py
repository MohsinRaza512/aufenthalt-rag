"""Translate English questions into German, so question and law use the same language."""

import re

MODEL = "Helsinki-NLP/opus-mt-en-de"
GERMAN = """der die das ein eine einen ich mein meine wir ist sind darf kann muss nach mit für
    und nicht wie was wer welche wann wo von zu im den dem auf bei"""
ENGLISH = """the a an i my we our is are do does can may must to of for and not how what who
    which when where if in at with after before"""


def is_german(text: str) -> bool:
    """Compare how many common German and English words the text contains."""
    words = re.findall(r"\w+", text.lower())
    german, english = GERMAN.split(), ENGLISH.split()
    return sum(w in german for w in words) > sum(w in english for w in words)


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


class Translator:
    def __init__(self):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

    def __call__(self, text: str) -> str:
        if is_german(text):
            return text
        # One sentence at a time: given two, this model sometimes drops the second one.
        return " ".join(self._sentence(s) for s in split_sentences(text))

    def _sentence(self, sentence: str) -> str:
        output = self.model.generate(**self.tokenizer(sentence, return_tensors="pt"), num_beams=4)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)
