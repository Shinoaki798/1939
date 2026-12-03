"""src.eval.sanity_caqa: the two prompts share the answer, items whose answer is cut from the passage are dropped,
only caqa_test items are used."""
from types import SimpleNamespace

import pandas as pd

from src.eval.sanity_caqa import build_items


class WordTok:
    def __init__(self):
        self.vocab, self.words = {}, []

    def encode(self, s, add_special_tokens=False):
        ids = []
        for w in s.split(" "):
            if w not in self.vocab:
                self.vocab[w] = len(self.words)
                self.words.append(w)
            ids.append(self.vocab[w])
        return SimpleNamespace(ids=ids)

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)


def test_build_items():
    df = pd.DataFrame({
        "set": ["caqa_test", "caqa_test", "caqa_dev", "period_pre"],
        "id": ["a", "b", "c", "d"], "date": ["1910-05-01", "1920-03-02", "1905-01-01", "1935-01-01"],
        "question": ["Who won the race", "What burned down", "Who spoke", "Where"],
        "answer": ["Smith", "the mill", "Jones", "here"],
        "context": ["Smith won the race on Monday", "On Monday night after a long dry week the old mill burned down",
                    "Jones spoke", None]})
    it = build_items(df, WordTok(), context_tokens=6)
    assert it["id"] == ["a"]                         # b: "the mill" lies beyond the 6-token cut; c, d: other sets
    tok = WordTok()
    it = build_items(df, tok, context_tokens=50)
    assert it["id"] == ["a", "b"] and it["date"] == ["1910-05-01", "1920-03-02"]
    assert tok.decode(it["passage"][0]).startswith("Smith won the race") and "Q." in tok.decode(it["question"][0])
    assert not tok.decode(it["question"][0]).startswith("Smith")
    assert tok.decode(it["answer"][1]).strip() == "the mill"
