"""Text cleaning shared by training and prediction."""
import os
from functools import lru_cache

import spacy


@lru_cache(maxsize=1)
def _nlp():
    # Parser and NER are not needed for lemmatization, so skip them for speed.
    return spacy.load("en_core_web_sm", disable=["parser", "ner"])


def lemmatize(texts):
    """Lowercase, drop stopwords/punctuation/whitespace and lemmatize each text."""
    out = []
    texts = [str(t) for t in texts]
    n_proc = 1 if len(texts) < 2000 else max(1, min(4, os.cpu_count() or 1))
    for doc in _nlp().pipe(texts, batch_size=256, n_process=n_proc):
        out.append(" ".join(tok.lemma_.lower() for tok in doc
                            if not (tok.is_stop or tok.is_punct or tok.is_space)))
    return out


def normalize_gender(value):
    """Map free-text gender input to 'male' / 'female' / 'other'."""
    v = str(value).strip().lower()
    if v in {"m", "male", "man", "boy"}:
        return "male"
    if v in {"f", "female", "woman", "girl"}:
        return "female"
    return "other"
