"""TF-IDF-based keyword extraction.

For each document we pick the top-N terms by TF-IDF score, using the global
corpus as the IDF source. Russian and English stopwords filtered. No external
models — fast, deterministic, and works offline.
"""
from __future__ import annotations

import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer

# Curated stopwords — sklearn's English list + a Russian set.
RU_STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а",
    "то", "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же",
    "вы", "за", "бы", "по", "только", "ее", "мне", "было", "вот", "от",
    "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда", "даже",
    "ну", "вдруг", "ли", "если", "уже", "или", "быть", "был", "него",
    "до", "вас", "нибудь", "опять", "уж", "вам", "ведь", "там", "потом",
    "себя", "ничего", "ей", "может", "они", "тут", "где", "есть", "надо",
    "ней", "для", "мы", "тебя", "их", "чем", "была", "сам", "чтоб", "без",
    "будто", "чего", "раз", "тоже", "себе", "под", "будет", "ж", "тогда",
    "кто", "этот", "того", "потому", "этого", "какой", "совсем", "ним",
    "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "кажется",
    "сейчас", "были", "куда", "зачем", "всех", "никогда", "можно", "при",
    "наконец", "два", "об", "другой", "хоть", "после", "над", "больше",
    "тот", "через", "эти", "нас", "про", "всего", "них", "какая", "много",
    "разве", "сказать", "три", "эту", "моя", "впрочем", "хорошо", "свою",
    "этой", "перед", "иногда", "лучше", "чуть", "том", "нельзя", "такой",
    "им", "более", "всегда", "конечно", "всю", "между",
}

WORD_RE = re.compile(r"\b[а-яА-ЯёЁa-zA-Z][а-яА-ЯёЁa-zA-Z-]{2,}\b")


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def extract_keywords_from_doc(text: str, top_n: int = 15) -> list[tuple[str, float]]:
    """Single-doc fallback — raw TF for when we don't have corpus IDF."""
    tokens = [t for t in _tokenize(text) if t not in RU_STOPWORDS and len(t) > 2]
    if not tokens:
        return []
    counts = Counter(tokens)
    total = sum(counts.values())
    return [(w, c / total) for w, c in counts.most_common(top_n)]


def extract_keywords_corpus(
    docs: list[tuple[int, str]],
    top_n: int = 15,
) -> dict[int, list[tuple[str, float]]]:
    """Corpus-aware TF-IDF keyword extraction.

    Args:
        docs: list of (file_id, text) tuples
        top_n: top N keywords per doc

    Returns:
        dict of file_id -> [(keyword, score), ...]
    """
    if not docs:
        return {}

    # Combine sklearn English stopwords with Russian ones.
    vectorizer = TfidfVectorizer(
        tokenizer=_tokenize,
        stop_words=list(RU_STOPWORDS) + ["the", "a", "an", "of", "to", "in", "and", "or", "is", "for", "on", "with", "as", "this", "that", "it", "by", "be", "are", "was", "were", "at", "from", "but", "not", "have", "has", "had", "will", "would", "can", "could", "should", "do", "does", "did"],
        max_features=5000,
        token_pattern=None,
    )
    file_ids = [fid for fid, _ in docs]
    texts = [text for _, text in docs]
    matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    result: dict[int, list[tuple[str, float]]] = {}
    for i, file_id in enumerate(file_ids):
        row = matrix[i].toarray()[0]
        top_idx = row.argsort()[-top_n:][::-1]
        result[file_id] = [
            (feature_names[j], float(row[j]))
            for j in top_idx
            if row[j] > 0
        ]
    return result


# Public alias used in ingestion (single-doc fallback).
extract_keywords = extract_keywords_from_doc
