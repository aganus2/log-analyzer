import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from data import embed_texts, strip_placeholders

TOKEN = re.compile(r"[a-z][a-z_]+")
STOP = set("the of to for is in on a an and or at by with from as it be was are not no this that".split())


def tokenize(text: str):
    return [t for t in TOKEN.findall(strip_placeholders(text)) if t not in STOP]


class BM25:
    """Okapi BM25 (small, dependency-free; rank_bm25 would work the same way)."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avgdl = self.len.mean() if len(docs) and self.len.mean() > 0 else 1.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, q_tokens):
        s = np.zeros(len(self.tf))
        for t in q_tokens:
            if t not in self.idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl))
        return s


class Index:
    """backend: 'bm25' | 'tfidf' | 'embed'. scores(query) -> one score per text."""

    def __init__(self, texts, backend="bm25"):
        self.backend = backend
        texts = [strip_placeholders(t) for t in texts]
        if backend == "bm25":
            self.m = BM25([tokenize(t) for t in texts])
        elif backend == "tfidf":
            self.vec = TfidfVectorizer(token_pattern=r"[a-z][a-z_]+", sublinear_tf=True, stop_words=list(STOP))
            self.m = self.vec.fit_transform(texts)
        elif backend == "embed":
            self.m = embed_texts(texts)
        else:
            raise ValueError(f"unknown backend {backend}")

    def scores(self, query: str) -> np.ndarray:
        if self.backend == "bm25":
            return self.m.scores(tokenize(query))
        if self.backend == "tfidf":
            return linear_kernel(self.vec.transform([query.lower()]), self.m)[0]
        return self.m @ embed_texts([query])[0]


def top_k(index: Index, df: pd.DataFrame, query: str, k=5, min_score=0.0) -> pd.DataFrame:
    s = index.scores(query)
    order = np.argsort(-s)[:k]
    out = df.iloc[order].copy()
    out["score"] = s[order]
    return out[out["score"] > min_score]


def expand_query(query, ref_index: Index, ref_df: pd.DataFrame, n_templates=3, n_terms=6):
    """Append the most common new words from the Loghub templates best matching `query`.
    Returns (expanded_query, hits). hits is empty if nothing in Loghub matched."""
    hits = top_k(ref_index, ref_df, query, k=n_templates)
    if hits.empty:
        return query, hits
    have = set(tokenize(query))
    counts = Counter(t for txt in hits["text"] for t in set(tokenize(txt)) if t not in have)
    terms = [t for t, _ in counts.most_common(n_terms)]
    return (query + " " + " ".join(terms)).strip(), hits


def search_with_expansion(query, user_tpl: pd.DataFrame, ref_df: pd.DataFrame, backend="bm25", k=5):
    """Before/after comparison. If BM25 finds no Loghub overlap, tries embeddings for expansion."""
    user_index = Index(user_tpl["template"], backend)
    ref_index = Index(ref_df["text"], backend)
    before = top_k(user_index, user_tpl, query, k)
    expanded, hits = expand_query(query, ref_index, ref_df)
    if hits.empty and backend != "embed":
        try:
            expanded, hits = expand_query(query, Index(ref_df["text"], "embed"), ref_df)
        except ImportError:
            pass
    after = top_k(user_index, user_tpl, expanded, k)
    return {"query": query, "before": before, "expanded_query": expanded,
            "loghub_hits": hits, "after": after}


def format_result(res: dict) -> str:
    def rows(df):
        if df.empty:
            return ["    (no results)"]
        return [f"    {r.score:6.2f}  [{r.n_lines}x] {r.template[:90]}" for r in df.itertuples()]

    lines = [f"Query: {res['query']!r}", "  before expansion:"] + rows(res["before"])
    lines.append(f"  expanded to: {res['expanded_query']!r}")
    if not res["loghub_hits"].empty:
        lines.append("  using Loghub templates: " + "; ".join(
            f"{r.system}: {r.template[:50]}" for r in res["loghub_hits"].itertuples()))
    lines += ["  after expansion:"] + rows(res["after"])
    return "\n".join(lines)
