import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from data import embed_texts, strip_placeholders


def build_reference(df: pd.DataFrame) -> pd.DataFrame:
    """One row per Loghub template (ids are system-prefixed, so they're unique)."""
    g = (df.groupby("template_id")
         .agg(system=("system", "first"), template=("template", "first"),
              n_lines=("content", "size"), abnormal_rate=("abnormal", "mean"))
         .reset_index())
    g["text"] = g["template"].map(strip_placeholders)
    return g[g["text"].str.len() > 0].reset_index(drop=True)


def _similarity(user_texts, ref_texts, backend):
    if backend == "embed":
        return embed_texts(user_texts) @ embed_texts(ref_texts).T
    vec = TfidfVectorizer(token_pattern=r"[A-Za-z][A-Za-z_]+", ngram_range=(1, 2), sublinear_tf=True)
    R = vec.fit_transform(ref_texts)
    return linear_kernel(vec.transform(user_texts), R)


def match_templates(tpl: pd.DataFrame, ref: pd.DataFrame, threshold=0.5, backend="tfidf") -> pd.DataFrame:
    """Adds best_ref, best_system, best_template, best_sim, best_abnormal_rate, close_match."""
    out = tpl.copy()
    texts = out["template"].map(strip_placeholders).tolist()
    sim = _similarity(texts, ref["text"].tolist(), backend)
    best = sim.argmax(axis=1)
    out["best_sim"] = sim[np.arange(len(out)), best]
    has = out["best_sim"] > 0
    pick = ref.iloc[best].reset_index(drop=True)
    out["best_ref"] = np.where(has, pick["template_id"], None)
    out["best_system"] = np.where(has, pick["system"], None)
    out["best_template"] = np.where(has, pick["template"], None)
    out["best_abnormal_rate"] = np.where(has, pick["abnormal_rate"], np.nan)
    out["close_match"] = out["best_sim"] >= threshold
    return out


def near_threshold(matched: pd.DataFrame, threshold=0.5, width=0.1, k=8) -> pd.DataFrame:
    """Examples just either side of the threshold; eyeball these to choose it."""
    m = matched[(matched["best_sim"] - threshold).abs() <= width].copy()
    m["dist"] = (m["best_sim"] - threshold).abs()
    return m.sort_values("dist").head(k)[["template", "best_sim", "best_template", "best_system"]]
