import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import FeatureUnion, make_pipeline

from data import add_target, embed_texts, load_all, strip_placeholders

WORD_TOKEN = r"[A-Za-z][A-Za-z_]+"


class EmbedTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return embed_texts(list(X))


def make_features(kind: str):
    word = lambda: TfidfVectorizer(token_pattern=WORD_TOKEN, ngram_range=(1, 2), sublinear_tf=True)
    char = lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                   max_features=150_000)
    if kind == "word":
        return word()
    if kind == "char":
        return char()
    if kind == "word+char":
        return FeatureUnion([("w", word()), ("c", char())])
    if kind == "embed":
        return EmbedTransformer()
    raise ValueError(f"unknown features: {kind}")


def build_pipeline(features="word", C=1.0):
    # balanced weights: most systems are ~95% normal, so accuracy would be meaningless
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
    return make_pipeline(make_features(features), clf)


def to_units(df: pd.DataFrame, unit: str) -> pd.DataFrame:
    """Training rows (text, y). `df` must have content_clean/template/template_id/abnormal."""
    if unit == "line":
        out = pd.DataFrame({"text": df["content_clean"].map(strip_placeholders), "y": df["abnormal"]})
    elif unit == "template":
        g = df.groupby("template_id").agg(template=("template", "first"), y=("abnormal", "mean"))
        out = pd.DataFrame({"text": g["template"].map(strip_placeholders), "y": (g["y"] >= 0.5).astype(float)})
    else:
        raise ValueError("unit must be 'line' or 'template'")
    return out[out["text"].str.len() > 0].reset_index(drop=True)


def labeled(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["abnormal"].notna()]


def leave_one_system_out(df, features="word", unit="template", C=1.0, verbose=True) -> pd.DataFrame:
    """Train on all other labeled systems, test on every line of the held-out one."""
    d = labeled(df)
    rows = []
    for system in sorted(d["system"].unique()):
        test, train_src = d[d.system == system], d[d.system != system]
        train = to_units(train_src, unit)
        y = test["abnormal"].astype(int).values
        x = test["content_clean"].map(strip_placeholders)
        pipe = build_pipeline(features, C).fit(train["text"], train["y"].astype(int))
        p = pipe.predict_proba(x)[:, 1]
        two = len(set(y)) == 2
        rows.append(dict(system=system, n=len(y), abnormal_rate=y.mean(),
                         auc=roc_auc_score(y, p) if two else np.nan,
                         ap=average_precision_score(y, p) if two else np.nan,
                         f1=f1_score(y, p >= 0.5, zero_division=0)))
    res = pd.DataFrame(rows)
    if verbose:
        print(res.round(3).to_string(index=False))
        m = res["auc"].mean()
        print(f"mean AUC={m:.3f}  mean F1={res['f1'].mean():.3f}")
        if m > 0.97:
            print("WARNING: AUC this high usually means leakage; check the splits.")
    return res


def run_ablation(df, units=("line", "template"), kinds=("word", "char", "word+char")):
    """features x unit grid, macro-averaged over held-out systems."""
    rows = []
    for unit in units:
        for kind in kinds:
            r = leave_one_system_out(df, kind, unit, verbose=False)
            rows.append(dict(unit=unit, features=kind, mean_auc=r.auc.mean(),
                             mean_ap=r.ap.mean(), mean_f1=r.f1.mean(), systems=r.auc.notna().sum()))
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    return out


def train_final(df, features="word", unit="template", C=1.0):
    return build_pipeline(features, C).fit(*(lambda u: (u["text"], u["y"].astype(int)))(to_units(labeled(df), unit)))


def score_templates(pipe, lines: pd.DataFrame, tpl: pd.DataFrame, unit="template") -> pd.Series:
    """P(abnormal) per user template, indexed like `tpl`.
    unit='template': score the template text. unit='line': mean over its lines."""
    if unit == "template":
        return pd.Series(pipe.predict_proba(tpl["template"].map(strip_placeholders))[:, 1], index=tpl.index)
    p = pipe.predict_proba(lines["content_clean"].map(strip_placeholders))[:, 1]
    mean = pd.Series(p, index=lines.index).groupby(lines["template_id"]).mean()
    return tpl["template_id"].map(mean)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    root = sys.argv[1] if len(sys.argv) > 1 else "loghub"
    data = add_target(load_all(root))
    print("== per-system, word features, template unit"); leave_one_system_out(data, "word", "template")
    print("\n== ablation"); run_ablation(data)
