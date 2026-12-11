import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DEFAULT_WEIGHTS = {"model": 0.40, "stated": 0.25, "novelty": 0.20, "rarity": 0.15}


def add_scores(tpl: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    t = tpl.copy()
    t["rarity"] = 1 - np.log1p(t["n_lines"]) / np.log1p(t["n_lines"].max())
    t["novelty"] = 1 - t["best_sim"].clip(0, 1)
    t["stated"] = t["stated_score"].fillna(0.0)
    if not t["stated_score"].notna().any():
        w["stated"] = 0.0
    cols = {"model": "model_p", "stated": "stated", "novelty": "novelty", "rarity": "rarity"}
    total = sum(w.values())
    t["suspicion"] = sum(w[k] * t[c] for k, c in cols.items()) / total
    return t.sort_values("suspicion", ascending=False).reset_index(drop=True)


def component_auc(t: pd.DataFrame) -> dict:
    """AUC of each component (and the score without 'stated') at predicting
    stated WARN+ among templates that carry a stated level. {} if not computable."""
    known = t[t["stated_score"].notna()]
    y = (known["stated_score"] >= 0.6).astype(int)
    if y.nunique() < 2:
        return {}
    w = {"model": 0.4, "novelty": 0.2, "rarity": 0.15}
    blend = (w["model"] * known["model_p"] + w["novelty"] * known["novelty"]
             + w["rarity"] * known["rarity"]) / sum(w.values())
    out = {c: roc_auc_score(y, known[c]) for c in ("model_p", "novelty", "rarity")}
    out["suspicion_without_stated"] = roc_auc_score(y, blend)
    return out


def md_table(df: pd.DataFrame, cols: list, headers: list | None = None, width=90) -> str:
    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.2f}"
        s = "" if v is None else str(v)
        s = s.replace("|", "\\|").replace("\n", " ")
        return s if len(s) <= width else s[: width - 1] + "…"
    headers = headers or cols
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df[cols].itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines)


def build_markdown(t: pd.DataFrame, lines: pd.DataFrame, settings: dict, top=20, threshold=0.5) -> str:
    n_lines, n_tpl = len(lines), len(t)
    t = t.copy()
    t.insert(0, "rank", range(1, len(t) + 1))
    out = ["# Log analysis report", ""]
    stated = lines["level_canon"].value_counts().to_dict()
    out += [f"- **{n_lines}** lines collapsed into **{n_tpl}** templates",
            f"- stated levels: {stated if stated else 'none found in this log'}",
            f"- templates with no close Loghub match (sim < {threshold}): "
            f"**{int((~t['close_match']).sum())}** of {n_tpl}", ""]

    out += [f"## Look at these first (top {min(top, n_tpl)})", "",
            md_table(t.head(top),
                     ["rank", "suspicion", "n_lines", "model_p", "novelty", "stated_level", "first_line", "template"],
                     ["#", "score", "lines", "P(abn)", "novelty", "stated", "1st line", "template"]), ""]

    novel = t[~t["close_match"]].sort_values("n_lines", ascending=False).head(10)
    out += ["## No close Loghub match (most frequent first)", ""]
    out += [md_table(novel, ["n_lines", "best_sim", "template", "best_template"],
                     ["lines", "sim", "template", "nearest Loghub"]) if len(novel) else "_none_", ""]

    flagged = t[(t["model_p"] >= 0.5) & (t["stated_score"] == 0)].head(10)
    missed = t[(t["model_p"] < 0.2) & (t["stated_score"] >= 0.6)].head(10)
    out += ["## Model and stated level disagree", "",
            "**Model says abnormal, log says INFO/DEBUG:**", "",
            md_table(flagged, ["n_lines", "model_p", "template"]) if len(flagged) else "_none_", "",
            "**Log says WARN+, model sees nothing unusual:**", "",
            md_table(missed, ["n_lines", "model_p", "stated_level", "template"]) if len(missed) else "_none_", ""]

    auc = component_auc(t)
    out += ["## Do the components help?", ""]
    if auc:
        out += ["AUC for predicting stated WARN+ templates (higher is better, 0.5 = chance):", ""]
        out += [f"- `{k}`: {v:.2f}" for k, v in auc.items()] + [""]
    else:
        out += ["_Needs a log with both normal and WARN+ stated levels._", ""]

    out += ["## Settings", ""] + [f"- {k}: {v}" for k, v in settings.items()]
    return "\n".join(out) + "\n"
