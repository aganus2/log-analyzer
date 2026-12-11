import re
from pathlib import Path

import numpy as np
import pandas as pd

SYSTEMS = [
    "Android", "Apache", "BGL", "HDFS", "HPC", "Hadoop", "HealthApp",
    "Mac", "OpenSSH", "OpenStack", "Proxifier", "Thunderbird",
    "Zookeeper",
]

RENAME = {
    "LineId": "line_id",
    "Content": "content",
    "EventId": "event_id",
    "EventTemplate": "template",
    "Level": "level",
    "Label": "label",          # BGL / Thunderbird: "-" = normal, anything else = alert
    "Component": "component",
    "Program": "component",    # Proxifier
}
COMMON_COLS = ["system", "line_id", "content", "content_clean", "event_id",
               "template_id", "template", "level", "label", "component"]

# ---------------------------------------------------------------- masking
MASKS = [
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b"), "<IP>"),
    (re.compile(r"\b[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5}\b"), "<MAC>"),
    (re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b"), "<TIME>"),
    (re.compile(r"\b0[xX][0-9a-fA-F]+\b"), "<HEX>"),
    # long hex strings mixing digits and letters (hashes, ids)
    (re.compile(r"\b(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{8,}\b"), "<HEX>"),
    (re.compile(r"(?<![A-Za-z])\d+(?:\.\d+)?"), "<NUM>"),
]
PLACEHOLDER = re.compile(r"<[A-Z*]+>")


def mask_text(text: str) -> str:
    """Replace UUIDs, IPs, MACs, times, hex strings and numbers with placeholders."""
    for pattern, token in MASKS:
        text = pattern.sub(token, text)
    return re.sub(r"\s+", " ", text).strip()


def strip_placeholders(text) -> str:
    """Text the vectorizers should see: no <NUM>/<*>/... tokens, lowercased.
    Placeholders appear in nearly every template and would dominate similarity."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", PLACEHOLDER.sub(" ", text)).strip().lower()


# ---------------------------------------------------------------- levels
_LEVEL_CANON = {
    "DEBUG": "DEBUG", "D": "DEBUG", "VERBOSE": "DEBUG", "V": "DEBUG", "TRACE": "DEBUG",
    "INFO": "INFO", "I": "INFO", "INFORMATION": "INFO", "NOTICE": "INFO",
    "WARN": "WARN", "WARNING": "WARN", "W": "WARN",
    "ERROR": "ERROR", "ERR": "ERROR", "E": "ERROR", "SEVERE": "ERROR",
    "FAILURE": "ERROR", "CRIT": "ERROR", "CRITICAL": "ERROR",
    "FATAL": "FATAL", "F": "FATAL", "EMERG": "FATAL", "EMERGENCY": "FATAL",
    "ALERT": "FATAL", "PANIC": "FATAL", "ASSERT": "FATAL",
}
LEVEL_RANK = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3, "FATAL": 4}
# how "stated-bad" a level is, used as one component of the suspicion score
LEVEL_SCORE = {"DEBUG": 0.0, "INFO": 0.0, "WARN": 0.6, "ERROR": 1.0, "FATAL": 1.0}


def canon_level(s):
    """Map any raw level string to DEBUG/INFO/WARN/ERROR/FATAL, or None if unknown."""
    if s is None or (not isinstance(s, str) and pd.isna(s)):
        return None
    return _LEVEL_CANON.get(str(s).strip().upper())


def add_target(df: pd.DataFrame, debug_policy: str = "normal", use_label: bool = True) -> pd.DataFrame:
    """Add `level_canon` and `abnormal` (1.0 / 0.0 / NaN = unlabeled).

    debug_policy: how DEBUG/VERBOSE/TRACE lines are treated
        "normal": abnormal=0 (they are routine)      "drop": abnormal=NaN (excluded)
    use_label: where a Label column exists (BGL, Thunderbird) it overrides the level:
        Label == "-" -> normal, anything else -> abnormal.
    WARN and above are abnormal; INFO is normal. Unknown levels (e.g. HPC states) stay NaN.
    """
    if debug_policy not in ("normal", "drop"):
        raise ValueError("debug_policy must be 'normal' or 'drop'")
    df = df.copy()
    df["level_canon"] = df["level"].map(canon_level)
    mapping = {"DEBUG": 0.0 if debug_policy == "normal" else np.nan,
               "INFO": 0.0, "WARN": 1.0, "ERROR": 1.0, "FATAL": 1.0}
    y = df["level_canon"].map(mapping).astype(float)
    if use_label:
        has = df["label"].notna()
        y[has] = (df.loc[has, "label"].astype(str).str.strip() != "-").astype(float)
    df["abnormal"] = y
    return df


# ---------------------------------------------------------------- loading
def _find_csv(root: Path, system: str) -> Path:
    exact = root / system / f"{system}_2k.log_structured.csv"
    if exact.exists():
        return exact
    matches = list((root / system).glob("*_2k.log_structured.csv"))
    if not matches:
        raise FileNotFoundError(f"No structured 2k CSV found for {system} in {root / system}")
    return matches[0]


def load_system(root, system: str) -> pd.DataFrame:
    root = Path(root)
    df = pd.read_csv(_find_csv(root, system), encoding_errors="replace")
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    for col in ("line_id", "content", "event_id", "template", "level", "label", "component"):
        if col not in df.columns:
            df[col] = pd.NA
    df["content"] = df["content"].fillna("").astype(str)
    df["template"] = df["template"].fillna("").astype(str)
    df["system"] = system
    # EventIds like "E1" repeat across systems -> globally unique template id.
    df["template_id"] = system + "_" + df["event_id"].astype(str)
    df["content_clean"] = df["content"].map(mask_text)
    return df[COMMON_COLS]


def load_all(root="loghub") -> pd.DataFrame:
    frames = [load_system(root, s) for s in SYSTEMS]
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- embeddings (optional)
_EMB_MODEL = None


def embed_texts(texts, model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """L2-normalised sentence embeddings. Needs `pip install sentence-transformers`."""
    global _EMB_MODEL
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:  # pragma: no cover
        raise ImportError("embedding backend needs: pip install sentence-transformers") from e
    if _EMB_MODEL is None:
        _EMB_MODEL = SentenceTransformer(model_name)
    return np.asarray(_EMB_MODEL.encode(list(texts), normalize_embeddings=True,
                                        show_progress_bar=False))


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "loghub"
    df = add_target(load_all(root))
    print(df.shape)
    print(df.groupby("system").agg(lines=("content", "size"),
                                   templates=("template_id", "nunique"),
                                   labeled=("abnormal", lambda s: s.notna().sum()),
                                   abnormal_rate=("abnormal", "mean")).round(3))
    print(df[["system", "content", "content_clean"]].sample(8, random_state=0).to_string())
