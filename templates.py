import sys

import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from sklearn.metrics import adjusted_rand_score

from data import LEVEL_RANK, LEVEL_SCORE, canon_level


def make_miner(sim_th: float = 0.4, depth: int = 4, max_children: int = 100) -> TemplateMiner:
    cfg = TemplateMinerConfig()      # no masking_instructions: data.mask_text already did it
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth          # drain3 needs >= 3
    cfg.drain_max_children = max_children
    cfg.profiling_enabled = False
    return TemplateMiner(config=cfg)  # no persistence


def mine_templates(lines, sim_th: float = 0.4, depth: int = 4) -> pd.DataFrame:
    """One row per input line: cluster_id and the FINAL template of that cluster.
    (Templates generalise as lines arrive, so read them after the pass.)"""
    miner = make_miner(sim_th, depth)
    ids = [miner.add_log_message(line)["cluster_id"] for line in lines]
    final = {c.cluster_id: c.get_template() for c in miner.drain.clusters}
    return pd.DataFrame({"cluster_id": ids, "template": [final[i] for i in ids]})


def mine_user_log(lines: pd.DataFrame, sim_th: float = 0.4, depth: int = 4):
    """lines: output of parse.read_log. Returns (lines + template cols, template table)."""
    lines = lines.reset_index(drop=True).copy()
    msgs = lines["content_clean"].replace("", "<EMPTY>")
    out = mine_templates(msgs, sim_th, depth)
    lines["template_id"] = "user_C" + out["cluster_id"].astype(str)
    lines["template"] = out["template"].values

    lines["level_canon"] = lines["stated_level"].map(canon_level)
    lines["level_rank"] = lines["level_canon"].map(LEVEL_RANK)
    lines["stated_score"] = lines["level_canon"].map(LEVEL_SCORE)

    tpl = (lines.groupby("template_id", sort=False)
           .agg(template=("template", "first"),
                n_lines=("template", "size"),
                first_line=("line_no", "min"),
                example=("content", "first"),
                max_rank=("level_rank", "max"),
                stated_score=("stated_score", "max"))
           .reset_index())
    inv = {v: k for k, v in LEVEL_RANK.items()}
    tpl["stated_level"] = tpl["max_rank"].map(inv)
    return lines, tpl.drop(columns="max_rank")


def grouping_accuracy(truth: pd.Series, pred: pd.Series) -> float:
    """Loghub's grouping accuracy: a line counts only if its predicted cluster holds
    exactly the lines of one ground-truth group."""
    df = pd.DataFrame({"t": truth.values, "p": pred.values})
    true_sets = {frozenset(ix) for ix in df.groupby("t").indices.values()}
    ok = sum(len(ix) for ix in df.groupby("p").indices.values() if frozenset(ix) in true_sets)
    return ok / len(df)


def evaluate(root="loghub", systems=("Apache", "OpenSSH", "HDFS")):
    """Grid over sim_th/depth against the EventId ground truth of each system."""
    from data import load_system
    for system in systems:
        df = load_system(root, system)
        print(f"\n== {system} (truth templates: {df.event_id.nunique()})")
        for sim_th in (0.2, 0.4, 0.6):
            for depth in (3, 4, 5):
                out = mine_templates(df["content_clean"], sim_th, depth)
                ga = grouping_accuracy(df["event_id"], out["cluster_id"])
                ari = adjusted_rand_score(df["event_id"], out["cluster_id"])
                print(f"  sim_th={sim_th} depth={depth} clusters={out.cluster_id.nunique():3d} "
                      f"GA={ga:.3f} ARI={ari:.3f}")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "loghub"
    evaluate(root, tuple(sys.argv[2:]) or ("Apache", "OpenSSH", "HDFS"))
