import argparse
import warnings
from pathlib import Path

import joblib

import match
import model
import parse
import report
import search
import templates
from data import add_target, load_all


def parse_weights(s):
    if not s:
        return None
    return {k: float(v) for k, v in (p.split("=") for p in s.split(","))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logfile", nargs="?", help="log file to analyse")
    ap.add_argument("--loghub", default="loghub", help="path to the cloned loghub repo")
    ap.add_argument("--out", help="write the markdown report here (default: print)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--features", default="char", choices=["word", "char", "word+char", "embed"])
    ap.add_argument("--unit", default="template", choices=["line", "template"],
                    help="train the classifier on lines or on templates")
    ap.add_argument("--debug-policy", default="normal", choices=["normal", "drop"],
                    help="DEBUG/VERBOSE lines: count as normal, or exclude")
    ap.add_argument("--sim-th", type=float, default=0.4, help="Drain similarity threshold")
    ap.add_argument("--depth", type=int, default=4, help="Drain tree depth (>=3)")
    ap.add_argument("--match-threshold", type=float, default=0.5, help="similarity below this = no close match")
    ap.add_argument("--match-backend", default="tfidf", choices=["tfidf", "embed"])
    ap.add_argument("--weights", help="e.g. model=0.5,stated=0.2,novelty=0.2,rarity=0.1")
    ap.add_argument("--query", action="append", default=[], help="search query (repeatable)")
    ap.add_argument("--search-backend", default="bm25", choices=["bm25", "tfidf", "embed"])
    ap.add_argument("--eval", action="store_true", help="run the leave-one-system-out evaluation")
    ap.add_argument("--exclude-system", action="append", default=[],
                    help="drop this Loghub system from training and matching (use when your log IS a Loghub file)")
    ap.add_argument("--retrain", action="store_true", help="ignore the cached model")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    ref_lines = add_target(load_all(args.loghub), args.debug_policy)
    ref_lines = ref_lines[~ref_lines["system"].isin(args.exclude_system)]

    if args.eval:
        print("== leave-one-system-out"); model.leave_one_system_out(ref_lines, args.features, args.unit)
        print("\n== ablation"); model.run_ablation(ref_lines)
    if not args.logfile:
        if not args.eval:
            ap.error("give a logfile or --eval")
        return

    excl = "-".join(sorted(args.exclude_system)) or "none"
    cache = Path(f".model_{args.features}_{args.unit}_{args.debug_policy}_ex-{excl}.joblib")
    if cache.exists() and not args.retrain:
        pipe = joblib.load(cache)
    else:
        pipe = model.train_final(ref_lines, args.features, args.unit)
        joblib.dump(pipe, cache)

    lines = parse.read_log(args.logfile)
    print(parse.summarize(lines))
    lines, tpl = templates.mine_user_log(lines, args.sim_th, args.depth)
    tpl["model_p"] = model.score_templates(pipe, lines, tpl, args.unit)

    ref = match.build_reference(ref_lines)
    tpl = match.match_templates(tpl, ref, args.match_threshold, args.match_backend)
    tpl = report.add_scores(tpl, parse_weights(args.weights))

    settings = {"features": args.features, "unit": args.unit, "debug_policy": args.debug_policy,
                "drain sim_th/depth": f"{args.sim_th}/{args.depth}",
                "match threshold": f"{args.match_threshold} ({args.match_backend})",
                "weights": parse_weights(args.weights) or report.DEFAULT_WEIGHTS}
    md = report.build_markdown(tpl, lines, settings, args.top, args.match_threshold)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"report written to {args.out}")
    else:
        print(md)

    for q in args.query:
        print(search.format_result(search.search_with_expansion(q, tpl, ref, args.search_backend)))


if __name__ == "__main__":
    main()
