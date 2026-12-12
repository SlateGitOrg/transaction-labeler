"""Command line: simulate, apply, fit, evaluate, explain."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import numpy as np
import pandas as pd

from transaction_labeler import __version__
from transaction_labeler import evaluate as ev
from transaction_labeler.pipeline import Run, run_pipeline, score_table
from transaction_labeler.schema import CATEGORIES, read_csv, write_csv
from transaction_labeler.simulate import DEFAULT_BUSINESSES, DEFAULT_N, simulate

DEFAULT_SEED = 7


def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", help="transactions CSV (default: simulate in memory)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="simulation seed")
    p.add_argument("--transactions", type=int, default=DEFAULT_N, help="rows to simulate")
    p.add_argument("--businesses", type=int, default=DEFAULT_BUSINESSES, help="businesses")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transaction-labeler",
        description="Label bank transactions with weak rules and a Dawid-Skene label model.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="write simulated transactions to a CSV")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--transactions", type=int, default=DEFAULT_N)
    p.add_argument("--businesses", type=int, default=DEFAULT_BUSINESSES)
    p.add_argument("--out", required=True, help="output CSV path")

    p = sub.add_parser("apply", help="apply the rules and print per-rule statistics")
    _add_data_args(p)

    p = sub.add_parser("fit", help="fit the label model and report what it learned")
    _add_data_args(p)
    p.add_argument("--out", help="write posteriors to this CSV")

    p = sub.add_parser("evaluate", help="score every strategy against the hidden category")
    _add_data_args(p)

    p = sub.add_parser("explain", help="show each rule's vote and the posterior for one row")
    _add_data_args(p)
    p.add_argument("--txn-id", type=int, required=True)
    return parser


def _frame(args: argparse.Namespace) -> pd.DataFrame:
    if args.data:
        return read_csv(args.data)
    return simulate(args.seed, args.transactions, args.businesses)


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}%"


def _cmd_simulate(args: argparse.Namespace) -> int:
    df = simulate(args.seed, args.transactions, args.businesses)
    write_csv(df, args.out)
    print(
        f"wrote {len(df)} transactions for {df['business_id'].nunique()} businesses to {args.out}"
    )
    return 0


def _rule_table(run: Run) -> str:
    stats = run.stats
    est = run.estimated_accuracy()
    true = run.true_accuracy()
    columns = ("coverage", "overlap", "conflict", "est.acc", "true.acc")
    header = f"{'rule':<22} " + " ".join(f"{c:>8}" for c in columns)
    lines = [header, "-" * len(header)]
    for j, row in stats.iterrows():
        t = _pct(true[j]) if true is not None else "n/a"
        lines.append(
            f"{row['rule']:<22} {_pct(row['coverage']):>8} {_pct(row['overlap']):>8} "
            f"{_pct(row['conflict']):>8} {_pct(est[j]):>8} {t:>8}"
        )
    return "\n".join(lines)


def _cmd_apply(args: argparse.Namespace) -> int:
    run = run_pipeline(_frame(args), train_end_model=False)
    n_rules = run.L.shape[1]
    print(f"{len(run.df)} transactions, {n_rules} rules, label matrix {run.L.shape} int8")
    print(f"rows no rule covers: {_pct(1 - run.covered.mean())}")
    print()
    print(_rule_table(run))
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    run = run_pipeline(_frame(args), train_end_model=False)
    dep = run.dependence
    print(f"EM iterations: {dep.initial.n_iter_} (first fit), {dep.model.n_iter_} (after fix)")
    print("class prior (estimated" + (" / true)" if run.truth is not None else ")"))
    assert dep.model.prior_ is not None
    for c, name in enumerate(CATEGORIES):
        est = dep.model.prior_[c]
        true = f" / {_pct(float((run.truth == c).mean()))}" if run.truth is not None else ""
        print(f"  {name:<16} {_pct(est)}{true}")
    print()
    if dep.flagged:
        print("dependent rule pairs collapsed (z = excess agreement over independence):")
        for s in dep.flagged:
            print(f"  {run.names[s.a]} + {run.names[s.b]}: z={s.z:.1f}, overlap={s.n_overlap}")
    else:
        print("no dependent rule pairs above z=3")
    if args.out:
        out = pd.DataFrame(run.posterior_fixed, columns=list(CATEGORIES))
        out.insert(0, "txn_id", run.df["txn_id"].to_numpy())
        out["predicted"] = [CATEGORIES[i] for i in run.posterior_fixed.argmax(axis=1)]
        out["covered"] = run.covered
        write_csv(out.round(6), args.out)
        print(f"\nwrote posteriors to {args.out}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    run = run_pipeline(_frame(args))
    if run.truth is None:
        print("evaluate needs a 'category' column (the hidden truth)", file=sys.stderr)
        return 2
    scores = score_table(run)
    header = f"{'strategy':<46} {'rows':>6} {'accuracy':>9} {'macro-F1':>9}"
    print(header)
    print("-" * len(header))
    for s in scores:
        print(f"{s.name:<46} {s.rows:>6} {_pct(s.accuracy):>9} {s.macro_f1:>9.3f}")
    audit = ev.audit_estimate(
        run.posterior_fixed.argmax(axis=1),
        run.truth,
        np.flatnonzero(run.covered),
        seed=args.seed,
    )
    truth_acc = ev.accuracy(run.posterior_fixed.argmax(axis=1)[run.covered], run.truth[run.covered])
    print()
    print(
        f"audit of {audit.n} random covered rows: {audit.correct}/{audit.n} correct, "
        f"estimate {_pct(audit.estimate)}, Wilson 95% interval "
        f"[{_pct(audit.low)}, {_pct(audit.high)}] (true accuracy {_pct(truth_acc)})"
    )
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    run = run_pipeline(_frame(args))
    ids = run.df["txn_id"].to_numpy()
    hits = np.flatnonzero(ids == args.txn_id)
    if hits.size == 0:
        print(f"no transaction with txn_id {args.txn_id}", file=sys.stderr)
        return 2
    i = int(hits[0])
    row = run.df.iloc[i]
    print(
        f"txn {row['txn_id']}  {row['date']}  business {row['business_id']}\n"
        f"merchant {row['merchant']!r}  MCC {row['mcc']}  amount {row['amount']:.2f}"
    )
    if run.truth is not None:
        print(f"hidden category: {CATEGORIES[run.truth[i]]}")
    print("\nrule votes:")
    abstained = 0
    for j, name in enumerate(run.names):
        vote = int(run.L[i, j])
        if vote < 0:
            abstained += 1
        else:
            print(f"  {name:<22} -> {CATEGORIES[vote]}")
    print(f"  ({abstained} rules abstain)")
    merged = [[run.names[j] for j in g] for g in run.dependence.groups if len(g) > 1]
    if merged:
        print(
            "  collapsed into one rule for the posterior: "
            + "; ".join(" + ".join(g) for g in merged)
        )
    print("\nposterior:")
    post = run.posterior_fixed[i]
    for c in np.argsort(-post, kind="stable"):
        print(f"  {CATEGORIES[c]:<16} {post[c]:.3f}")
    if not run.covered[i]:
        assert run.end_pred is not None
        print(f"\nno rule covers this row; the end model predicts {CATEGORIES[run.end_pred[i]]}")
    return 0


_COMMANDS = {
    "simulate": _cmd_simulate,
    "apply": _cmd_apply,
    "fit": _cmd_fit,
    "evaluate": _cmd_evaluate,
    "explain": _cmd_explain,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return _COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
