import pandas as pd
import pytest
from conftest import clean

from transaction_labeler import __version__
from transaction_labeler.cli import main
from transaction_labeler.schema import CATEGORIES

ARGS = ["--seed", "5", "--transactions", "3000", "--businesses", "80"]


def run_cli(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, clean(captured.out), clean(captured.err)


def test_apply_prints_the_rule_summary(capsys):
    code, out, _ = run_cli(capsys, "apply", *ARGS)
    assert code == 0
    assert "3000 transactions, 18 rules, label matrix (3000, 18) int8" in out
    assert "rule coverage overlap conflict est.acc true.acc" in out
    for name in ("kw_vendors_core", "mcc_primary", "weekend_meals", "payroll_day"):
        assert name in out


def test_apply_summary_is_stable_between_runs(capsys):
    first = run_cli(capsys, "apply", *ARGS)
    second = run_cli(capsys, "apply", *ARGS)
    assert first == second
    other = run_cli(capsys, "apply", "--seed", "6", "--transactions", "3000", "--businesses", "80")
    assert other != first


def test_simulate_then_apply_from_csv_matches_in_memory(tmp_path, capsys):
    path = tmp_path / "t.csv"
    code, out, _ = run_cli(
        capsys,
        "simulate",
        "--seed",
        "5",
        "--transactions",
        "3000",
        "--businesses",
        "80",
        "--out",
        str(path),
    )
    assert code == 0 and "wrote 3000 transactions for 80 businesses" in out
    from_csv = run_cli(capsys, "apply", "--data", str(path))
    in_memory = run_cli(capsys, "apply", *ARGS)
    assert from_csv == in_memory


def test_fit_reports_prior_and_writes_posteriors(tmp_path, capsys):
    out_path = tmp_path / "post.csv"
    code, out, _ = run_cli(capsys, "fit", *ARGS, "--out", str(out_path))
    assert code == 0
    assert "class prior (estimated / true)" in out
    for name in CATEGORIES:
        assert name in out
    post = pd.read_csv(out_path)
    assert list(post.columns) == ["txn_id", *CATEGORIES, "predicted", "covered"]
    assert len(post) == 3000
    assert (post[list(CATEGORIES)].sum(axis=1) - 1).abs().max() < 1e-4


def test_evaluate_prints_every_strategy_and_the_audit(capsys):
    code, out, _ = run_cli(capsys, "evaluate", *ARGS)
    assert code == 0
    for label in (
        "majority vote (covered rows)",
        "label model (covered rows)",
        "label model, dependence fixed (covered rows)",
        "end model (covered rows)",
        "end model (rows no rule covers)",
        "final labels (every row)",
    ):
        assert label in out
    assert "Wilson 95% interval" in out


def test_evaluate_needs_the_hidden_category(tmp_path, capsys):
    from transaction_labeler.schema import write_csv
    from transaction_labeler.simulate import simulate

    write_csv(simulate(5, 1500, 40).drop(columns=["category"]), tmp_path / "t.csv")
    code, out, err = run_cli(capsys, "evaluate", "--data", str(tmp_path / "t.csv"))
    assert code == 2 and "category" in err


def test_explain_shows_votes_and_a_posterior_that_sums_to_one(capsys):
    code, out, _ = run_cli(capsys, "explain", *ARGS, "--txn-id", "10")
    assert code == 0
    assert "txn 10" in out and "rule votes:" in out and "posterior:" in out
    assert "hidden category:" in out
    tail = out.rsplit("posterior:", 1)[1].split()
    shares = [float(tok) for tok in tail if tok[0].isdigit()]
    assert len(shares) == len(CATEGORIES)
    assert sum(shares) == pytest.approx(1.0, abs=2e-3)


def test_explain_unknown_transaction(capsys):
    code, _, err = run_cli(capsys, "explain", *ARGS, "--txn-id", "999999")
    assert code == 2 and "no transaction with txn_id 999999" in err


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([])
