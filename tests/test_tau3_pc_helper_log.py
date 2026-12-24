"""Unit tests for the helper-log extractor
(experiments/tau3-improve-20261024/pc_helper_log.py).

The committed helper log is what lets the ledger's statements about the
helper's recommendations ("the winner matched golden", "097 returned
220.84 three times") be re-derived from committed files alone, so the
fields that matter are pinned here on synthetic transcripts. No tau2
import, no .env read, no network.
"""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

spec = importlib.util.spec_from_file_location(
    "pc_helper_log", REPO_ROOT / "experiments/tau3-improve-20261024/pc_helper_log.py"
)
pc_helper_log = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc_helper_log)


def _referral_result():
    return {
        "kind": "referral", "scope": "personal", "objective": "combined_bonus",
        "winner": {"account_type": "Blue Account", "objective_bonus": 65, "eligible": True},
        "eligible_winners": ["Blue Account", "Green Account"],
        "ranking": [
            {"account_type": "Gold Years Account", "objective_bonus": 125, "eligible": False},
            {"account_type": "Blue Account", "objective_bonus": 65, "eligible": True},
        ],
        "tau2_params": {"account_type": "Blue Account"},
        "kb_missing": ["Gold Years Account: age unknown"],
    }


class TestNameOf:
    def test_dict_rows_reduce_to_the_product_name(self):
        assert pc_helper_log.name_of({"card_type": "EcoCard", "x": 1}) == "EcoCard"
        assert pc_helper_log.name_of({"account_type": "Blue Account"}) == "Blue Account"

    def test_strings_pass_through_and_other_dicts_give_none(self):
        assert pc_helper_log.name_of("Blue Account") == "Blue Account"
        assert pc_helper_log.name_of({"foo": 1}) is None


class TestSummarize:
    def test_referral_keeps_the_recommendation_fields(self):
        out = pc_helper_log.summarize(json.dumps(_referral_result()))
        assert out["kind"] == "referral"
        assert out["winner"] == "Blue Account"
        assert out["eligible_winners"] == ["Blue Account", "Green Account"]
        assert out["tau2_params"] == {"account_type": "Blue Account"}
        assert out["ranking"] == [
            {"account_type": "Gold Years Account", "objective_bonus": 125, "eligible": False},
            {"account_type": "Blue Account", "objective_bonus": 65, "eligible": True},
        ]
        assert out["kb_missing"] == ["Gold Years Account: age unknown"]

    def test_card_ranking_is_a_list_of_names(self):
        out = pc_helper_log.summarize({
            "kind": "credit_card",
            "winner": {"card_type": "Silver Rewards Card"},
            "ranking": [{"card_type": "Silver Rewards Card"}, {"card_type": "EcoCard"}],
            "eliminated": [{"card_type": "Platinum Rewards Card"}], "kb_missing": [],
        })
        assert out["winner"] == "Silver Rewards Card"
        assert out["ranking"] == ["Silver Rewards Card", "EcoCard"]
        assert "eliminated" not in out

    def test_amount_kinds_keep_the_numbers(self):
        out = pc_helper_log.summarize({
            "kind": "apy_shortfall", "expected_apy": 6.65, "relationship_bonus_apy": 0.0,
            "expected_interest": 554.17, "amount_difference_str": "220.84",
            "tau2_params": {"amount": 220.84, "credit_type": "interest_correction"},
            "kb_missing": [],
        })
        assert out["amount_difference_str"] == "220.84"
        assert out["expected_interest"] == 554.17
        assert out["tau2_params"] == {"amount": 220.84, "credit_type": "interest_correction"}
        refund = pc_helper_log.summarize({"kind": "fee_refund", "total_refund_str": "35.00",
                                          "tau2_params": {"amount": 35.0}, "kb_missing": []})
        assert refund["total_refund_str"] == "35.00"

    def test_rejected_and_unparseable_calls_keep_the_error(self):
        rejected = pc_helper_log.summarize(json.dumps({"error": "referral_deposit is required"}))
        assert rejected == {"error": "referral_deposit is required"}
        prose = pc_helper_log.summarize("ValueError: unknown compute kind ''")
        assert prose == {"error": "ValueError: unknown compute kind ''"}
        assert pc_helper_log.summarize({"kind": "x", "error": "boom"}) == {"error": "boom"}


def _transcript(tmp_path: Path, task: str, calls: list[dict], reward: float = 0.0) -> None:
    sub = tmp_path / "run-a"
    sub.mkdir(exist_ok=True)
    (sub / f"{task}.json").write_text(json.dumps(
        {"task": task, "reward": reward, "product_calc_log": calls}))


class TestRowsFor:
    def test_one_row_per_call_in_task_then_step_order(self, tmp_path):
        base = {"kind": "credit_card", "winner": {"card_type": "EcoCard"},
                "ranking": [{"card_type": "EcoCard"}], "kb_missing": []}
        _transcript(tmp_path, "task_002", [
            {"step": 7, "tool": "compare_products", "args": {"kind": "credit_card"},
             "result": json.dumps(base)},
            {"step": 3, "tool": "compare_products", "args": {"kind": "credit_card"},
             "result": json.dumps(base)},
        ], reward=1.0)
        _transcript(tmp_path, "task_001", [
            {"step": 1, "tool": "compare_products", "args": {"kind": "credit_card"},
             "result": json.dumps(base)},
        ])
        rows = pc_helper_log.rows_for(tmp_path / "run-a", None)
        assert [(r["task"], r["step"]) for r in rows] == [
            ("task_001", 1), ("task_002", 7), ("task_002", 3)]
        assert rows[1]["reward"] == 1.0 and rows[1]["result"]["winner"] == "EcoCard"
        assert "run" not in rows[0]

    def test_run_column_is_added_only_when_asked(self, tmp_path):
        base = {"kind": "credit_card", "winner": {"card_type": "EcoCard"},
                "ranking": [{"card_type": "EcoCard"}], "kb_missing": []}
        _transcript(tmp_path, "task_097", [
            {"step": 17, "tool": "compare_products", "args": {"kind": "credit_card"},
             "result": json.dumps(base)}])
        assert pc_helper_log.rows_for(tmp_path / "run-a", "r1")[0]["run"] == "r1"
