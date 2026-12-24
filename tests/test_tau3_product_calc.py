"""Tests for the tau3 local product-calc helper (default OFF).

product_calc (benchmarks/tau3bench/product_calc.py) implements the Phase-2
helper approved in PRODUCTCALC.md: two local tools (compare_products /
compute_amount) whose tables are compiled offline from the KB and re-verified
against the snapshot text. These tests pin down, zero-network:

- the switch (off by default, unknown values raise — never silently on/off);
- table verification against the real KB snapshot (skipped when the snapshot
  is absent);
- the 12 strict feasibility-census tasks: the solvers reproduce the golden
  product / golden amounts offline (PRODUCTCALC.md section 4);
- the 3 sentinel passing tasks: the same filters agree with what the agent
  correctly did (001 Gold, 007 EcoCard signup, 025 Business Platinum);
- the 3 KB gaps return kb_missing instead of a guess;
- adapter interception: helper calls are served locally and never become tau2
  ToolCalls, the result reaches the brain in the same turn, caps behave as
  "model gave up", and with the switch off the brain-visible surface is
  byte-identical (the shared kb-preserve off-stream fixture re-checks the
  full stream);
- an offline end-to-end pass with a scripted brain: helper call -> result ->
  domain action whose arguments equal the golden ones (2 selection + 2 amount
  tasks).

Regenerate goldens with:
    UPDATE_GOLDEN=1 python -m pytest tests/test_tau3_product_calc.py
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from tau2.data_model.message import UserMessage

from benchmarks.tau3bench import product_calc
from benchmarks.tau3bench.adapter import SwayBotHalfDuplexAgent

GOLDEN_DIR = Path(__file__).parent / "golden"
_DATA_DOCS = product_calc._DATA_DIR / "documents"

ENV = product_calc.PRODUCT_CALC_ENV_VAR
COMPARE = product_calc.COMPARE_TOOL
COMPUTE = product_calc.COMPUTE_TOOL

_DOMAIN_POLICY = (
    "You are a customer service agent for a fictional bank. "
    "Follow the domain policy exactly."
)


@pytest.fixture(autouse=True)
def _clear_counters():
    product_calc.PRODUCT_CALC_COUNTS.clear()
    product_calc.PRODUCT_CALC_LOG.clear()
    yield
    product_calc.PRODUCT_CALC_COUNTS.clear()
    product_calc.PRODUCT_CALC_LOG.clear()


@pytest.fixture
def need_snapshot():
    if not _DATA_DOCS.exists():
        pytest.skip(f"KB snapshot not available under {_DATA_DOCS}")
    return product_calc


class _ScriptedBrain:
    """Scripted brain: records every perception, returns queued actions."""

    def __init__(self, actions=None):
        self.actions = list(actions or [])
        self.perceptions = []

    def think(self, perception, available_tools, metadata=None, **_):
        self.perceptions.append(perception)
        if self.actions:
            return self.actions.pop(0)
        return {"name": "final_answer", "args": {"answer": "ok"}}


def _stub_tool(name):
    return SimpleNamespace(name=name, short_desc=f"stub {name}", params=None)


def _make_agent(brain=None, tools=()):
    agent = SwayBotHalfDuplexAgent(tools=list(tools), domain_policy=_DOMAIN_POLICY)
    if brain is not None:
        agent._brain = brain
    return agent


# ---------------------------------------------------------------------------
# Switch
# ---------------------------------------------------------------------------


def test_switch_default_off(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    assert product_calc.enabled() is False


def test_switch_off_tokens(monkeypatch):
    for token in ("", "off", "0", "false", " OFF "):
        monkeypatch.setenv(ENV, token)
        assert product_calc.enabled() is False, token


def test_switch_on_tokens(monkeypatch):
    for token in ("on", "1", "true", " TRUE "):
        monkeypatch.setenv(ENV, token)
        assert product_calc.enabled() is True, token


def test_switch_unknown_raises(monkeypatch):
    monkeypatch.setenv(ENV, "maybe")
    with pytest.raises(ValueError, match="unknown SWAYBOT_TAU3_PRODUCT_CALC"):
        product_calc.enabled()


# ---------------------------------------------------------------------------
# Table verification
# ---------------------------------------------------------------------------


def test_tables_verify_against_snapshot(need_snapshot):
    # verify_tables raises on the first value that no longer matches the KB
    # document it cites; a clean run means the compiled tables and the
    # snapshot agree.
    need_snapshot.verify_tables()
    assert need_snapshot._verified is True


# ---------------------------------------------------------------------------
# Strict feasibility-census tasks (PRODUCTCALC.md section 4): selection
# ---------------------------------------------------------------------------

STRICT_SELECTION = [
    ("task_002", {
        "kind": "credit_card", "max_effective_annual_fee": 100,
        "monthly_spend": 50000, "has_rho_bank_plus": False,
        "rank_by": "max_cash_back",
    }, "Platinum Rewards Card"),
    ("task_003", {
        "kind": "credit_card", "require_no_fx_fee": True,
        "require_purchase_protection": True, "min_credit_limit": 100000,
        "has_rho_bank_plus": True, "purchase_category": "travel",
        "rank_by": "min_fee_then_max_cash_back",
    }, "Silver Rewards Card"),
    ("task_024", {
        "kind": "business_credit_card", "purchase_amount": 40000,
        "purchase_category": "other",
    }, "Business Bronze Rewards Card"),
    ("task_075", {
        "kind": "checking_foreign_atm", "foreign_withdrawals_per_month": 6,
        "avg_foreign_withdrawal": 350, "months_abroad": 3,
    }, "Green Fee-Free Account"),
    ("task_098", {
        "kind": "referral", "referral_scope": "personal",
        "referral_objective": "combined_bonus", "referral_deposit": 600,
        "referral_person_age": 25, "referrer_tenure_days": 61,
        "referral_annual_counts": {"Green Fee-Free Account": 1,
                                   "Light Green Account": 1},
    }, "Blue Account"),
]


@pytest.mark.parametrize(
    "task,args,golden",
    STRICT_SELECTION
    + [
        ("task_101_personal", {
            "kind": "referral", "referral_scope": "personal",
            "referral_objective": "combined_bonus", "referral_deposit": 1200,
            "referral_person_age": 71, "referrer_tenure_days": 1265,
            "referral_annual_counts": {"Gold Years Account": 6},
        }, "Purple Account"),
        ("task_101_business", {
            "kind": "referral", "referral_scope": "business",
            "referral_objective": "combined_bonus", "referral_deposit": 18000,
            "referrer_tenure_days": 1265,
            "referral_annual_counts": {"Sky Blue Account": 7,
                                       "Lime Green Account": 2},
        }, "Sky Blue Account"),
    ],
)
def test_strict_selection_reproduces_golden(need_snapshot, task, args, golden):
    out = json.loads(product_calc.dispatch(COMPARE, args))
    winner = out.get("winner") or {}
    got = (winner.get("card_type") or winner.get("account_class")
           or winner.get("account_type"))
    assert got == golden, f"{task}: winner {got!r} != golden {golden!r}"


# DB-derived referral tasks 099/100 (World Blue / Hunter Green) mirror the
# same solver as 098/101 and are covered by the census; here the two hardest
# DB interactions (annual-cap miss, tenure miss) are pinned directly.


def test_referral_bonus_argmax_and_cap_accounting(need_snapshot):
    # task_099: Hunter Green has 9/10 COMPLETE this year (still eligible),
    # World Blue $300 referrer bonus beats it; the counts the model read from
    # get_referrals_by_user flow through unchanged.
    out = json.loads(product_calc.dispatch(COMPARE, {
        "kind": "referral", "referral_scope": "business",
        "referral_objective": "referrer_bonus", "referral_deposit": 30000,
        "referrer_tenure_days": 730,
        "referral_annual_counts": {"Hunter Green Account": 9,
                                   "Cobalt Blue Account": 3,
                                   "Navy Blue Account": 2},
    }))
    assert out["winner"]["account_type"] == "World Blue Account"
    hunter = next(r for r in out["ranking"]
                  if r["account_type"] == "Hunter Green Account")
    assert hunter["eligible"] and hunter["used_this_year"] == 9
    # the ranking lists blocked rows too (Beige $500 is deposit-blocked);
    # the winner is the best ELIGIBLE row
    assert out["winner"]["objective_bonus"] == 300
    assert all(not r["eligible"] for r in out["ranking"]
               if r["objective_bonus"] > out["winner"]["objective_bonus"])


def test_referral_annual_cap_blocks(need_snapshot):
    # task_101: Gold Years 6/6 COMPLETE this year -> capped for Vikram.
    out = json.loads(product_calc.dispatch(COMPARE, {
        "kind": "referral", "referral_scope": "personal",
        "referral_objective": "combined_bonus", "referral_deposit": 1200,
        "referral_person_age": 71, "referrer_tenure_days": 1265,
        "referral_annual_counts": {"Gold Years Account": 6},
    }))
    gold_years = next(r for r in out["ranking"]
                      if r["account_type"] == "Gold Years Account")
    assert not gold_years["eligible"]
    assert "annual cap reached (6/6" in gold_years["reason"]
    assert out["winner"]["account_type"] == "Purple Account"


def test_referral_tenure_excludes_90d_accounts(need_snapshot):
    # task_100: earliest account opened 09/10/2025 -> 65 days of tenure.
    out = json.loads(product_calc.dispatch(COMPARE, {
        "kind": "referral", "referral_scope": "business",
        "referral_objective": "referrer_bonus", "referral_deposit": 31000,
        "referrer_tenure_days": 65, "referral_annual_counts": {},
    }))
    assert out["winner"]["account_type"] == "Hunter Green Account"
    blocked = {r["account_type"]: r["reason"] for r in out["ranking"]
               if not r["eligible"]}
    assert "World Blue Account" in blocked
    assert "tenure 65d < required 90d" in blocked["World Blue Account"]
    assert "Lime Green Account" in blocked


# ---------------------------------------------------------------------------
# Strict tasks: amounts
# ---------------------------------------------------------------------------


def _apy_args(level, balance, cards, checking, interest, rel=False):
    return {
        "kind": "apy_shortfall", "savings_account_class": level,
        "balance": balance, "held_card_types": cards,
        "checking_account_classes": checking,
        "latest_monthly_interest_credit": interest,
        "include_relationship_bonus": rel,
    }


@pytest.mark.parametrize(
    "task,args,golden_apy,golden_amount",
    [
        ("task_093", _apy_args("Silver Account", 144000, [],
                               ["Green Account"], 480, rel=True), 4.275, "33.00"),
        ("task_094", _apy_args("Gold Account", 96000,
                               ["Platinum Rewards Card", "Gold Rewards Card",
                                "EcoCard"],
                               ["Green Account"], 408), 6.85, "140.00"),
        ("task_095", _apy_args("Gold Account", 96000,
                               ["Platinum Rewards Card", "Gold Rewards Card",
                                "EcoCard"],
                               ["Green Account", "Purple Account"], 450),
         6.85, "98.00"),
        ("task_097_silver", _apy_args("Silver Account", 100000,
                                      ["Silver Rewards Card", "EcoCard",
                                       "Bronze Rewards Card",
                                       "Crypto-Cash Back Card",
                                       "Diamond Elite Card"],
                                      ["Bluest Account", "Blue Account",
                                       "Light Green Account",
                                       "Evergreen Account"], 333.33),
         6.65, "220.84"),
    ],
)
def test_strict_apy_reproduces_golden(need_snapshot, task, args,
                                      golden_apy, golden_amount):
    # golden amounts are the task data's own values. task_097's silver account
    # used to be asserted as "220.83" — the helper's own output under
    # balance x (expected - actual) / 1200 — which hid a one-cent deviation
    # from golden (220.84) and failed the task in the full-run confirmation.
    out = json.loads(product_calc.dispatch(COMPUTE, args))
    assert out["expected_apy"] == golden_apy, task
    assert out["amount_difference_str"] == golden_amount, task
    assert out["tau2_params"]["credit_type"] == "interest_correction"


def test_apy_amount_rounds_the_expected_interest_before_subtracting(need_snapshot):
    """The credit is a rounded third: 100000 x 4% / 12 = 333.33.

    balance x (expected - actual) / 1200 gives 220.83 here; golden credits
    554.17 (the expected interest, to the cent) less 333.33 = 220.84.
    """
    out = json.loads(product_calc.dispatch(COMPUTE, _apy_args(
        "Silver Account", 100000,
        ["Silver Rewards Card", "EcoCard", "Bronze Rewards Card",
         "Crypto-Cash Back Card", "Diamond Elite Card"],
        ["Bluest Account", "Blue Account", "Light Green Account",
         "Evergreen Account"], 333.33)))
    assert out["expected_interest"] == 554.17
    assert out["amount_difference_str"] == "220.84"
    assert out["tau2_params"]["amount"] == 220.84


def test_task_097_four_accounts(need_snapshot):
    """task_097: each of the four savings accounts is solved individually."""
    cases = [
        (_apy_args("Platinum Account", 70000,
                   ["Silver Rewards Card", "EcoCard", "Bronze Rewards Card",
                    "Crypto-Cash Back Card", "Diamond Elite Card"],
                   ["Bluest Account", "Blue Account", "Light Green Account",
                    "Evergreen Account"], 379.17), 7.65, "67.08"),
        (_apy_args("Diamond Elite Account", 120000,
                   ["Silver Rewards Card", "EcoCard", "Bronze Rewards Card",
                    "Crypto-Cash Back Card", "Diamond Elite Card"],
                   ["Bluest Account", "Blue Account", "Light Green Account",
                    "Evergreen Account"], 750.0), 8.2, "70.00"),
        (_apy_args("Silver Plus Account", 18000,
                   ["Silver Rewards Card", "EcoCard", "Bronze Rewards Card",
                    "Crypto-Cash Back Card", "Diamond Elite Card"],
                   ["Bluest Account", "Blue Account", "Light Green Account",
                    "Evergreen Account"], 67.5), 5.3, "12.00"),
    ]
    for args, apy, amount in cases:
        out = json.loads(product_calc.dispatch(COMPUTE, args))
        assert out["expected_apy"] == apy
        assert out["amount_difference_str"] == amount


_BLUEST_072 = {
    "kind": "fee_refund", "account_class": "Bluest Account",
    "atm_fee_lines": [
        {"date": "11/02/2025", "description": "NON-RHO ATM FEE", "amount": -2.0},
        {"date": "11/05/2025", "description": "NON-RHO ATM FEE", "amount": -2.0},
        {"date": "11/08/2025",
         "description": "FOREIGN ATM FEE - 2% OF WITHDRAWAL (MIN $3.00)",
         "amount": -8.0},
        {"date": "11/10/2025", "description": "NON-RHO ATM FEE", "amount": -2.0},
        {"date": "11/12/2025", "description": "FOREIGN ATM FEE - TIER 2", "amount": -3.5},
        {"date": "11/14/2025", "description": "NON-RHO ATM FEE", "amount": -2.0},
        {"date": "11/18/2025", "description": "NON-RHO ATM FEE", "amount": -2.0},
        {"date": "11/20/2025", "description": "NON-RHO ATM FEE", "amount": -2.5},
    ],
    "fee_rebate_lines": [{"date": "11/02/2025", "amount": 2.0},
                         {"date": "11/05/2025", "amount": 2.0},
                         {"date": "11/10/2025", "amount": 2.0},
                         {"date": "11/18/2025", "amount": 2.0},
                         {"date": "11/20/2025", "amount": 2.0}],
    "atm_withdrawals": [],
}

_BLUE_073 = {
    "kind": "fee_refund", "account_class": "Blue Account",
    "atm_fee_lines": [
        {"date": "11/01/2025", "description": "NON-RHO ATM FEE - 1% (MAX $3.00)", "amount": -2.0},
        {"date": "11/03/2025", "description": "NON-RHO ATM FEE - 1% (MAX $3.00)", "amount": -1.5},
        {"date": "11/05/2025", "description": "NON-RHO ATM FEE - 1% (MAX $3.00)", "amount": -4.5},
        {"date": "11/07/2025", "description": "NON-RHO ATM FEE - 1% (MAX $3.00)", "amount": -1.0},
        {"date": "11/09/2025", "description": "FOREIGN ATM FEE - 3% (MIN $5.00)", "amount": -20.0},
        {"date": "11/11/2025", "description": "FOREIGN ATM FEE - 3% (MIN $5.00)", "amount": -7.5},
        {"date": "11/13/2025", "description": "NON-RHO ATM FEE - 1% (MAX $3.00)", "amount": -3.0},
        {"date": "11/15/2025", "description": "NON-RHO ATM FEE - 1% (MAX $3.00)", "amount": -1.75},
        {"date": "11/17/2025", "description": "FOREIGN ATM FEE - 3% (MIN $5.00)", "amount": -5.0},
        {"date": "11/19/2025", "description": "NON-RHO ATM FEE - 1% (MAX $3.00)", "amount": -2.25},
    ],
    "fee_rebate_lines": [],
    "atm_withdrawals": [
        {"date": "11/01/2025", "description": "ATM WITHDRAWAL - CHASE BANK", "amount": -200.0},
        {"date": "11/03/2025", "description": "ATM WITHDRAWAL - BANK OF AMERICA", "amount": -150.0},
        {"date": "11/05/2025", "description": "ATM WITHDRAWAL - WELLS FARGO", "amount": -300.0},
        {"date": "11/07/2025", "description": "ATM WITHDRAWAL - CITIBANK", "amount": -100.0},
        {"date": "11/09/2025", "description": "ATM WITHDRAWAL - SHINHAN BANK SEOUL KR", "amount": -500.0},
        {"date": "11/11/2025", "description": "ATM WITHDRAWAL - KB KOOKMIN BANK BUSAN KR", "amount": -250.0},
        {"date": "11/13/2025", "description": "ATM WITHDRAWAL - RHO-BANK #1234 LOS ANGELES CA", "amount": -400.0},
        {"date": "11/15/2025", "description": "ATM WITHDRAWAL - PNC BANK", "amount": -175.0},
        {"date": "11/17/2025", "description": "ATM WITHDRAWAL - HANA BANK INCHEON KR", "amount": -100.0},
        {"date": "11/19/2025", "description": "ATM WITHDRAWAL - US BANK", "amount": -225.0},
    ],
}

_LGREEN_072 = {
    "kind": "fee_refund", "account_class": "Light Green Account",
    "atm_fee_lines": [
        {"date": "11/05/2025", "description": "NON-RHO ATM FEE", "amount": -1.5},
        {"date": "11/11/2025",
         "description": "NON-RHO ATM FEE - AFTER FREE ALLOWANCE", "amount": -1.5},
        {"date": "11/13/2025", "description": "FOREIGN ATM FEE - TIER 3 (ABOVE $300)", "amount": -5.0},
        {"date": "11/15/2025", "description": "FOREIGN ATM FEE - 2% OF WITHDRAWAL (MIN $3.00)", "amount": -4.0},
        {"date": "11/17/2025", "description": "FOREIGN ATM FEE - TIER 3 (ABOVE $300)", "amount": -5.0},
        {"date": "11/19/2025", "description": "FOREIGN ATM FEE - TIER 1 (UP TO $100)", "amount": -2.0},
    ],
    "fee_rebate_lines": [],
    "atm_withdrawals": [
        {"date": "11/13/2025", "description": "ATM WITHDRAWAL - HSBC LONDON UK", "amount": -80.0},
        {"date": "11/15/2025", "description": "ATM WITHDRAWAL - SANTANDER MADRID ES", "amount": -200.0},
        {"date": "11/17/2025", "description": "ATM WITHDRAWAL - DEUTSCHE BANK BERLIN DE", "amount": -350.0},
        {"date": "11/19/2025", "description": "ATM WITHDRAWAL - BNP PARIBAS PARIS FR", "amount": -100.0},
    ],
}


@pytest.mark.parametrize(
    "task,args,golden",
    [
        ("task_072_bluest", _BLUEST_072, "14.00"),
        ("task_072_lightgreen", _LGREEN_072, "3.50"),
        ("task_073_blue", _BLUE_073, "9.50"),
    ],
)
def test_strict_fee_refund_reproduces_golden(need_snapshot, task, args, golden):
    out = json.loads(product_calc.dispatch(COMPUTE, args))
    assert out["total_refund_str"] == golden, task
    assert out["tau2_params"]["credit_type"] == "fee_refund"


def test_task_072_bluest_credit_params(need_snapshot):
    out = json.loads(product_calc.dispatch(COMPUTE, _BLUEST_072))
    assert out["tau2_params"] == {"credit_type": "fee_refund", "amount": 14.0}


# ---------------------------------------------------------------------------
# Sentinel passing tasks: the helper must not change correct answers
# ---------------------------------------------------------------------------


def test_sentinel_001_gold_rewards_card(need_snapshot):
    # task_001 passed with Gold: everyday purchases, no annual fee accepted
    # unless only option, Rho-Bank+ held (free via employer).
    out = json.loads(product_calc.dispatch(COMPARE, {
        "kind": "credit_card", "purchase_category": "everyday",
        "has_rho_bank_plus": True, "max_effective_annual_fee": 0,
        "rank_by": "max_cash_back",
    }))
    assert out["winner"]["card_type"] == "Gold Rewards Card"


def test_sentinel_007_ecocard_signup_surfaced(need_snapshot):
    # task_007 passed with EcoCard: the KB's only documented sign-up bonus.
    out = json.loads(product_calc.dispatch(COMPARE, {
        "kind": "credit_card", "purchase_category": "everyday",
        "has_rho_bank_plus": False,
    }))
    eco = next(r for r in out["ranking"] if r["card_type"] == "EcoCard")
    assert eco["signup"] and "2000 points" in eco["signup"]


def test_sentinel_025_business_platinum_media(need_snapshot):
    # task_025 passed with Business Platinum: $100k Apple Music charge codes
    # as media (4% documented) vs Silver's travel/software-only 10%.
    out = json.loads(product_calc.dispatch(COMPARE, {
        "kind": "business_credit_card", "purchase_amount": 100000,
        "purchase_category": "media",
    }))
    assert out["winner"]["card_type"] == "Business Platinum Rewards Card"


# ---------------------------------------------------------------------------
# The 3 KB gaps return kb_missing instead of a guess
# ---------------------------------------------------------------------------


def test_gap_green_foreign_schedule_not_guessed(need_snapshot):
    # task_073 green account: domestic flat $3.00 fees ARE computable (the
    # in-network charge, the duplicate and the cap are all documented), but
    # the FOREIGN schedule is KB gap #1 -> those lines come back unevaluated.
    fees = [
        {"date": "11/01/2025", "description": "NON-RHO ATM FEE", "amount": -3.0},
        {"date": "11/03/2025", "description": "NON-RHO ATM FEE", "amount": -3.0},
        {"date": "11/05/2025", "description": "NON-RHO ATM FEE", "amount": -3.0},
        {"date": "11/07/2025", "description": "NON-RHO ATM FEE", "amount": -3.0},
        {"date": "11/09/2025", "description": "FOREIGN ATM FEE - 3% (MIN $5.00)", "amount": -15.0},
        {"date": "11/11/2025", "description": "NON-RHO ATM FEE", "amount": -3.0},
        {"date": "11/13/2025", "description": "FOREIGN ATM FEE - 3% (MIN $5.00)", "amount": -6.0},
        {"date": "11/15/2025", "description": "NON-RHO ATM FEE", "amount": -3.0},
        {"date": "11/15/2025", "description": "NON-RHO ATM FEE", "amount": -3.0},
        {"date": "11/17/2025", "description": "FOREIGN ATM FEE - 3% (MIN $5.00)", "amount": -5.0},
        {"date": "11/19/2025", "description": "NON-RHO ATM FEE", "amount": -3.0},
    ]
    withdrawals = [
        {"date": "11/01/2025", "description": "ATM WITHDRAWAL - CHASE", "amount": -150.0},
        {"date": "11/03/2025", "description": "ATM WITHDRAWAL - BANK OF AMERICA", "amount": -200.0},
        {"date": "11/05/2025", "description": "ATM WITHDRAWAL - WELLS FARGO", "amount": -100.0},
        {"date": "11/07/2025", "description": "ATM WITHDRAWAL - RHO-BANK #5678 TORRANCE CA", "amount": -300.0},
        {"date": "11/09/2025", "description": "ATM WITHDRAWAL - WOORI BANK SEOUL KR", "amount": -400.0},
        {"date": "11/11/2025", "description": "ATM WITHDRAWAL - CITIBANK", "amount": -175.0},
        {"date": "11/13/2025", "description": "ATM WITHDRAWAL - NONGHYUP BANK DAEGU KR", "amount": -200.0},
        {"date": "11/15/2025", "description": "ATM WITHDRAWAL - PNC BANK", "amount": -250.0},
        {"date": "11/17/2025", "description": "ATM WITHDRAWAL - INDUSTRIAL BANK OF KOREA GWANGJU KR", "amount": -150.0},
        {"date": "11/19/2025", "description": "ATM WITHDRAWAL - US BANK", "amount": -125.0},
    ]
    out = json.loads(product_calc.dispatch(COMPUTE, {
        "kind": "fee_refund", "account_class": "Green Account",
        "atm_fee_lines": fees, "fee_rebate_lines": [],
        "atm_withdrawals": withdrawals,
    }))
    # documented parts: in-network charge ($3) + duplicate fee ($3); the
    # Woori foreign overcharge ($3 at 3%) is NOT computed - KB gap #1.
    assert out["total_refund_str"] == "6.00"
    assert any("foreign ATM fee schedule is not stated" in m
               for m in out["kb_missing"])
    missing_lines = [ln for ln in out["lines"] if ln.get("correct") is None]
    assert missing_lines and missing_lines[0]["note"].startswith("kb_missing")


def test_gap_business_platinum_base_rate_missing(need_snapshot):
    out = json.loads(product_calc.dispatch(COMPARE, {
        "kind": "business_credit_card", "purchase_amount": 40000,
        "purchase_category": "other",
    }))
    plat = next(r for r in out["ranking"]
                if r["card_type"] == "Business Platinum Rewards Card")
    assert plat["base_rate_missing"] is True
    assert "not stated" in plat["rate_note"]


def test_gap_relationship_bonus_off_by_default(need_snapshot):
    base = _apy_args("Silver Account", 144000, [], ["Green Account"], 480)
    off = json.loads(product_calc.dispatch(COMPUTE, base))
    assert off["expected_apy"] == 4.25
    assert off["relationship_bonus_apy"] == 0.0
    on = json.loads(product_calc.dispatch(COMPUTE, {**base,
                                                    "include_relationship_bonus": True}))
    assert on["expected_apy"] == 4.275
    assert on["amount_difference_str"] == "33.00"
    assert "does not specify" in on["relationship_note"]


# ---------------------------------------------------------------------------
# Adapter interception
# ---------------------------------------------------------------------------


def _helper_action(args):
    return {"name": COMPARE, "args": args}


def test_helper_tools_absent_from_tau2_registry(monkeypatch):
    monkeypatch.setenv(ENV, "on")
    agent = _make_agent(tools=(_stub_tool("KB_search_bm25"),))
    assert COMPARE not in agent._registry.names()
    assert COMPUTE not in agent._registry.names()


def test_interception_serves_locally_and_reprompts(monkeypatch):
    monkeypatch.setenv(ENV, "on")
    brain = _ScriptedBrain(actions=[
        _helper_action({"kind": "referral", "referral_scope": "personal",
                        "referral_objective": "combined_bonus",
                        "referral_deposit": 600, "referral_person_age": 25,
                        "referrer_tenure_days": 61,
                        "referral_annual_counts": {"Green Fee-Free Account": 1}}),
        {"name": "submit_referral",
         "args": {"user_id": "pj94k7x3m2", "account_type": "Blue Account"}},
    ])
    agent = _make_agent(brain=brain, tools=(_stub_tool("submit_referral"),))
    state = agent.get_init_state()
    msg, state = agent.generate_next_message(
        UserMessage(role="user",
                    content="Which account should my roommate open?"), state
    )
    # the tau2-facing answer is the DOMAIN action, never the helper call
    assert msg.tool_calls and msg.tool_calls[0].name == "submit_referral"
    assert msg.tool_calls[0].arguments["account_type"] == "Blue Account"
    # the helper result reached the brain within the same turn
    second = brain.perceptions[1]
    tool_msgs = [m for m in second["messages"] if m.get("role") == "tool"]
    assert tool_msgs and "Blue Account" in tool_msgs[-1]["content"]
    assert COMPARE in json.dumps(second["tool_descriptions"])
    assert "optional local calculators" in brain.perceptions[0]["behavior_guidance"]
    # counters: state + process table
    assert state.product_calc_calls == 1
    assert state.product_calc_by_tool == {COMPARE: 1}
    taken = product_calc.take_product_calc_counts("<unknown>")
    assert taken == {COMPARE: 1}
    assert product_calc.take_product_calc_counts("<unknown>") == {}
    # the transcript-level record: what was asked, what was answered
    log = product_calc.take_product_calc_log("<unknown>")
    assert len(log) == 1 and log[0]["tool"] == COMPARE and log[0]["step"] == 1
    assert log[0]["args"]["referral_deposit"] == 600
    assert "Blue Account" in log[0]["result"]
    assert product_calc.take_product_calc_log("<unknown>") == []


def test_helper_call_log_is_bounded_and_keyed_by_task():
    product_calc.record_calc_event("task_x", COMPARE, args={"kind": "credit_card"},
                                   result="r")
    product_calc.record_calc_event("task_y", COMPUTE)
    assert [e["tool"] for e in product_calc.take_product_calc_log("task_x")] == [COMPARE]
    assert product_calc.take_product_calc_log("task_x") == []
    y = product_calc.take_product_calc_log("task_y")
    assert y == [{"tool": COMPUTE, "args": None, "result": None}]
    for _ in range(product_calc.MAX_LOG_ENTRIES + 5):
        product_calc.record_calc_event("task_z", COMPARE)
    assert len(product_calc.take_product_calc_log("task_z")) == product_calc.MAX_LOG_ENTRIES
    # the cap on the log does not cap the counts
    assert product_calc.take_product_calc_counts("task_z") == {
        COMPARE: product_calc.MAX_LOG_ENTRIES + 5}


def test_helper_call_never_returns_as_tau2_toolcall(monkeypatch):
    monkeypatch.setenv(ENV, "on")
    brain = _ScriptedBrain(actions=[_helper_action({"kind": "referral"})])
    agent = _make_agent(brain=brain)
    state = agent.get_init_state()
    msg, state = agent.generate_next_message(
        UserMessage(role="user", content="hi"), state
    )
    names = [tc.name for tc in (msg.tool_calls or [])]
    assert COMPARE not in names
    # the invalid payload still counts as a call; dispatch returned an error
    # payload (never raised) and the brain was re-prompted with it
    assert state.product_calc_calls == 1
    tool_texts = [m.get("content") for m in brain.perceptions[1]["messages"]
                  if m.get("role") == "tool"]
    assert any("referral_scope must be" in (t or "") for t in tool_texts)


def test_per_turn_cap_treats_as_give_up(monkeypatch):
    monkeypatch.setenv(ENV, "on")
    # always-helper brain: the per-turn cap stops the loop; the un-executed
    # helper call falls through to the unknown-tool branch (plain text).
    brain = _ScriptedBrain(actions=[_helper_action({"kind": "credit_card"})] * 10)
    agent = _make_agent(brain=brain)
    state = agent.get_init_state()
    msg, state = agent.generate_next_message(
        UserMessage(role="user", content="pick a card"), state
    )
    assert not msg.tool_calls
    assert msg.content and COMPARE in msg.content  # unknown-tool error text
    assert state.product_calc_calls == product_calc.MAX_CALLS_PER_TURN


def test_episode_cap_treats_as_give_up(monkeypatch):
    monkeypatch.setenv(ENV, "on")
    brain = _ScriptedBrain(actions=[_helper_action({"kind": "credit_card"})])
    agent = _make_agent(brain=brain)
    state = agent.get_init_state()
    state.product_calc_calls = product_calc.MAX_CALLS_PER_EPISODE
    msg, _ = agent.generate_next_message(
        UserMessage(role="user", content="pick a card"), state
    )
    assert not msg.tool_calls
    assert state.product_calc_calls == product_calc.MAX_CALLS_PER_EPISODE


def test_switch_off_keeps_brain_surface_identical(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    brain_off = _ScriptedBrain()
    agent_off = _make_agent(brain=brain_off,
                            tools=(_stub_tool("KB_search_bm25"),))
    state = agent_off.get_init_state()
    agent_off.generate_next_message(
        UserMessage(role="user", content="hello"), state)
    monkeypatch.setenv(ENV, "off")
    brain_off2 = _ScriptedBrain()
    agent_off2 = _make_agent(brain=brain_off2,
                             tools=(_stub_tool("KB_search_bm25"),))
    state2 = agent_off2.get_init_state()
    agent_off2.generate_next_message(
        UserMessage(role="user", content="hello"), state2)
    keys = ("task", "step", "max_steps", "messages", "tool_descriptions",
            "available_tools", "behavior_guidance")
    p1 = [{k: p.get(k) for k in keys} for p in brain_off.perceptions]
    p2 = [{k: p.get(k) for k in keys} for p in brain_off2.perceptions]
    assert p1 == p2
    blob = json.dumps(p1)
    assert COMPARE not in blob and COMPUTE not in blob


def test_switch_on_changes_only_the_helper_bits(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    brain_off = _ScriptedBrain()
    agent_off = _make_agent(brain=brain_off, tools=())
    state = agent_off.get_init_state()
    agent_off.generate_next_message(UserMessage(role="user", content="x"), state)
    monkeypatch.setenv(ENV, "on")
    brain_on = _ScriptedBrain()
    agent_on = _make_agent(brain=brain_on, tools=())
    state = agent_on.get_init_state()
    agent_on.generate_next_message(UserMessage(role="user", content="x"), state)
    p_off = brain_off.perceptions[0]
    p_on = brain_on.perceptions[0]
    names_on = [t["name"] for t in p_on["tool_descriptions"]
                if isinstance(t, dict) and "name" in t]
    assert set(p_off["available_tools"]) | set(product_calc.HELPER_TOOLS) == \
        set(names_on)
    assert "optional local calculators" in p_on["behavior_guidance"]
    assert "optional local calculators" not in (p_off["behavior_guidance"] or "")
    # messages other than the guidance/schema additions are identical
    assert p_off["messages"] == p_on["messages"]


def _snapshot(name: str, content: str) -> None:
    golden = GOLDEN_DIR / f"{name}.txt"
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_DIR.mkdir(exist_ok=True)
        golden.write_text(content, encoding="utf-8")
    assert golden.exists(), (
        f"missing golden {golden.name}; run UPDATE_GOLDEN=1 pytest "
        "tests/test_tau3_product_calc.py to create it, then review the diff"
    )
    assert content == golden.read_text(encoding="utf-8"), (
        f"tau3 product-calc text '{name}' drifted from golden {golden.name}; "
        "if the change is intentional, regenerate goldens and record the "
        "rationale in the commit message"
    )


def test_guidance_on_state_snapshot(monkeypatch):
    from benchmarks.tau3bench.adapter import _prompt_text

    _snapshot("tau3-productcalc-guidance-on",
              _prompt_text("product_calc_tools"))


def test_unknown_switch_raises_at_generate(monkeypatch):
    monkeypatch.setenv(ENV, "banana")
    agent = _make_agent(brain=_ScriptedBrain())
    state = agent.get_init_state()
    with pytest.raises(ValueError, match="unknown SWAYBOT_TAU3_PRODUCT_CALC"):
        agent.generate_next_message(UserMessage(role="user", content="x"),
                                    state)


# ---------------------------------------------------------------------------
# Offline end-to-end: helper -> result -> golden domain action
# ---------------------------------------------------------------------------


def _run_two_step(monkeypatch, first, second, user_text, domain_tools=()):
    monkeypatch.setenv(ENV, "on")
    brain = _ScriptedBrain(actions=[first, second])
    agent = _make_agent(brain=brain, tools=tuple(_stub_tool(t) for t in domain_tools))
    state = agent.get_init_state()
    msg, state = agent.generate_next_message(
        UserMessage(role="user", content=user_text), state
    )
    return msg, state, brain


def test_e2e_selection_003_apply_silver(monkeypatch):
    """task_003 golden: apply_for_credit_card card_type Silver Rewards Card."""
    msg, state, brain = _run_two_step(
        monkeypatch,
        _helper_action({
            "kind": "credit_card", "require_no_fx_fee": True,
            "require_purchase_protection": True, "min_credit_limit": 100000,
            "has_rho_bank_plus": True, "purchase_category": "travel",
            "rank_by": "min_fee_then_max_cash_back",
        }),
        {"name": "apply_for_credit_card",
         "args": {"card_type": "Silver Rewards Card",
                  "customer_name": "Catherine Wells",
                  "annual_income": 180000, "rho_bank_subscription": True}},
        "I need a card with no foreign transaction fees.",
        domain_tools=("apply_for_credit_card",),
    )
    assert msg.tool_calls and msg.tool_calls[0].name == "apply_for_credit_card"
    golden = json.loads(json.dumps(msg.tool_calls[0].arguments))
    assert golden == {"card_type": "Silver Rewards Card",
                      "customer_name": "Catherine Wells",
                      "annual_income": 180000,
                      "rho_bank_subscription": True}
    tool_texts = [m.get("content") for m in brain.perceptions[1]["messages"]
                  if m.get("role") == "tool"]
    assert any('"Silver Rewards Card"' in (t or "") for t in tool_texts)


def test_e2e_selection_098_submit_blue_referral(monkeypatch):
    """task_098 golden: submit_referral account_type Blue Account."""
    msg, state, brain = _run_two_step(
        monkeypatch,
        _helper_action({
            "kind": "referral", "referral_scope": "personal",
            "referral_objective": "combined_bonus", "referral_deposit": 600,
            "referral_person_age": 25, "referrer_tenure_days": 61,
            "referral_annual_counts": {"Green Fee-Free Account": 1,
                                       "Light Green Account": 1},
        }),
        {"name": "submit_referral",
         "args": {"user_id": "pj94k7x3m2", "account_type": "Blue Account"}},
        "Which account gets us the best combined referral bonus?",
        domain_tools=("submit_referral",),
    )
    assert msg.tool_calls[0].name == "submit_referral"
    assert msg.tool_calls[0].arguments == {
        "user_id": "pj94k7x3m2", "account_type": "Blue Account"}
    assert state.product_calc_by_tool == {COMPARE: 1}


def test_e2e_amount_095_credit_98(monkeypatch):
    """task_095 golden: apply_savings_account_credit amount 98.00."""
    msg, state, brain = _run_two_step(
        monkeypatch,
        {"name": COMPUTE, "args": {
            "kind": "apy_shortfall", "savings_account_class": "Gold Account",
            "balance": 96000,
            "held_card_types": ["Platinum Rewards Card", "Gold Rewards Card",
                                "EcoCard"],
            "checking_account_classes": ["Green Account", "Purple Account"],
            "latest_monthly_interest_credit": 450}},
        {"name": "apply_savings_account_credit",
         "args": {"account_id": "sav_lm83h7k2p5_gold", "amount": 98.0,
                  "credit_type": "interest_correction"}},
        "My savings interest looks wrong.",
        domain_tools=("apply_savings_account_credit",),
    )
    assert msg.tool_calls[0].name == "apply_savings_account_credit"
    assert msg.tool_calls[0].arguments == {
        "account_id": "sav_lm83h7k2p5_gold", "amount": 98.0,
        "credit_type": "interest_correction"}
    tool_texts = [m.get("content") for m in brain.perceptions[1]["messages"]
                  if m.get("role") == "tool"]
    assert any('"amount_difference_str": "98.00"' in (t or "")
               for t in tool_texts)


def test_e2e_amount_072_refund_14(monkeypatch):
    """task_072 golden: apply_checking_account_credit 14.00 (Bluest)."""
    msg, state, brain = _run_two_step(
        monkeypatch,
        {"name": COMPUTE, "args": _BLUEST_072},
        {"name": "apply_checking_account_credit",
         "args": {"account_id": "chk_lj82d4f1a9", "amount": 14.0,
                  "credit_type": "fee_refund"}},
        "Some ATM fees on my Bluest account look wrong.",
        domain_tools=("apply_checking_account_credit",),
    )
    assert msg.tool_calls[0].name == "apply_checking_account_credit"
    assert msg.tool_calls[0].arguments == {
        "account_id": "chk_lj82d4f1a9", "amount": 14.0,
        "credit_type": "fee_refund"}
    assert state.product_calc_by_tool == {COMPUTE: 1}


def test_dispatch_never_raises(monkeypatch):
    monkeypatch.setenv(ENV, "on")
    for name, args in [
        (COMPARE, {"kind": "nonsense"}),
        (COMPUTE, {"kind": "apy_shortfall", "savings_account_class": "Nope"}),
        (COMPUTE, {"kind": "fee_refund", "account_class": "Nope"}),
        (COMPARE, {}), ("no_such_tool", {}),
    ]:
        out = json.loads(product_calc.dispatch(name, args))
        assert out.get("status") == "error", (name, args)
        assert out.get("error")
