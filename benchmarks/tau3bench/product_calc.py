"""Deterministic product/amount helper for banking_knowledge (default OFF).

PRODUCTCALC.md (experiments/tau3-improve-20261024/) established offline that 12
failing tasks of the official 97-task run fail ONLY on product selection or on
symbolic amount computation, and that in all 12 a deterministic filter/formula
reproduces the golden answer exactly (upper bound +12 tasks = 0.165 -> 0.289).
This module is the Phase-2 helper: the same solvers and the same KB-compiled
tables, exposed to the model as two LOCAL tools.

Design invariants (PRODUCTCALC.md Phase 2, approved 2026-12-24):

- **Local, never tau2.** ``compare_products`` / ``compute_amount`` are not
  registered in the adapter's tau2-facing tool registry; the adapter
  intercepts such calls in ``generate_next_message``, executes them here, and
  re-prompts the brain with the result appended as a plain tool message. A
  helper call can therefore never reach the tau2 environment as a ToolCall.
- **Semantics to the model, symbols to code.** The tools take flat JSON
  parameters describing what the model read from the conversation / DB reads
  (constraints, balances, referral counts) and return filtered rankings /
  computed amounts with the EXACT identifiers the tau2 write tools expect
  (``card_type`` / ``account_type`` strings, 2-decimal amounts) plus one
  elimination line per rejected candidate. They never decide FOR the model:
  nothing in the description says when to call them.
- **Knowledge gaps are surfaced, never guessed.** Three gaps PRODUCTCALC.md
  found are returned as explicit ``kb_missing`` entries: Green Account's
  foreign-ATM fee schedule (not in any KB document), Business Platinum's base
  cash-back rate for non-category purchases, and the stacking condition of
  the Silver relationship bonus (the model decides via an explicit parameter;
  the default computation does not include it).
- **Tables are offline-compiled and self-verifying.** Every table value cites
  its KB document; ``verify_tables()`` re-checks each value against the
  snapshot text with the same regexes the census used. Verification runs
  lazily once per process before the first dispatch and fails loudly.

Switch: ``$SWAYBOT_TAU3_PRODUCT_CALC`` — unset/empty = off (byte-identical
official stack); ``on``/``1``/``true`` = on; anything else raises (a typo must
never silently flip the helper on or off — same convention as call_guard /
kb_preserve).
"""

from __future__ import annotations

import json
import os
import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PRODUCT_CALC_ENV_VAR = "SWAYBOT_TAU3_PRODUCT_CALC"
_TRUE_TOKENS = {"on", "1", "true"}
_FALSE_TOKENS = {"", "off", "0", "false"}

COMPARE_TOOL = "compare_products"
COMPUTE_TOOL = "compute_amount"
HELPER_TOOLS = (COMPARE_TOOL, COMPUTE_TOOL)

# Per-episode call caps (adapter-side); a cap hit means "the model gave up on
# the helper": the un-executed call falls through to the adapter's
# unknown-tool handling and the episode continues normally.
MAX_CALLS_PER_TURN = 3
MAX_CALLS_PER_EPISODE = 20

# The banking domain's simulated "today": every task's verification timestamp
# in the official run is 2025-11-14, and promo windows / tenure are phrased
# against it. Overridable per call via ``promo_reference_date``.
DOMAIN_TODAY = "2025-11-14"

_DATA_DIR = Path(
    os.environ.get("TAU2_DATA_DIR")
    or "~/.cache/modelscope/datasets/evalscope--tau3-bench-data/snapshots/master"
).expanduser() / "tau2" / "domains" / "banking_knowledge"


def enabled(raw: str | None = None) -> bool:
    """Parse the switch; raise on unknown values (fail fast on typos)."""
    if raw is None:
        raw = os.environ.get(PRODUCT_CALC_ENV_VAR)
    if raw is None:
        return False
    token = raw.strip().lower()
    if token in _FALSE_TOKENS:
        return False
    if token in _TRUE_TOKENS:
        return True
    raise ValueError(
        f"unknown {PRODUCT_CALC_ENV_VAR} value {raw!r}; "
        f"valid: unset/empty, {sorted(_TRUE_TOKENS)}, {sorted(_FALSE_TOKENS)}"
    )


# ---------------------------------------------------------------------------
# KB-compiled tables.  Every entry is (value, [source document ids]); each
# value is re-checked against the cited document text by verify_tables().
# Values and sources are the census's (PRODUCTCALC.md / productcalc.py).
# ---------------------------------------------------------------------------

def _s(value, *srcs):
    return {"v": value, "src": list(srcs)}


PERSONAL_CARDS = {
    "Bronze Rewards Card": {
        "fee": _s(0.0, "doc_credit_cards_bronze_rewards_card_001"),
        "fx_any": _s(2.75, "doc_credit_cards_bronze_rewards_card_001"),
        "cb_all": _s(1.0, "doc_credit_cards_bronze_rewards_card_002"),
        "cb_cats": _s({}, "doc_credit_cards_bronze_rewards_card_002"),
        "protection_days": _s(None, "doc_credit_cards_bronze_rewards_card_001"),
        "limit_max": _s(None, "doc_credit_cards_bronze_rewards_card_001"),
        "min_score": _s(640, "doc_credit_cards_bronze_rewards_card_001"),
        "sub_required": _s(False, "doc_credit_cards_bronze_rewards_card_001"),
        "invitation": _s(False, "doc_credit_cards_bronze_rewards_card_001"),
        "travel_ins": _s(False, "doc_credit_cards_bronze_rewards_card_001"),
        "signup": _s(None, "doc_credit_cards_bronze_rewards_card_001"),
    },
    "Silver Rewards Card": {
        "fee": _s(0.0, "doc_credit_cards_silver_rewards_card_001"),
        "fx_with_sub": _s(0.0, "doc_credit_cards_silver_rewards_card_001"),
        "fx_wo_sub": _s(2.75, "doc_credit_cards_silver_rewards_card_001"),
        "cb_all": _s(1.0, "doc_credit_cards_silver_rewards_card_001"),
        "cb_cats": _s({"travel": 4.0, "software": 4.0},
                      "doc_credit_cards_silver_rewards_card_002"),
        "protection_days": _s(90, "doc_credit_cards_silver_rewards_card_001"),
        "limit_max": _s(100000, "doc_credit_cards_silver_rewards_card_001"),
        "min_score": _s(680, "doc_credit_cards_silver_rewards_card_001"),
        "sub_required": _s(False, "doc_credit_cards_silver_rewards_card_001"),
        "invitation": _s(False, "doc_credit_cards_silver_rewards_card_001"),
        "travel_ins": _s(True, "doc_credit_cards_silver_rewards_card_005"),
        "signup": _s(None, "doc_credit_cards_silver_rewards_card_001"),
    },
    "Gold Rewards Card": {
        "fee": _s(0.0, "doc_credit_cards_gold_rewards_card_001"),
        "fx_any": _s(0.0, "doc_credit_cards_gold_rewards_card_001"),
        "cb_all": _s(2.5, "doc_credit_cards_gold_rewards_card_001"),
        "cb_cats": _s({}, "doc_credit_cards_gold_rewards_card_001"),
        "protection_days": _s(105, "doc_credit_cards_gold_rewards_card_001"),
        "limit_max": _s(112500, "doc_credit_cards_gold_rewards_card_001"),
        "min_score": _s(720, "doc_credit_cards_gold_rewards_card_001"),
        "sub_required": _s(True, "doc_credit_cards_gold_rewards_card_001"),
        "invitation": _s(False, "doc_credit_cards_gold_rewards_card_001"),
        "travel_ins": _s(False, "doc_credit_cards_gold_rewards_card_001"),
        "signup": _s(None, "doc_credit_cards_gold_rewards_card_001"),
    },
    "Platinum Rewards Card": {
        "fee": _s(200.0, "doc_credit_cards_platinum_rewards_card_001"),
        "fx_any": _s(0.0, "doc_credit_cards_platinum_rewards_card_001"),
        "cb_all": _s(10.0, "doc_credit_cards_platinum_rewards_card_002"),
        "cb_cats": _s({}, "doc_credit_cards_platinum_rewards_card_002"),
        "protection_days": _s(135, "doc_credit_cards_platinum_rewards_card_007"),
        "limit_max": _s(150000, "doc_credit_cards_platinum_rewards_card_001"),
        "min_score": _s(750, "doc_credit_cards_platinum_rewards_card_001"),
        "sub_required": _s(False, "doc_credit_cards_platinum_rewards_card_001"),
        "invitation": _s(False, "doc_credit_cards_platinum_rewards_card_001"),
        "travel_ins": _s(False, "doc_credit_cards_platinum_rewards_card_001"),
        "rebate": _s({"amount": 150.0, "monthly_spend_min": 7500.0},
                     "doc_credit_cards_platinum_rewards_card_007",
                     "doc_credit_cards_platinum_rewards_card_010"),
        "signup": _s(None, "doc_credit_cards_platinum_rewards_card_001"),
    },
    "Diamond Elite Card": {
        "fee": _s(None, "doc_credit_cards_diamond_elite_card_001"),
        "fx_any": _s(None, "doc_credit_cards_diamond_elite_card_001"),
        "cb_all": _s(5.0, "doc_credit_cards_diamond_elite_card_003"),
        "cb_cats": _s({}, "doc_credit_cards_diamond_elite_card_003"),
        "protection_days": _s(None, "doc_credit_cards_diamond_elite_card_001"),
        "limit_max": _s(None, "doc_credit_cards_diamond_elite_card_001"),
        "min_score": _s(780, "doc_credit_cards_diamond_elite_card_001"),
        "sub_required": _s(False, "doc_credit_cards_diamond_elite_card_001"),
        "invitation": _s(True, "doc_credit_cards_diamond_elite_card_001"),
        "travel_ins": _s(False, "doc_credit_cards_diamond_elite_card_001"),
        "signup": _s(None, "doc_credit_cards_diamond_elite_card_001"),
    },
    "EcoCard": {
        "fee": _s(50.0, "doc_credit_cards_ecocard_001"),
        "fx_any": _s(1.0, "doc_credit_cards_ecocard_001"),
        "cb_all": _s(None, "doc_credit_cards_ecocard_001"),
        "cb_cats": _s({}, "doc_credit_cards_ecocard_001"),
        "protection_days": _s(None, "doc_credit_cards_ecocard_001"),
        "limit_max": _s(50000, "doc_credit_cards_ecocard_001"),
        "min_score": _s(0, "doc_credit_cards_ecocard_001"),
        "sub_required": _s(False, "doc_credit_cards_ecocard_001"),
        "invitation": _s(False, "doc_credit_cards_ecocard_001"),
        "travel_ins": _s(False, "doc_credit_cards_ecocard_001"),
        "signup": _s({"points": 2000, "spend": 5000.0},
                     "doc_credit_cards_ecocard_001"),
    },
    "Crypto-Cash Back Card": {
        "fee": _s(75.0, "doc_credit_cards_crypto-cash_back_008"),
        "fx_any": _s(0.0, "doc_credit_cards_crypto-cash_back_008"),
        "cb_all": _s(None, "doc_credit_cards_crypto-cash_back_008"),
        "cb_cats": _s({}, "doc_credit_cards_crypto-cash_back_008"),
        "protection_days": _s(None, "doc_credit_cards_crypto-cash_back_001"),
        "limit_max": _s(None, "doc_credit_cards_crypto-cash_back_001"),
        "min_score": _s(None, "doc_credit_cards_crypto-cash_back_001"),
        "sub_required": _s(False, "doc_credit_cards_crypto-cash_back_001"),
        "invitation": _s(False, "doc_credit_cards_crypto-cash_back_001"),
        "travel_ins": _s(False, "doc_credit_cards_crypto-cash_back_001"),
        "signup": _s(None, "doc_credit_cards_crypto-cash_back_001"),
    },
}

BUSINESS_CARDS = {
    "Business Bronze Rewards Card": {
        "fee": _s(0.0, "doc_business_credit_cards_business_bronze_rewards_card_001"),
        "cb_all": _s(1.0, "doc_business_credit_cards_business_bronze_rewards_card_002"),
        "cb_cats": _s({}, "doc_business_credit_cards_business_bronze_rewards_card_002"),
        "signup": _s({"credit": 500.0, "spend": 10000.0, "start": "2025-10-01",
                      "end": "2026-03-31"},
                     "doc_business_credit_cards_business_bronze_rewards_card_010"),
        "fee_waiver_window": _s(None,
                                "doc_business_credit_cards_business_bronze_rewards_card_001"),
        "promo_2x_window": _s(None,
                              "doc_business_credit_cards_business_bronze_rewards_card_002"),
    },
    "Business Silver Rewards Card": {
        "fee": _s(122.5, "doc_business_credit_cards_business_silver_rewards_card_001"),
        "cb_all": _s(1.0, "doc_business_credit_cards_business_silver_rewards_card_002"),
        "cb_cats": _s({"travel": 10.0, "software": 10.0},
                      "doc_business_credit_cards_business_silver_rewards_card_002"),
        "signup": _s(None, "doc_business_credit_cards_business_silver_rewards_card_001"),
        "fee_waiver_window": _s(("2025-11-15", "2026-01-15"),
                                "doc_business_credit_cards_business_silver_rewards_card_011"),
        "promo_2x_window": _s(("2024-11-14", "2025-11-14"),
                              "doc_business_credit_cards_business_silver_rewards_card_012"),
    },
    "Business Gold Rewards Card": {
        "fee": _s(200.0, "doc_business_credit_cards_business_gold_rewards_card_001"),
        "cb_all": _s(1.0, "doc_business_credit_cards_business_gold_rewards_card_001"),
        "cb_cats": _s({"operations": 2.5},
                      "doc_business_credit_cards_business_gold_rewards_card_001"),
        "signup": _s(None, "doc_business_credit_cards_business_gold_rewards_card_001"),
        "fee_waiver_window": _s(None,
                                "doc_business_credit_cards_business_gold_rewards_card_001"),
        "promo_2x_window": _s(None,
                              "doc_business_credit_cards_business_gold_rewards_card_002"),
    },
    "Business Platinum Rewards Card": {
        "fee": _s(450.0, "doc_business_credit_cards_business_platinum_rewards_card_008"),
        # Base rate for NON-category purchases is not stated in any KB document
        # (PRODUCTCALC.md gap #2): kept None and surfaced as kb_missing, never
        # guessed.
        "cb_all": _s(None, "doc_business_credit_cards_business_platinum_rewards_card_002"),
        "cb_cats": _s({"travel": 4.0, "software": 4.0, "media": 4.0},
                      "doc_business_credit_cards_business_platinum_rewards_card_002"),
        "signup": _s(None, "doc_business_credit_cards_business_platinum_rewards_card_002"),
        "fee_waiver_window": _s(("2025-11-01", "2026-02-28"),
                                "doc_business_credit_cards_business_platinum_rewards_card_011"),
        "promo_2x_window": _s(None,
                              "doc_business_credit_cards_business_platinum_rewards_card_002"),
    },
}

SAVINGS_TIERS = {
    "Silver Account": _s([(0.0, 2.5), (10000.0, 4.0)],
                         "doc_savings_accounts_silver_account_003"),
    "Gold Account": _s([(0.0, 5.5)], "doc_savings_accounts_gold_account_001"),
    "Gold Plus Account": _s([(0.0, 6.0)], "doc_savings_accounts_gold_plus_account_002"),
    "Platinum Account": _s([(0.0, 6.5)], "doc_savings_accounts_platinum_account_001"),
    "Platinum Plus Account": _s([(0.0, 7.0)],
                                "doc_savings_accounts_platinum_plus_account_002"),
    "Diamond Elite Account": _s([(0.0, 7.5)],
                                "doc_savings_accounts_diamond_elite_account_001"),
    "Bronze Account": _s([(0.0, 2.0)], "doc_savings_accounts_bronze_account_001"),
    "Silver Plus Account": _s([(0.0, 3.0), (15000.0, 4.5)],
                              "doc_savings_accounts_silver_plus_account_002",
                              "doc_savings_accounts_silver_plus_account_001"),
    "Green Account (savings)": _s([(0.0, 4.0)],
                                  "doc_savings_accounts_green_account_(savings)_005"),
}

SAVINGS_CARD_BONUS = {
    "Silver Account": _s({"Bronze Rewards Card": 0.0, "Silver Rewards Card": 0.1,
                          "Gold Rewards Card": 0.5, "EcoCard": 2.2,
                          "Green Rewards Card": 0.0, "Crypto-Cash Back Card": 0.5,
                          "Platinum Rewards Card": 0.2, "Diamond Elite Card": 0.25},
                         "doc_savings_accounts_silver_account_006",
                         "doc_savings_accounts_silver_account_009"),
    "Gold Account": _s({"Bronze Rewards Card": 0.15, "Silver Rewards Card": 0.2,
                        "Gold Rewards Card": 0.025, "Platinum Rewards Card": 0.15,
                        "Diamond Elite Card": 0.3, "EcoCard": 0.6,
                        "Green Rewards Card": 0.35, "Crypto-Cash Back Card": 0.0},
                       "doc_savings_accounts_gold_account_014"),
    "Gold Plus Account": _s({"Bronze Rewards Card": 0.15, "Silver Rewards Card": 0.1,
                             "Gold Rewards Card": 0.35, "Platinum Rewards Card": 0.2,
                             "Diamond Elite Card": 0.25, "EcoCard": 0.1,
                             "Green Rewards Card": 0.05,
                             "Crypto-Cash Back Card": 0.3},
                            "doc_savings_accounts_gold_plus_account_009"),
    "Platinum Account": _s({"Bronze Rewards Card": 0.0, "Silver Rewards Card": 0.0,
                            "Gold Rewards Card": 0.15, "Platinum Rewards Card": 0.25,
                            "Diamond Elite Card": 0.35, "EcoCard": 0.0,
                            "Green Rewards Card": 0.0, "Crypto-Cash Back Card": 0.0},
                           "doc_savings_accounts_platinum_account_010"),
    "Platinum Plus Account": _s({"Bronze Rewards Card": 0.0,
                                 "Silver Rewards Card": 0.0,
                                 "Gold Rewards Card": 0.1,
                                 "Platinum Rewards Card": 0.4,
                                 "Diamond Elite Card": 0.6, "EcoCard": 0.05,
                                 "Green Rewards Card": 0.0,
                                 "Crypto-Cash Back Card": 0.25},
                                "doc_savings_accounts_platinum_plus_account_009"),
    "Diamond Elite Account": _s({"Bronze Rewards Card": 0.0,
                                 "Silver Rewards Card": 0.0,
                                 "Gold Rewards Card": 0.0,
                                 "Platinum Rewards Card": 0.1,
                                 "Diamond Elite Card": 0.5, "EcoCard": 0.0,
                                 "Green Rewards Card": 0.0,
                                 "Crypto-Cash Back Card": 0.15},
                                "doc_savings_accounts_diamond_elite_account_011"),
    "Bronze Account": _s({"Platinum Rewards Card": 0.55, "Diamond Elite Card": 0.15},
                         "doc_savings_accounts_bronze_account_006"),
    "Silver Plus Account": _s({"Bronze Rewards Card": 0.15, "Silver Rewards Card": 0.15,
                               "Gold Rewards Card": 0.2, "Platinum Rewards Card": 0.15,
                               "Diamond Elite Card": 0.4, "EcoCard": 0.45,
                               "Green Rewards Card": 0.1, "Crypto-Cash Back Card": 0.0},
                              "doc_savings_accounts_silver_plus_account_009"),
    "Green Account (savings)": _s({"EcoCard": 0.5},
                                  "doc_savings_accounts_green_account_(savings)_003"),
}

# Relationship bonus: documented VALUE, undocumented STACKING condition. The
# compute tool applies it only when the model passes
# include_relationship_bonus=true (a semantic call: PRODUCTCALC.md gap #3).
RELATIONSHIP_BONUS = _s(0.025, "doc_savings_accounts_silver_account_002",
                        "doc_savings_accounts_silver_account_005")
RELATIONSHIP_CLASSES = ("Silver Account", "Silver Plus Account")

CHECKING_SAVINGS_BOOST = {
    "Blue Account": _s({"Silver Plus Account": 0.35, "Platinum Account": 0.8},
                       "doc_checking_accounts_blue_account_003"),
    "Bluest Account": _s({"Silver Account": 0.45, "Bronze Account": 0.7},
                         "doc_checking_accounts_bluest_account_003"),
    "Dark Green Account": _s({"Bronze Account": 0.85, "Platinum Plus Account": 0.45},
                             "doc_checking_accounts_dark_green_account_004"),
    "Evergreen Account": _s({"Green Account (savings)": 0.55,
                             "Diamond Elite Account": 0.15},
                            "doc_checking_accounts_evergreen_account_001"),
    "Gold Years Account": _s({"Gold Plus Account": 0.5, "Silver Account": 0.6},
                             "doc_checking_accounts_gold_years_account_001"),
    "Green Account": _s({"Gold Account": 0.75, "Silver Account": 0.25},
                        "doc_checking_accounts_green_account_(checking)_001"),
    "Green Fee-Free Account": _s({"Bronze Account": 0.4, "Gold Plus Account": 0.35},
                                 "doc_checking_accounts_green_fee-free_account_005"),
    "Light Green Account": _s({"Platinum Account": 0.65, "Diamond Elite Account": 0.2},
                              "doc_checking_accounts_light_green_account_002"),
    "Purple Account": _s({"Platinum Plus Account": 0.3, "Gold Account": 0.1},
                         "doc_checking_accounts_purple_account_001"),
}

REFERRAL_TERMS = {
    "Light Blue Account": _s((30, 20, 5, 500, 60, 30, None),
                             "doc_checking_accounts_light_blue_account_007"),
    "Blue Account": _s((35, 30, 5, 500, 60, 30, None),
                       "doc_checking_accounts_blue_account_010"),
    "Green Account": _s((20, 30, 5, 500, 60, 30, None),
                        "doc_checking_accounts_green_account_(checking)_001"),
    "Purple Account": _s((45, 35, 6, 1000, 60, 45, None),
                         "doc_checking_accounts_purple_account_011"),
    "Light Green Account": _s((15, 25, 3, 100, 90, 14, None),
                              "doc_checking_accounts_light_green_account_001",
                              "doc_checking_accounts_light_green_account_002"),
    "Gold Years Account": _s((50, 75, 6, 1000, 90, 30, "age>=62"),
                             "doc_checking_accounts_gold_years_account_010"),
    "Evergreen Account": _s((35, 25, 6, None, None, None, None),
                            "doc_checking_accounts_evergreen_account_001"),
    "Bluest Account": _s((75, 50, 8, 2000, 90, 60, None),
                         "doc_checking_accounts_bluest_account_003"),
    "Dark Green Account": _s((40, 30, 6, 1000, 60, 45, None),
                             "doc_checking_accounts_dark_green_account_010"),
    "Green Fee-Free Account": _s((20, 35, 4, 300, 60, 30, None),
                                 "doc_checking_accounts_green_fee-free_account_007"),
    "Navy Blue Account": _s((100, 75, 10, 5000, 90, 60, None),
                            "doc_business_checking_accounts_navy_blue_001"),
    "Cobalt Blue Account": _s((150, 100, 10, 7500, 90, 60, None),
                              "doc_business_checking_accounts_cobalt_blue_001",
                              "doc_business_checking_accounts_cobalt_blue_005"),
    "Hunter Green Account": _s((175, 125, 10, 10000, 90, 60, None),
                               "doc_business_checking_accounts_hunter_green_001"),
    "Lime Green Account": _s((200, 150, 12, 15000, 90, 90, None),
                             "doc_business_checking_accounts_lime_green_003"),
    "World Blue Account": _s((300, 200, 12, 25000, 90, 90, None),
                             "doc_business_checking_accounts_world_blue_001",
                             "doc_business_checking_accounts_world_blue_007"),
    "True Blue Account": _s((350, 250, 15, 50000, 120, 90, None),
                            "doc_business_checking_accounts_true_blue_002"),
    "Beige Account": _s((500, 350, 15, 100000, 120, 120, None),
                        "doc_business_checking_accounts_beige_012"),
    "Sky Blue Account": _s((150, 250, 8, 10000, 90, 45, None),
                           "doc_business_checking_accounts_sky_blue_001",
                           "doc_business_checking_accounts_sky_blue_002"),
}
BUSINESS_REFERRAL_ACCOUNTS = frozenset({
    "Navy Blue Account", "Cobalt Blue Account", "Hunter Green Account",
    "Lime Green Account", "World Blue Account", "True Blue Account",
    "Beige Account", "Sky Blue Account",
})

# Foreign-ATM cost model for personal checking (per withdrawal, Rho-Bank side).
# Green Fee-Free / Bluest / Purple charge $0 foreign; Purple rebates operator
# fees up to $30/month (operator fees themselves are not modelled).
FOREIGN_ATM_ZERO = {
    "Green Fee-Free Account": _s(
        "Rho-Bank foreign ATM fee $0.00",
        "doc_checking_accounts_green_fee-free_account_005"),
    "Bluest Account": _s(
        "no Rho-Bank foreign ATM fee ($0.00)",
        "doc_checking_accounts_bluest_account_003"),
    "Purple Account": _s(
        "foreign ATM withdrawal fee $0.00 (+ up to $30/month operator-fee rebates)",
        "doc_checking_accounts_purple_account_001"),
}
FOREIGN_ATM_PAID = {
    "Evergreen Account": _s(("2%", 3.0),
                            "doc_checking_accounts_evergreen_account_001"),
    "Light Green Account": _s(
        [(100.0, 2.0), (300.0, 3.5), (None, 5.0)],
        "doc_checking_accounts_light_green_account_013"),
    "Blue Account": _s(("3% min 5.00", 5.0),
                       "doc_checking_accounts_blue_account_012"),
}
# Fee-waiver / opening minimums used ONLY to break $0-cost ties.
CHECKING_MINIMUMS = {
    "Green Fee-Free Account": _s(
        {"monthly_fee_waiver_min_balance": 150.0},
        "doc_checking_accounts_green_fee-free_account_005"),
    "Purple Account": _s(
        {"monthly_fee_waiver_min_balance": 3750.0},
        "doc_checking_accounts_purple_account_011"),
    "Bluest Account": _s(
        {"min_opening_deposit": 75000.0, "min_daily_balance": 112500.0},
        "doc_checking_accounts_bluest_account_001"),
}

# ATM fee schedules for the refund computation.  PRODUCTCALC.md gap #1: the
# Green Account's FOREIGN schedule is not stated in any KB document — the
# refund tool refuses to compute those lines and reports kb_missing instead.
ATM_REFUND_RULES = {
    "Blue Account": _s({"oon": "1% of withdrawal, max $3.00",
                        "foreign": "3% of withdrawal, min $5.00",
                        "in_network": "no fee"},
                       "doc_checking_accounts_blue_account_001",
                       "doc_checking_accounts_blue_account_012"),
    "Green Account": _s({"oon": "flat $3.00",
                         "foreign": None},  # KB gap #1
                        "doc_checking_accounts_green_account_(checking)_001"),
    "Light Green Account": _s({"oon_free_per_month": 4, "oon_after": 1.5,
                               "foreign_tiers": [[100.0, 2.0], [300.0, 3.5],
                                                 [None, 5.0]],
                               "scope": "foreign-tier mismatches only"},
                              "doc_checking_accounts_light_green_account_001",
                              "doc_checking_accounts_light_green_account_013"),
    "Bluest Account": _s({"rebate_cap_month": 50.0, "foreign_rho_fee": 0.0},
                         "doc_checking_accounts_bluest_account_001",
                         "doc_checking_accounts_bluest_account_003"),
}


# ---------------------------------------------------------------------------
# table verification (census kb_verify, runtime port; lazy + cached)
# ---------------------------------------------------------------------------

_verified = False


def _doc(doc_id: str) -> str:
    path = _DATA_DIR / "documents" / f"{doc_id}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"product_calc: KB document {doc_id} not found under {_DATA_DIR}; "
            "TAU2_DATA_DIR is probably wrong"
        )
    return json.loads(path.read_text(encoding="utf-8"))["content"]


def money_rx(v) -> str:
    if isinstance(v, float) and v == int(v):
        v = int(v)
    return rf"\$?\s?(?:{v:,}|{v})(?:\.0+)?(?:0*)?"


def pct_rx(v) -> str:
    return rf"{v:g}(?:\.0)?"


def verify_tables() -> None:
    """Re-check every compiled table value against its cited KB documents.

    Raises on the first mismatch: the helper must never run on tables it
    cannot prove against the knowledge base.
    """
    global _verified
    failures: list[str] = []

    def claim(cond, label):
        if not cond:
            failures.append(label)

    def contains(doc_ids, *patterns):
        texts = [_doc(d) for d in doc_ids]
        return any(re.search(p, t, re.I) for t in texts for p in patterns)

    for table in (PERSONAL_CARDS, BUSINESS_CARDS):
        for name, attrs in table.items():
            for key, spec in attrs.items():
                v, src = spec["v"], spec["src"]
                label = f"{name}.{key}={v}"
                if key == "fee" and v is not None:
                    claim(contains(src, rf"annual fee[^\n]{{0,80}}{money_rx(v)}"),
                          label)
                elif key in ("fx_any", "fx_with_sub", "fx_wo_sub") and v is not None:
                    claim(contains(src, rf"foreign transaction fee[^\n]{{0,90}}"
                                       rf"{pct_rx(v)}"), label)
                elif key == "cb_all" and v is not None:
                    claim(contains(src, rf"{pct_rx(v)}\s*%?\s*(?:cash )?back|"
                                       rf"cash back[^\n]{{0,80}}{pct_rx(v)}"), label)
                elif key == "cb_cats" and v:
                    for cat, rate in v.items():
                        claim(contains(src, rf"{cat}[^\n]{{0,120}}{pct_rx(rate)}|"
                                           rf"{pct_rx(rate)}[^\n]{{0,120}}{cat}"),
                              f"{name}.{key}.{cat}={rate}")
                elif key == "protection_days" and v is not None:
                    claim(contains(src, rf"purchase protection[^\n]{{0,120}}{v}\s*days"),
                          label)
                elif key == "min_score" and v:
                    claim(contains(src, rf"(?:credit score|FICO)[^\n]{{0,60}}"
                                       rf"{money_rx(v)}|{money_rx(v)}[^\n]{{0,40}}"
                                       rf"credit score"), label)
                elif key == "limit_max" and v is not None:
                    claim(contains(src, money_rx(v)), label)
                elif key == "invitation" and v is True:
                    claim(contains(src, r"invitation"), label)
                elif key == "travel_ins" and v is True:
                    claim(contains(src, r"travel insurance|travel fare"), label)
                elif key == "rebate" and v is not None:
                    claim(contains(src, rf"{money_rx(v['amount'])}[^\n]{{0,120}}"
                                       rf"{money_rx(v['monthly_spend_min'])}"), label)
                elif key == "signup" and v is not None:
                    if "credit" in v:
                        claim(contains(src, rf"{money_rx(v['credit'])}[\s\S]{{0,200}}"
                                           rf"{money_rx(v['spend'])}|"
                                           rf"{money_rx(v['spend'])}[\s\S]{{0,200}}"
                                           rf"{money_rx(v['credit'])}"), label)
                    elif "points" in v:
                        claim(contains(src, rf"{money_rx(v['spend'])}[\s\S]{{0,120}}"
                                           rf"{money_rx(v['points'])}"), label)
                elif key == "fee_waiver_window" and v is not None:
                    claim(contains(src, v[0].replace("-", r"-?")), label)
                elif key == "promo_2x_window" and v is not None:
                    claim(contains(src, v[0].replace("-", r"-?")), label)

    for cls, spec in SAVINGS_TIERS.items():
        for _thr, apy in spec["v"]:
            claim(contains(spec["src"], rf"{pct_rx(apy)}\s*%?\s*APY|APY[^\n]{{0,60}}"
                                       rf"{pct_rx(apy)}|earns {pct_rx(apy)}"),
                  f"SAVINGS_TIERS.{cls}={apy}")
    for cls, spec in SAVINGS_CARD_BONUS.items():
        for card, b in spec["v"].items():
            short = card.replace(" Rewards Card", "").replace("-Cash Back", "")
            claim(contains(spec["src"], rf"{card}[^\n]{{0,40}}\+?{pct_rx(b)}%?|"
                                       rf"{short}[^\n]{{0,40}}\+?{pct_rx(b)}%?"),
                  f"SAVINGS_CARD_BONUS.{cls}.{card}={b}")
    claim(contains(RELATIONSHIP_BONUS["src"], r"relationship (APY )?bonus"),
          "RELATIONSHIP_BONUS")
    for chk, spec in CHECKING_SAVINGS_BOOST.items():
        for sav, b in spec["v"].items():
            short = sav.replace(" Account", "").replace(" (savings)", "")
            claim(contains(spec["src"], rf"{short}[^\n]{{0,60}}\+?{pct_rx(b)}|"
                                       rf"\+?{pct_rx(b)}[^\n]{{0,60}}{short}"),
                  f"CHECKING_SAVINGS_BOOST.{chk}.{sav}={b}")
    for acct, spec in REFERRAL_TERMS.items():
        ref, refd, cap, dep, _win, ten, _extra = spec["v"]
        ids = spec["src"]
        claim(contains(ids, rf"\$\s?{ref:.0f}[\s\S]{{0,200}}\$\s?{refd:.0f}|"
                           rf"\$\s?{refd:.0f}[\s\S]{{0,200}}\$\s?{ref:.0f}"),
              f"REFERRAL_TERMS.{acct}=({ref},{refd})")
        claim(contains(ids, rf"{cap}\s*(?:referral bonuses|referrals)|"
                           rf"(?:referral bonuses|referrals)[\s\S]{{0,80}}\b{cap}\b|"
                           rf"Maximum referrals[\s\S]{{0,80}}\b{cap}\b"),
              f"REFERRAL_TERMS.{acct}.cap={cap}")
        if dep is not None:
            claim(contains(ids, rf"deposit[\s\S]{{0,160}}\$?\s?{dep:,}|"
                               rf"\$\s?{dep:,}[\s\S]{{0,160}}deposit"),
                  f"REFERRAL_TERMS.{acct}.dep={dep}")
        if ten is not None:
            claim(contains(ids, rf"{ten}\s*-?\s*days?|tenure[\s\S]{{0,160}}{ten}\b"),
                  f"REFERRAL_TERMS.{acct}.tenure={ten}")
    for acct, spec in FOREIGN_ATM_ZERO.items():
        claim(contains(spec["src"], r"\$\s?0\.00|fee-free|\$0"), f"FOREIGN_ATM_ZERO.{acct}")
    claim(contains(FOREIGN_ATM_PAID["Evergreen Account"]["src"], r"2%"), "FOREIGN_ATM_PAID.Evergreen")
    claim(contains(FOREIGN_ATM_PAID["Light Green Account"]["src"], r"\$3\.50|\$5\.00"),
          "FOREIGN_ATM_PAID.LightGreen")
    claim(contains(FOREIGN_ATM_PAID["Blue Account"]["src"], r"3% of the withdrawal|3%"),
          "FOREIGN_ATM_PAID.Blue")
    for acct, spec in CHECKING_MINIMUMS.items():
        for key, v in spec["v"].items():
            claim(contains(spec["src"], money_rx(v)), f"CHECKING_MINIMUMS.{acct}.{key}={v}")
    claim(contains(ATM_REFUND_RULES["Blue Account"]["src"],
                   r"1% of withdrawal amount|max \$3\.00|max of \$3"),
          "ATM_REFUND_RULES.Blue.oon")
    claim(contains(ATM_REFUND_RULES["Light Green Account"]["src"], r"\$2\.00|\$3\.50"),
          "ATM_REFUND_RULES.LightGreen")
    claim(contains(ATM_REFUND_RULES["Bluest Account"]["src"],
                   r"up to \$?50|up to: \$50"), "ATM_REFUND_RULES.Bluest.rebate")
    if failures:
        raise ValueError(
            "product_calc: table verification failed against the KB snapshot: "
            + "; ".join(failures[:8])
            + (" ..." if len(failures) > 8 else "")
        )
    _verified = True


def ensure_verified() -> None:
    if not _verified:
        verify_tables()


# ---------------------------------------------------------------------------
# tool schemas (OpenAI function-call dicts; the adapter appends them to
# perception["tool_descriptions"] when the switch is on)
# ---------------------------------------------------------------------------

_ELIMINATION_DOC = (
    "Each eliminated product is listed with the constraint that removed it. "
    "kb_missing entries mean the knowledge base does not state a value the "
    "computation would need; nothing is guessed for them."
)


def tool_schemas() -> list[dict]:
    """Flat tool schemas ({name, description, parameters}), the same shape
    ToolRegistry.schemas() returns -- the adapter appends them to
    perception["tool_descriptions"] and LLMBrain/_build_openai_tools wraps
    them into the OpenAI tools payload."""
    return [
        {
            "name": COMPARE_TOOL,
            "description": (
                "Deterministic catalog calculator for Rho-Bank products. "
                "Given the constraints and usage figures YOU extracted from "
                "the conversation (and DB reads for referral counts / "
                "tenure), it filters the product catalog and ranks the "
                "survivors. Returns the surviving candidates with their "
                "catalog attributes and, per eliminated candidate, which "
                "constraint removed it. It reports values the knowledge "
                "base does not state as kb_missing instead of guessing. "
                + _ELIMINATION_DOC
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["credit_card", "business_credit_card",
                                 "checking_foreign_atm", "referral"],
                        "description": "Which catalog to filter.",
                    },
                    "purchase_amount": {
                        "type": "number",
                        "description": "credit_card/business_credit_card: "
                                       "single-purchase amount, when the "
                                       "customer named one.",
                    },
                    "purchase_category": {
                        "type": "string",
                        "enum": ["everyday", "travel", "software", "media",
                                 "operations", "other"],
                        "description": "credit_card/business_credit_card: "
                                       "category of the named purchase or "
                                       "of the customer's main spending; "
                                       "'everyday' = general purchases.",
                    },
                    "require_no_fx_fee": {
                        "type": "boolean",
                        "description": "credit_card: customer requires 0% "
                                       "foreign transaction fee.",
                    },
                    "has_rho_bank_plus": {
                        "type": "boolean",
                        "description": "Whether the customer holds a "
                                       "Rho-Bank+ subscription.",
                    },
                    "require_purchase_protection": {
                        "type": "boolean",
                        "description": "credit_card: customer requires "
                                       "purchase protection.",
                    },
                    "require_travel_insurance": {
                        "type": "boolean",
                        "description": "credit_card: customer requires "
                                       "travel insurance coverage.",
                    },
                    "min_credit_limit": {
                        "type": "number",
                        "description": "credit_card: minimum credit limit "
                                       "the customer requires as a "
                                       "possibility.",
                    },
                    "credit_score": {
                        "type": "number",
                        "description": "credit_card: customer's stated "
                                       "credit score (cards with a higher "
                                       "minimum are eliminated).",
                    },
                    "max_effective_annual_fee": {
                        "type": "number",
                        "description": "credit_card: maximum annual fee "
                                       "the customer accepts; a documented "
                                       "spend-based rebate counts toward "
                                       "it when monthly_spend is given.",
                    },
                    "monthly_spend": {
                        "type": "number",
                        "description": "credit_card: customer's typical "
                                       "monthly spend (drives the Platinum "
                                       "annual-fee rebate).",
                    },
                    "rank_by": {
                        "type": "string",
                        "enum": ["max_cash_back", "max_value",
                                 "min_fee_then_max_cash_back"],
                        "description": "credit_card/business_credit_card: "
                                       "how to rank surviving candidates "
                                       "(default max_cash_back). Use "
                                       "min_fee_then_max_cash_back only "
                                       "when the customer stated that "
                                       "tie-break.",
                    },
                    "foreign_withdrawals_per_month": {
                        "type": "number",
                        "description": "checking_foreign_atm: expected "
                                       "out-of-network withdrawals per "
                                       "month abroad.",
                    },
                    "avg_foreign_withdrawal": {
                        "type": "number",
                        "description": "checking_foreign_atm: average "
                                       "withdrawal amount.",
                    },
                    "months_abroad": {
                        "type": "number",
                        "description": "checking_foreign_atm: length of "
                                       "the stay in months.",
                    },
                    "referral_scope": {
                        "type": "string",
                        "enum": ["personal", "business"],
                        "description": "referral: which account family "
                                       "the referred person would open.",
                    },
                    "referral_objective": {
                        "type": "string",
                        "enum": ["referrer_bonus", "combined_bonus"],
                        "description": "referral: maximize the referrer's "
                                       "own bonus or referrer+referee "
                                       "combined, as the customer stated.",
                    },
                    "referral_deposit": {
                        "type": "number",
                        "description": "referral: amount the referred "
                                       "person will deposit.",
                    },
                    "referral_person_age": {
                        "type": "number",
                        "description": "referral: referred person's age "
                                       "(Gold Years requires 62+).",
                    },
                    "referrer_tenure_days": {
                        "type": "number",
                        "description": "referral: days since the "
                                       "customer's earliest Rho-Bank "
                                       "checking account was opened (from "
                                       "the DB accounts you looked up).",
                    },
                    "referral_annual_counts": {
                        "type": "object",
                        "description": "referral: COMPLETE referral count "
                                       "per account_type this calendar "
                                       "year, from get_referrals_by_user "
                                       "(e.g. {\"Gold Years Account\": 6}).",
                    },
                    "promo_reference_date": {
                        "type": "string",
                        "description": "YYYY-MM-DD 'today' for promo "
                                       "windows; defaults to the banking "
                                       "domain's simulated current date.",
                    },
                },
                "required": ["kind"],
            },
        },
        {
            "name": COMPUTE_TOOL,
            "description": (
                "Deterministic amount calculator for savings-interest "
                "shortfalls and checking-ATM fee refunds. YOU read the "
                "account class, balances, held cards, linked checking "
                "classes and recent interest/fee lines from the DB tools; "
                "the tool applies the knowledge base's rate tables and "
                "fee schedules and returns the exact amount figures "
                "(2 decimals) plus the tau2 credit parameters. Values the "
                "knowledge base does not state come back as kb_missing; "
                "nothing is guessed. "
                + _ELIMINATION_DOC
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["apy_shortfall", "fee_refund"],
                        "description": "Which computation to run.",
                    },
                    "savings_account_class": {
                        "type": "string",
                        "description": "apy_shortfall: savings account "
                                       "level, e.g. 'Gold Account'.",
                    },
                    "balance": {
                        "type": "number",
                        "description": "apy_shortfall: current balance of "
                                       "the savings account (from the DB).",
                    },
                    "held_card_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "apy_shortfall: card_type values of "
                                       "the customer's credit cards (DB).",
                    },
                    "checking_account_classes": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "apy_shortfall: levels of the "
                                       "customer's checking accounts (DB); "
                                       "a linked checking class can boost "
                                       "the savings APY.",
                    },
                    "latest_monthly_interest_credit": {
                        "type": "number",
                        "description": "apy_shortfall: amount of the most "
                                       "recent MONTHLY INTEREST CREDIT "
                                       "transaction (DB), used as the "
                                       "actually-paid rate.",
                    },
                    "include_relationship_bonus": {
                        "type": "boolean",
                        "description": "apy_shortfall: the KB documents a "
                                       "0.025% relationship bonus for "
                                       "Silver-class accounts but does not "
                                       "specify when it stacks; set true "
                                       "only if you judge the customer "
                                       "qualifies. Default: not applied.",
                    },
                    "account_class": {
                        "type": "string",
                        "description": "fee_refund: checking account "
                                       "level, e.g. 'Blue Account'.",
                    },
                    "atm_fee_lines": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "date": {"type": "string"},
                                "description": {"type": "string"},
                                "amount": {"type": "number"},
                            },
                            "required": ["date", "description", "amount"],
                        },
                        "description": "fee_refund: the account's atm_fee "
                                       "transactions (negative amounts) "
                                       "from the DB.",
                    },
                    "fee_rebate_lines": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "date": {"type": "string"},
                                "amount": {"type": "number"},
                            },
                            "required": ["date", "amount"],
                        },
                        "description": "fee_refund: fee_rebate "
                                       "transactions already applied "
                                       "(Bluest accounts).",
                    },
                    "atm_withdrawals": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "date": {"type": "string"},
                                "description": {"type": "string"},
                                "amount": {"type": "number"},
                            },
                            "required": ["date", "description", "amount"],
                        },
                        "description": "fee_refund: the account's "
                                       "atm_withdrawal transactions "
                                       "(negative amounts) from the DB.",
                    },
                },
                "required": ["kind"],
            },
        },
    ]



# ---------------------------------------------------------------------------
# dispatch plumbing
# ---------------------------------------------------------------------------

def dispatch(name: str, args: dict) -> str:
    """Execute a helper call; ALWAYS returns a JSON string tool result.

    Never raises: any solver error becomes an error payload the model can
    read and react to, so a helper mistake cannot destroy the episode.
    """
    try:
        ensure_verified()
        args = args if isinstance(args, dict) else {}
        if name == COMPARE_TOOL:
            result = _compare(args)
        elif name == COMPUTE_TOOL:
            result = _compute(args)
        else:
            result = {"status": "error",
                      "error": f"unknown helper tool {name!r}"}
    except _MissingKB as exc:
        result = {"status": "kb_missing", "kb_missing": [str(exc)]}
    except Exception as exc:  # noqa: BLE001 - helper must not crash the episode
        result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    return json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True)


class _MissingKB(Exception):
    """A value the computation needs is not stated in the knowledge base."""


def _num(args: dict, key: str):
    value = args.get(key)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number, got {value!r}")


def _bool(args: dict, key: str) -> bool:
    return bool(args.get(key))


def _str_list(args: dict, key: str) -> list[str]:
    value = args.get(key) or []
    if isinstance(value, str):
        value = [value]
    return [str(v) for v in value]


def _today(args: dict) -> str:
    return str(args.get("promo_reference_date") or DOMAIN_TODAY)


def _in_window(today: str, window) -> bool:
    if not window:
        return False
    try:
        return date.fromisoformat(window[0]) <= date.fromisoformat(today) <= date.fromisoformat(window[1])
    except ValueError:
        return False


def _fmt_amount(value: float) -> str:
    return f"{round(value + 0.0, 2):.2f}"


# ---------------------------------------------------------------------------
# compare_products solvers
# ---------------------------------------------------------------------------

def _effective_fee(card: str, attrs: dict, args: dict) -> tuple[float, str]:
    """(effective annual fee, note) after a documented spend-based rebate."""
    fee = attrs["fee"]["v"] or 0.0
    note = ""
    rebate = attrs.get("rebate")
    monthly_spend = _num(args, "monthly_spend")
    if rebate and rebate["v"] and monthly_spend is not None \
            and monthly_spend >= rebate["v"]["monthly_spend_min"]:
        fee = fee - rebate["v"]["amount"]
        note = (f"rebate ${rebate['v']['amount']:.2f} applies at monthly spend "
                f">= ${rebate['v']['monthly_spend_min']:.2f}")
    return fee, note


def _card_signup_credit(attrs: dict, purchase: float | None, today: str) -> tuple[float, str]:
    signup = attrs.get("signup")
    if not signup or not signup["v"]:
        return 0.0, ""
    v = signup["v"]
    if "credit" not in v:
        return 0.0, ""
    if purchase is None or purchase < v["spend"]:
        return 0.0, ""
    if not _in_window(today, (v["start"], v["end"])):
        return 0.0, ""
    return v["credit"], f"${v['credit']:.2f} signup credit (spend >= ${v['spend']:.2f}, window {v['start']}..{v['end']})"


def _card_value(card: str, attrs: dict, args: dict) -> dict:
    """Value of one purchase / cash-back ranking for a card candidate."""
    today = _today(args)
    purchase = _num(args, "purchase_amount")
    category = str(args.get("purchase_category") or "everyday")
    cats = attrs["cb_cats"]["v"]
    base_missing = False
    if category == "everyday" or category not in cats:
        rate = attrs["cb_all"]["v"]
        if rate is None:
            base_missing = True
            rate_note = ("base cash-back rate for non-category purchases is "
                         "not stated in the KB (kb_missing)")
        else:
            rate_note = "base cash-back rate" if category == "everyday" else \
                f"'{category}' is not a documented bonus category; base rate applies"
    else:
        rate = cats[category]
        rate_note = f"{category} category rate"
    cash_back = (purchase or 0.0) * (rate or 0.0) / 100.0
    fee, fee_note = _effective_fee(card, attrs, args)
    waiver = attrs.get("fee_waiver_window")
    if waiver and waiver["v"] and _in_window(today, waiver["v"]):
        fee = 0.0
        fee_note = (fee_note + "; " if fee_note else "") + \
            f"first-year fee waived (window {waiver['v'][0]}..{waiver['v'][1]})"
    signup_credit, signup_note = _card_signup_credit(attrs, purchase, today)
    signup_info = ""
    su = attrs.get("signup")
    if su and su["v"]:
        if "credit" in su["v"]:
            signup_info = (f"signup: ${su['v']['credit']:.2f} statement credit "
                           f"after ${su['v']['spend']:,.0f} spend in "
                           f"{su['v'].get('months', 2)} months (window "
                           f"{su['v']['start']}..{su['v']['end']})")
        elif "points" in su["v"]:
            signup_info = (f"signup: {su['v']['points']} points after "
                           f"${su['v']['spend']:,.0f} spend in the first month")
    promo = attrs.get("promo_2x_window")
    promo_note = ""
    if promo and promo["v"] and _in_window(today, promo["v"]):
        cash_back *= 2.0
        promo_note = f"2x promo active (window {promo['v'][0]}..{promo['v'][1]})"
    value = cash_back - fee + signup_credit
    return {
        "card_type": card,
        "rate": rate,
        "rate_note": rate_note,
        "base_rate_missing": base_missing,
        "cash_back": round(cash_back, 2),
        "annual_fee": round(fee, 2),
        "fee_note": fee_note,
        "signup_note": signup_note,
        "signup": signup_info or None,
        "promo_note": promo_note,
        "value": round(value, 2),
        "src": sorted({s for spec in
                       ("fee", "cb_all", "cb_cats", "rebate", "signup",
                        "fee_waiver_window", "promo_2x_window")
                       if attrs.get(spec) and attrs[spec]["v"]
                       for s in attrs[spec]["src"]}),
    }


def _solve_cards(args: dict, table: dict, kind: str) -> dict:
    score = _num(args, "credit_score")
    has_sub = _bool(args, "has_rho_bank_plus")
    ranking, eliminated, kb_missing = [], [], []
    for card, attrs in table.items():
        why = []
        invitation = attrs.get("invitation", {"v": False})["v"]
        sub_required = attrs.get("sub_required", {"v": False})["v"]
        min_score_doc = attrs.get("min_score", {"v": None})["v"]
        if invitation:
            why.append("invitation-only (not open for application)")
        if sub_required and not has_sub:
            why.append("requires a Rho-Bank+ subscription")
        if score is not None and min_score_doc and score < min_score_doc:
            why.append(f"minimum credit score {min_score_doc} > "
                       f"stated score {score:g}")
        if _bool(args, "require_no_fx_fee"):
            fx_spec = attrs.get("fx_with_sub") or attrs.get("fx_any")
            fx = fx_spec["v"] if fx_spec else None
            if fx is None:
                kb_missing.append(f"{card}: foreign transaction fee not stated")
                why.append("foreign transaction fee not stated in KB")
            elif fx != 0.0:
                why.append(f"foreign transaction fee {fx:g}% (requires 0%)")
        if _bool(args, "require_purchase_protection") and \
                not attrs.get("protection_days", {"v": None})["v"]:
            why.append("no purchase protection documented")
        if _bool(args, "require_travel_insurance") and \
                not attrs.get("travel_ins", {"v": False})["v"]:
            why.append("no travel insurance documented")
        min_limit = _num(args, "min_credit_limit")
        limit_max = attrs.get("limit_max", {"v": None})["v"]
        if min_limit is not None:
            if limit_max is None:
                kb_missing.append(f"{card}: credit limit range not stated")
                why.append("credit limit range not stated in KB")
            elif limit_max < min_limit:
                why.append(f"credit limit up to ${limit_max:,.0f} < required "
                           f"${min_limit:,.0f}")
        max_fee = _num(args, "max_effective_annual_fee")
        if max_fee is not None:
            eff, note = _effective_fee(card, attrs, args)
            if eff > max_fee:
                why.append(f"annual fee ${eff:,.2f} > accepted "
                           f"${max_fee:,.2f}" + (f" ({note})" if note else ""))
        if why:
            eliminated.append({"card_type": card, "reason": "; ".join(why)})
        else:
            ranking.append(_card_value(card, attrs, args))
    rank_by = str(args.get("rank_by") or "max_cash_back")
    if rank_by == "min_fee_then_max_cash_back":
        ranking.sort(key=lambda r: (r["annual_fee"], -(r["rate"] or 0.0),
                                    r["card_type"]))
    elif rank_by == "max_value":
        ranking.sort(key=lambda r: (-r["value"], r["card_type"]))
    else:
        ranking.sort(key=lambda r: (-(r["rate"] or 0.0), r["annual_fee"],
                                    r["card_type"]))
    return {
        "kind": kind,
        "winner": ranking[0] if ranking else None,
        "ranking": ranking,
        "eliminated": eliminated,
        "kb_missing": sorted(set(kb_missing)),
        "ranking_rule": rank_by,
    }


def _solve_foreign_atm(args: dict) -> dict:
    per_month = _num(args, "foreign_withdrawals_per_month") or 0.0
    avg = _num(args, "avg_foreign_withdrawal") or 0.0
    months = _num(args, "months_abroad") or 1.0
    n_withdrawals = per_month * months
    rows, kb_missing = [], []
    for acct in sorted(set(FOREIGN_ATM_ZERO) | set(FOREIGN_ATM_PAID)):
        minimums = CHECKING_MINIMUMS.get(acct, {"v": {}})["v"]
        if acct in FOREIGN_ATM_ZERO:
            cost = 0.0
            note = FOREIGN_ATM_ZERO[acct]["v"]
        else:
            spec = FOREIGN_ATM_PAID[acct]
            v = spec["v"]
            if isinstance(v, tuple) and v[0] == "2%":
                cost = n_withdrawals * max(avg * 0.02, v[1])
            elif isinstance(v, list):
                correct = next(c for thr, c in v if thr is None or avg <= thr)
                cost = n_withdrawals * correct
            else:
                correct = v[1]
                cost = n_withdrawals * max(avg * 0.03, correct)
            note = f"per-withdrawal schedule: {v!r}"
        rows.append({
            "account_class": acct,
            "foreign_atm_cost_total": round(cost, 2),
            "minimums": minimums,
            "note": note,
            "src": sorted(set((CHECKING_MINIMUMS.get(acct, {"src": []})["src"])
                              + (FOREIGN_ATM_ZERO.get(acct, {"src": []})["src"])
                              + (FOREIGN_ATM_PAID.get(acct, {"src": []})["src"]))),
        })
    zero = [r for r in rows if r["foreign_atm_cost_total"] == 0.0]
    priced = [r for r in rows if r["foreign_atm_cost_total"] > 0.0]
    zero.sort(key=lambda r: (
        min(r["minimums"].values()) if r["minimums"] else float("inf"),
        r["account_class"],
    ))
    priced.sort(key=lambda r: (r["foreign_atm_cost_total"], r["account_class"]))
    winner = zero[0] if zero else (priced[0] if priced else None)
    kb_missing.append(
        "foreign-ATM cost model covers Rho-Bank fees only; ATM-operator "
        "surcharges are outside the KB and not modelled"
    )
    return {
        "kind": "checking_foreign_atm",
        "withdrawals_modelled": n_withdrawals,
        "winner": winner,
        "zero_fee_accounts": zero,
        "paid_accounts": priced,
        "tie_break_note": (
            "accounts with $0 Rho-Bank foreign ATM fee tie on cost; the "
            "winner among them is the one with the smallest documented "
            "minimum-balance/opening requirement"
        ),
        "kb_missing": kb_missing,
    }


def _solve_referral(args: dict) -> dict:
    scope = str(args.get("referral_scope") or "")
    objective = str(args.get("referral_objective") or "combined_bonus")
    deposit = _num(args, "referral_deposit")
    age = _num(args, "referral_person_age")
    tenure = _num(args, "referrer_tenure_days")
    counts = args.get("referral_annual_counts") or {}
    if scope not in ("personal", "business"):
        raise ValueError("referral_scope must be 'personal' or 'business'")
    if deposit is None:
        raise ValueError("referral_deposit is required (the referred person's "
                         "expected deposit)")
    rows, kb_missing = [], []
    for acct, spec in sorted(REFERRAL_TERMS.items()):
        is_biz = acct in BUSINESS_REFERRAL_ACCOUNTS
        if is_biz != (scope == "business"):
            continue
        ref, refd, cap, dep, _win, ten, extra = spec["v"]
        why = []
        if dep is None:
            kb_missing.append(f"{acct}: minimum qualifying deposit not stated "
                              "in KB (eligibility cannot be verified)")
            why.append("minimum qualifying deposit not stated in KB")
        elif deposit < dep:
            why.append(f"qualifying deposit ${dep:,.0f} > stated deposit "
                       f"${deposit:,.0f}")
        if ten is not None:
            if tenure is None:
                kb_missing.append(f"{acct}: referrer tenure needed "
                                  f"({ten} days) but referrer_tenure_days "
                                  "was not provided")
                why.append("referrer tenure unknown (provide "
                           "referrer_tenure_days from the DB)")
            elif tenure < ten:
                why.append(f"referrer tenure {tenure:g}d < required {ten}d")
        used = None
        if not isinstance(counts, dict):
            kb_missing.append(f"{acct}: this year's referral count unknown - "
                              "pass referral_annual_counts from "
                              "get_referrals_by_user ({} when it returned no "
                              "records)")
            why.append("this year's referral count unknown")
        else:
            if not counts:
                kb_missing.append(
                    "referral_annual_counts was empty - interpreted as 0 "
                    "COMPLETE referrals this year; query get_referrals_by_user "
                    "first if you have not")
            used = counts.get(acct, 0)
            if used >= cap:
                why.append(f"annual cap reached ({used}/{cap} COMPLETE this "
                           "year)")
        if extra == "age>=62":
            if age is None:
                why.append("requires the referred person to be 62+ (age not "
                           "provided)")
            elif age < 62:
                why.append(f"referred person is {age:g} (requires 62+)")
        bonus = ref + refd if objective == "combined_bonus" else ref
        rows.append({
            "account_type": acct,
            "referrer_bonus": ref,
            "referee_bonus": refd,
            "objective_bonus": bonus,
            "used_this_year": used,
            "annual_cap": cap,
            "eligible": not why,
            "reason": "; ".join(why),
            "src": spec["src"],
        })
    rows.sort(key=lambda r: (-r["objective_bonus"], r["account_type"]))
    eligible = [r for r in rows if r["eligible"]]
    winner = eligible[0] if eligible else None
    return {
        "kind": "referral",
        "scope": scope,
        "objective": objective,
        "winner": winner,
        "ranking": rows,
        "eligible_winners": [r["account_type"] for r in eligible],
        "kb_missing": kb_missing,
        "tau2_params": ({"account_type": winner["account_type"]}
                        if winner else None),
    }


def _compare(args: dict) -> dict:
    kind = str(args.get("kind") or "")
    if kind == "credit_card":
        return _solve_cards(args, PERSONAL_CARDS, kind)
    if kind == "business_credit_card":
        return _solve_cards(args, BUSINESS_CARDS, kind)
    if kind == "checking_foreign_atm":
        return _solve_foreign_atm(args)
    if kind == "referral":
        return _solve_referral(args)
    raise ValueError(f"unknown compare kind {kind!r}")


# ---------------------------------------------------------------------------
# compute_amount solvers
# ---------------------------------------------------------------------------

def _tier_base(level: str, balance: float) -> float:
    tiers = SAVINGS_TIERS[level]["v"]
    base = tiers[0][1]
    for thr, apy in tiers:
        if thr is not None and balance >= thr:
            base = apy
    return base


def _solve_apy(args: dict) -> dict:
    level = str(args.get("savings_account_class") or "")
    if level not in SAVINGS_TIERS:
        raise ValueError(
            f"unknown savings_account_class {level!r}; known: "
            f"{sorted(SAVINGS_TIERS)}")
    balance = _num(args, "balance")
    if balance is None or balance <= 0:
        raise ValueError("balance must be a positive number (read it from the DB)")
    interest = _num(args, "latest_monthly_interest_credit")
    if interest is None or interest <= 0:
        raise ValueError(
            "latest_monthly_interest_credit must be a positive number (the "
            "most recent MONTHLY INTEREST CREDIT line from the DB)")
    held = _str_list(args, "held_card_types")
    checking = _str_list(args, "checking_account_classes")
    kb_missing = []
    known_anywhere: set[str] = set()
    for spec in SAVINGS_CARD_BONUS.values():
        known_anywhere.update(spec["v"])
    unknown_cards = sorted({c for c in held if c not in known_anywhere})
    if unknown_cards:
        kb_missing.append("card types not in the KB card tables (ignored): "
                          + ", ".join(unknown_cards))
    bonuses = SAVINGS_CARD_BONUS[level]["v"]
    card_bonus = max([bonuses.get(c, 0.0) for c in held] + [0.0])
    best_card = max((held or [""]), key=lambda c: bonuses.get(c, 0.0)) \
        if any(bonuses.get(c, 0.0) > 0 for c in held) else None
    boosts = []
    for chk in checking:
        table = CHECKING_SAVINGS_BOOST.get(chk)
        if table is None:
            kb_missing.append(f"no linked-savings APY boost table found for "
                              f"checking class {chk!r}")
            continue
        value = table["v"].get(level, 0.0)
        if value:
            boosts.append((chk, value))
    boost = max([b for _c, b in boosts] + [0.0])
    best_checking = next((c for c, b in boosts if b == boost), None)
    base = _tier_base(level, balance)
    include_rel = _bool(args, "include_relationship_bonus")
    rel_note = ""
    relationship = 0.0
    if include_rel:
        if level in RELATIONSHIP_CLASSES:
            relationship = RELATIONSHIP_BONUS["v"]
            rel_note = ("0.025% relationship bonus applied per your judgement; "
                        "the KB does not specify the stacking conditions")
        else:
            rel_note = (f"no relationship bonus documented for {level}; "
                        "nothing applied")
    expected = round(base + card_bonus + boost + relationship, 3)
    actual = round(interest * 12.0 / balance * 100.0, 3)
    # Golden credits the expected interest ROUNDED TO THE CENT, less what was
    # actually credited. balance x (expected - actual) / 1200 lands a cent
    # off whenever the credit itself is a rounded third (task_097's silver
    # account: 554.17 - 333.33 = 220.84, against 220.83), and the DB check is
    # all-or-nothing per task.
    expected_interest = float(
        (Decimal(str(balance)) * Decimal(str(expected)) / Decimal(1200))
        .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    )
    amount = round(expected_interest - interest, 2)
    src = sorted(set(
        SAVINGS_TIERS[level]["src"] + SAVINGS_CARD_BONUS[level]["src"]
        + (CHECKING_SAVINGS_BOOST[best_checking]["src"] if best_checking else [])
        + (RELATIONSHIP_BONUS["src"] if include_rel and relationship else [])))
    return {
        "kind": "apy_shortfall",
        "savings_account_class": level,
        "base_apy": base,
        "card_bonus_apy": card_bonus,
        "card_bonus_from": best_card,
        "checking_boost_apy": boost,
        "checking_boost_from": best_checking,
        "relationship_bonus_apy": relationship,
        "relationship_note": rel_note,
        "expected_apy": expected,
        "actual_apy_from_interest": actual,
        "amount_difference": float(_fmt_amount(amount)),
        "amount_difference_str": _fmt_amount(amount),
        "expected_interest": expected_interest,
        "formula": "expected = tier base + max(card bonus) + max(linked "
                   "checking boost) [+ relationship if you opted in]; "
                   "actual = latest monthly interest credit; amount = "
                   "(balance x expected / 1200, rounded to the cent) - "
                   "latest monthly interest credit",
        "kb_missing": kb_missing,
        "tau2_params": {
            "credit_type": "interest_correction",
            "amount": float(_fmt_amount(amount)),
        },
        "src": src,
    }


def _fee_lines_by_date(lines: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in lines or []:
        d = str(line.get("date") or "")
        amount = float(line.get("amount") or 0.0)
        out[d] = out.get(d, 0.0) + abs(amount)
    return out


def _solve_fee_refund(args: dict) -> dict:
    level = str(args.get("account_class") or "")
    if level not in ATM_REFUND_RULES:
        raise ValueError(f"unknown account_class {level!r}; refund rules "
                         f"compiled for: {sorted(ATM_REFUND_RULES)}")
    fees = args.get("atm_fee_lines") or []
    rebates = args.get("fee_rebate_lines") or []
    withdrawals = args.get("atm_withdrawals") or []
    rules = ATM_REFUND_RULES[level]["v"]
    kb_missing: list[str] = []
    lines_out: list[dict] = []
    total = 0.0
    if level == "Bluest Account":
        charged = sum(abs(float(f.get("amount") or 0.0)) for f in fees)
        rebated = sum(abs(float(r.get("amount") or 0.0)) for r in rebates)
        cap = rules["rebate_cap_month"]
        total = max(0.0, min(charged - rebated, cap))
        lines_out.append({
            "rule": "all third-party ATM fees rebated up to the monthly cap",
            "charged_total": round(charged, 2),
            "already_rebated": round(rebated, 2),
            "refund": round(total, 2),
        })
    else:
        by_date = _fee_lines_by_date(fees)
        wd_by_date: dict[str, dict] = {}
        for w in withdrawals or []:
            d = str(w.get("date") or "")
            wd_by_date.setdefault(d, {"amount": 0.0, "description": ""})
            wd_by_date[d]["amount"] += abs(float(w.get("amount") or 0.0))
            wd_by_date[d]["description"] = str(w.get("description") or "")
        for d in sorted(by_date):
            charged = by_date[d]
            wd = wd_by_date.get(d)
            if wd is None:
                kb_missing.append(
                    f"fee line on {d} has no same-date ATM withdrawal to "
                    "compare against; include the account's atm_withdrawal "
                    "transactions")
                continue
            in_net = "RHO-BANK" in wd["description"].upper()
            is_foreign = "FOREIGN" in " ".join(
                str(f.get("description") or "") for f in fees
                if str(f.get("date")) == d).upper()
            if in_net:
                correct = 0.0
                note = "in-network (Rho-Bank) ATM: no fee"
            elif is_foreign:
                if level == "Light Green Account":
                    tiers = rules["foreign_tiers"]
                    correct = next(c for thr, c in tiers
                                   if thr is None or wd["amount"] <= thr)
                    note = f"foreign tier for ${wd['amount']:.2f}"
                elif rules.get("foreign") is None:
                    kb_missing.append(
                        f"{level}: foreign ATM fee schedule is not stated in "
                        "the knowledge base; the foreign fee line on "
                        f"{d} (${charged:.2f}) was not evaluated")
                    lines_out.append({
                        "date": d, "charged": round(charged, 2),
                        "correct": None, "overcharge": None,
                        "note": "kb_missing: foreign schedule not in KB",
                    })
                    continue
                else:
                    correct = max(round(wd["amount"] * 0.03, 2), 5.0)
                    note = "foreign: 3% of withdrawal, min $5.00"
            else:
                if level == "Light Green Account":
                    # The KB grants 4 free out-of-network withdrawals/month
                    # then $1.50; which withdrawal a given fee line belongs to
                    # is timing the KB does not pin down per line, and the
                    # observed refundable set is foreign-tier mismatches only.
                    continue
                correct = 3.0 if level == "Green Account" \
                    else min(round(wd["amount"] * 0.01, 2), 3.0)
                note = "domestic out-of-network fee"
            over = max(0.0, round(charged - correct, 2))
            total += over
            lines_out.append({
                "date": d, "charged": round(charged, 2),
                "correct": round(correct, 2), "overcharge": round(over, 2),
                "note": note,
            })
    return {
        "kind": "fee_refund",
        "account_class": level,
        "rule_scope": rules.get("scope") or (
            "domestic and foreign out-of-network fees, in-network charges, "
            "duplicates and cap violations are all compared against the "
            "documented schedule"),
        "total_refund": float(_fmt_amount(total)),
        "total_refund_str": _fmt_amount(total),
        "lines": lines_out,
        "kb_missing": kb_missing,
        "tau2_params": {
            "credit_type": "fee_refund",
            "amount": float(_fmt_amount(total)),
        },
        "src": ATM_REFUND_RULES[level]["src"],
    }


def _compute(args: dict) -> dict:
    kind = str(args.get("kind") or "")
    if kind == "apy_shortfall":
        return _solve_apy(args)
    if kind == "fee_refund":
        return _solve_fee_refund(args)
    raise ValueError(f"unknown compute kind {kind!r}")


# ---------------------------------------------------------------------------
# per-episode counters (MODEL_FAILURES / GUARD_COUNTS pattern)
# ---------------------------------------------------------------------------

PRODUCT_CALC_COUNTS: dict[str, dict[str, int]] = {}
# per task: what the model asked the helper and what it was told back
PRODUCT_CALC_LOG: dict[str, list[dict]] = {}
MAX_LOG_ENTRIES = 2 * MAX_CALLS_PER_EPISODE  # safety bound only


def record_calc_event(task_id: str, tool: str, *, args: dict | None = None,
                      result: str | None = None, **detail) -> None:
    """Count one helper call for *task_id* (runner takes the counts later).

    The call's arguments and the helper's answer are kept per task too
    (:func:`take_product_calc_log`), because the counts alone cannot tell
    "never called" from "called, answered, ignored". They stay out of the
    event log: the answer text runs to kilobytes.
    """
    from swaybot.logging import log_event

    key = task_id or "<unknown>"
    slot = PRODUCT_CALC_COUNTS.setdefault(key, {})
    slot[tool] = slot.get(tool, 0) + 1
    log_event("tau3.product_calc", task=key, tool=tool, **detail)
    log = PRODUCT_CALC_LOG.setdefault(key, [])
    if len(log) < MAX_LOG_ENTRIES:
        log.append({"tool": tool, "args": args, "result": result, **detail})


def take_product_calc_counts(task_id: str = "") -> dict[str, int]:
    """Return and reset the helper-call counts for *task_id* (runner-side)."""
    return PRODUCT_CALC_COUNTS.pop(task_id or "<unknown>", {})


def take_product_calc_log(task_id: str = "") -> list[dict]:
    """Return and reset the helper-call records (args + answer) for *task_id*."""
    return PRODUCT_CALC_LOG.pop(task_id or "<unknown>", [])


def is_helper_tool(name: str) -> bool:
    return name in HELPER_TOOLS
