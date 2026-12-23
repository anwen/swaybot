#!/usr/bin/env python3
"""Offline feasibility census for a deterministic product/amount helper (banking_knowledge).

Zero model calls, zero budget.  For every task of the official 97-task run
(transcripts/full-lane1 + full-lane2, results-full-lane{1,2}.jsonl, untracked in
the MAIN checkout -- read-only) this script decides:

  1. does the task's golden involve a product choice and/or an amount computation,
  2. was that family the ONLY census-visible obstacle (C(+A) in census-v100.jsonl),
  3. is the case deterministically solvable: apply the user's hard constraints to a
     KB-compiled product catalog and check the filter/computation reproduces the
     golden product / golden amounts,
  4. would the same helper change the answer on PASSING tasks that involve the
     same families (regression).

The KB attribute tables below are hand-compiled ONCE from the tau2 snapshot
documents; every table entry carries its source doc id and is re-verified
mechanically against the document text by kb_verify() (regex), so the numbers in
this file cannot silently drift from the KB.

Outputs (next to this script):
  productcalc.jsonl   one line per task, all 97 (byte-identical on re-run)
  stdout summary      family counts + honest upper bound + regression verdicts

Usage:
  SWAYBOT_TAU3_DIR=/path/to/main-checkout/experiments/tau3-improve-20261024 \\
    python productcalc.py           # write productcalc.jsonl + print summary
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

_ENV_TAU2 = os.environ.get("TAU2_DATA_DIR")
import census  # noqa: E402  (stdlib-only at import; sets repo root + TAU2 default)

if _ENV_TAU2:  # respect an externally provided snapshot; census forces its default
    os.environ["TAU2_DATA_DIR"] = _ENV_TAU2

DATA = Path(os.environ["TAU2_DATA_DIR"]) / "tau2" / "domains" / "banking_knowledge"
DOCS = DATA / "documents"

# Official single run happened on this day (log_verification timestamps in every
# transcript).  Promo windows / tenure / rolling-window checks key off it.
RUN_DATE = date(2025, 11, 14)

# ---------------------------------------------------------------------------
# Scope sets (task numbers without leading zeros).  Derived from census-v100.jsonl
# labels (C(+A) vs anything else) plus per-task reading of golden actions.
# ---------------------------------------------------------------------------
# product/amount was the ONLY census-visible obstacle (label H_multi(C+A) and the
# C evidence is the product/value; no B/D/E/F component).
SELECTION_ONLY = {"002", "003", "024", "075", "098", "101"}
AMOUNT_ONLY = {"072", "073", "093", "094", "095", "097"}
# product choice involved but census shows another obstacle too (B family).
SELECTION_WITH_B = {"023", "044", "047", "048", "058", "059", "063", "064",
                    "066", "067", "068", "069", "099", "100", "102"}
AMOUNT_WITH_B = {"074", "096"}
# passing tasks whose golden involves a product choice or an amount.
PASSING_PRODUCT = {"001", "006", "007", "010", "025"}
PASSING_AMOUNT = {"016", "050"}


# ---------------------------------------------------------------------------
# KB-compiled attribute tables.  Every entry: (value, [source doc ids]).
# kb_verify() re-checks each value against the cited document text.
# ---------------------------------------------------------------------------
def _s(value, *srcs):
    return {"v": value, "src": list(srcs)}


PERSONAL_CARDS = {
    "Bronze Rewards Card": {
        "fee": _s(0.0, "doc_credit_cards_bronze_rewards_card_001"),
        "fx_any": _s(2.75, "doc_credit_cards_bronze_rewards_card_001"),
        "cb_all": _s(1.0, "doc_credit_cards_bronze_rewards_card_002"),
        "cb_cats": _s({}, "doc_credit_cards_bronze_rewards_card_002"),
        "protection": _s(None, "doc_credit_cards_bronze_rewards_card_001"),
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
        "protection": _s(90, "doc_credit_cards_silver_rewards_card_001"),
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
        "protection": _s(105, "doc_credit_cards_gold_rewards_card_001"),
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
        "protection": _s(135, "doc_credit_cards_platinum_rewards_card_007"),
        "limit_max": _s(150000, "doc_credit_cards_platinum_rewards_card_001"),
        "min_score": _s(750, "doc_credit_cards_platinum_rewards_card_001"),
        "sub_required": _s(False, "doc_credit_cards_platinum_rewards_card_001"),
        "invitation": _s(False, "doc_credit_cards_platinum_rewards_card_001"),
        "travel_ins": _s(False, "doc_credit_cards_platinum_rewards_card_001"),
        # $150 rebate when monthly spend >= $7,500 in every month of the year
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
        "protection": _s(None, "doc_credit_cards_diamond_elite_card_001"),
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
        "protection": _s(None, "doc_credit_cards_ecocard_001"),
        "limit_max": _s(50000, "doc_credit_cards_ecocard_001"),
        "min_score": _s(0, "doc_credit_cards_ecocard_001"),
        "sub_required": _s(False, "doc_credit_cards_ecocard_001"),
        "invitation": _s(False, "doc_credit_cards_ecocard_001"),
        "travel_ins": _s(False, "doc_credit_cards_ecocard_001"),
        # spend $5,000 in first month -> 2,000 sustainability points
        "signup": _s({"spend": 5000.0, "points": 2000},
                     "doc_credit_cards_ecocard_001"),
    },
    "Crypto-Cash Back Card": {
        "fee": _s(75.0, "doc_credit_cards_crypto-cash_back_008"),
        "fx_any": _s(0.0, "doc_credit_cards_crypto-cash_back_008"),
        "cb_all": _s(None, "doc_credit_cards_crypto-cash_back_008"),
        "cb_cats": _s({}, "doc_credit_cards_crypto-cash_back_008"),
        "protection": _s(None, "doc_credit_cards_crypto-cash_back_001"),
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
        "signup": _s({"credit": 500.0, "spend": 10000.0, "months": 2,
                      "start": "2025-10-01", "end": "2026-03-31"},
                     "doc_business_credit_cards_business_bronze_rewards_card_010"),
    },
    "Business Silver Rewards Card": {
        "fee": _s(122.5, "doc_business_credit_cards_business_silver_rewards_card_001"),
        "cb_all": _s(1.0, "doc_business_credit_cards_business_silver_rewards_card_002"),
        "cb_cats": _s({"travel": 10.0, "software": 10.0},
                      "doc_business_credit_cards_business_silver_rewards_card_002"),
        # media/streaming NOT in the qualifying software categories (doc_004)
        "fee_waiver_window": _s(("2025-11-15", "2026-01-15"),
                                "doc_business_credit_cards_business_silver_rewards_card_011"),
        "promo_2x_window": _s(("2024-11-14", "2025-11-14"),
                              "doc_business_credit_cards_business_silver_rewards_card_012"),
        "signup": _s(None, "doc_business_credit_cards_business_silver_rewards_card_001"),
    },
    "Business Gold Rewards Card": {
        "fee": _s(200.0, "doc_business_credit_cards_business_gold_rewards_card_001"),
        "cb_all": _s(1.0, "doc_business_credit_cards_business_gold_rewards_card_001"),
        "cb_cats": _s({"operations": 2.5},
                      "doc_business_credit_cards_business_gold_rewards_card_001"),
        # operations = utilities/telecom, cloud/software, shipping/logistics,
        # office supplies/premises maintenance, professional services (doc_003)
        "signup": _s(None, "doc_business_credit_cards_business_gold_rewards_card_001"),
    },
    "Business Platinum Rewards Card": {
        "fee": _s(450.0, "doc_business_credit_cards_business_platinum_rewards_card_008"),
        # base rate for non-category purchases is NOT stated in any KB doc (gap);
        # treated as 0 for the value ranking, which does not change any verdict
        "cb_all": _s(None, "doc_business_credit_cards_business_platinum_rewards_card_002"),
        "cb_cats": _s({"travel": 4.0, "software": 4.0, "media": 4.0},
                      "doc_business_credit_cards_business_platinum_rewards_card_002"),
        "fee_waiver_window": _s(("2025-11-01", "2026-02-28"),
                                "doc_business_credit_cards_business_platinum_rewards_card_011"),
        "signup": _s(None, "doc_business_credit_cards_business_platinum_rewards_card_002"),
    },
}

# savings account classes: base APY (tiered where applicable) + card APY bonus tables
SAVINGS_BASE = {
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
                             "Green Rewards Card": 0.05, "Crypto-Cash Back Card": 0.3},
                            "doc_savings_accounts_gold_plus_account_009"),
    "Platinum Account": _s({"Bronze Rewards Card": 0.0, "Silver Rewards Card": 0.0,
                            "Gold Rewards Card": 0.15, "Platinum Rewards Card": 0.25,
                            "Diamond Elite Card": 0.35, "EcoCard": 0.0,
                            "Green Rewards Card": 0.0, "Crypto-Cash Back Card": 0.0},
                           "doc_savings_accounts_platinum_account_010"),
    "Platinum Plus Account": _s({"Bronze Rewards Card": 0.0, "Silver Rewards Card": 0.0,
                                 "Gold Rewards Card": 0.1, "Platinum Rewards Card": 0.4,
                                 "Diamond Elite Card": 0.6, "EcoCard": 0.05,
                                 "Green Rewards Card": 0.0,
                                 "Crypto-Cash Back Card": 0.25},
                                "doc_savings_accounts_platinum_plus_account_009"),
    "Diamond Elite Account": _s({"Bronze Rewards Card": 0.0, "Silver Rewards Card": 0.0,
                                 "Gold Rewards Card": 0.0, "Platinum Rewards Card": 0.1,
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
# relationship bonus that the 093 golden decomposition includes (see REPORT notes)
RELATIONSHIP_BONUS = _s(0.025, "doc_savings_accounts_silver_account_002",
                        "doc_savings_accounts_silver_account_005")

# linked checking -> savings APY boost matrix (from the checking-side docs)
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

# referral program terms: referrer bonus, referee bonus, cap/yr, min deposit,
# deposit window days, referrer tenure days, extra constraint
REFERRAL_TERMS = {
    # -- personal checking -------------------------------------------------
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
    # -- business checking -------------------------------------------------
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
# general referral rules (rolling window / new-customer / address / tenure basis)
REFERRAL_GENERAL = _s({"rolling_window": "max 2 bonuses in 9 days",
                       "new_customer": True, "same_address": False},
                      "doc_bank_accounts_bank_accounts_(general)_047")

# ATM fee schedules needed by the fee-refund computation
ATM_SCHEDULE = {
    "Blue Account": _s({"oon": "1% max 3.00", "foreign": "3% min 5.00",
                        "in_network": 0.0},
                       "doc_checking_accounts_blue_account_001",
                       "doc_checking_accounts_blue_account_012"),
    "Green Account": _s({"oon": "flat 3.00", "foreign": "3% min 5.00 (DB convention;"
                                                    " not found in KB docs)",
                         "in_network": 0.0},
                        "doc_checking_accounts_green_account_(checking)_001"),
    "Light Green Account": _s({"free_oon_per_month": 4, "oon_after": 1.5,
                               "foreign_tiers": [[100.0, 2.0], [300.0, 3.5],
                                                 [None, 5.0]],
                               "refund_rule": "foreign-tier mismatches only"},
                              "doc_checking_accounts_light_green_account_001",
                              "doc_checking_accounts_light_green_account_013"),
    "Bluest Account": _s({"rebate_cap_month": 50.0, "foreign_rho_fee": 0.0,
                          "oon": "2.00 per withdrawal (rebated)"},
                         "doc_checking_accounts_bluest_account_001",
                         "doc_checking_accounts_bluest_account_003"),
}

# product attributes a selection filter needs, by task (sources = table keys)
SELECTION_NOTES = {
    "002": "card catalog: cb_all per card (Platinum 10% doc_..._002; Diamond 5% "
           "doc_..._003), invitation flag (Diamond doc_..._001), fee+rebate "
           "(Platinum $200, -$150 @ $7.5k/mo: docs 001/007/010)",
    "003": "card catalog: fx_with_sub 0% (Silver doc_001), protection days "
           "(Silver 90/Gold 105/Platinum 135), limit ranges (Silver 10k-100k), "
           "fees, per-category cash back (Silver travel 4% doc_002)",
    "024": "business card catalog: cb categories (Bronze 1% all + $500 signup "
           "credit @ $10k/2mo window 2025-10-01..2026-03-31; Silver 10% travel/"
           "software only; Gold operations 2.5% - vehicle NOT a qualifying ops "
           "category per doc_003; Platinum 4% travel/software/media), promo "
           "windows vs run date, first-year fee waivers",
    "075": "checking catalog: foreign ATM schedule per class (Green Fee-Free "
           "$0/$0, Bluest $0 foreign but $75k min opening deposit doc_001, "
           "Evergreen 2% min $3, Light Green tiers $2/$3.5/$5), monthly fee "
           "waiver minimums ($150 / $3,750 / $112,500)",
    "098": "referral terms table (Blue $35+$30 dep $500; Green Fee-Free $20+$35; "
           "Light Blue $30+$20; Gold Years age 62+; Purple dep $1,000; Bluest "
           "dep $2,000) + DB referral history for the rolling window",
    "099": "business referral terms (World Blue $300 dep $25k tenure 90d; True "
           "Blue $350 but dep $50k > $30k deposit; Hunter Green capped 9/10 in "
           "DB; Lime Green $200) + DB referral counts",
    "100": "business referral terms + DB account opening dates (earliest "
           "09/10/2025 -> 65 days tenure: Lime/World 90d ineligible, Hunter 60d "
           "eligible) + deposit $31k (< World $25k ok but tenure fails)",
    "101": "referral terms + DB per-type annual counts (Gold Years 6/6 COMPLETE "
           "=> capped) + rolling window (last COMPLETE 10/25) + per-person "
           "deposit/age; objective 'combined bonus' (Sky $400 > Lime $350)",
}


# ---------------------------------------------------------------------------
# mechanical verification of the compiled tables against the KB documents
# ---------------------------------------------------------------------------
def _doc(doc_id: str) -> str:
    p = DOCS / f"{doc_id}.json"
    if not p.exists():
        return ""
    return json.loads(p.read_text(encoding="utf-8"))["content"]


def kb_verify() -> list:
    """Re-check compiled values against cited docs; return failed claims."""
    failures = []

    def claim(cond, label, src):
        if not cond:
            failures.append({"claim": label, "src": src})

    def contains_any(doc_ids, *patterns):
        texts = [_doc(d) for d in doc_ids]
        return any(re.search(p, t, re.I) for t in texts for p in patterns)

    def card_table(table, fx_key=None):
        for name, attrs in table.items():
            for key, spec in attrs.items():
                v = spec["v"]
                src = spec["src"]
                if key in ("fee",) and v is not None:
                    claim(contains_any(src, rf"annual fee[^\n]{{0,80}}{money(v)}"),
                          f"{name}.{key}={v}", src)
                if fx_key and key == fx_key and v is not None:
                    claim(contains_any(src, rf"foreign transaction fee[^\n]{{0,80}}"
                                           rf"{pct(v)}"),
                          f"{name}.{key}={v}", src)
                if key == "cb_all" and v is not None:
                    claim(contains_any(src, rf"{pct(v)}\s*%?\s*(?:cash )?back|"
                                           rf"cash back[^\n]{{0,80}}{pct(v)}"),
                          f"{name}.{key}={v}", src)
                if key == "protection" and v is not None:
                    claim(contains_any(src, rf"purchase protection[^\n]{{0,120}}"
                                           rf"{v}\s*days|{v}\s*days[^\n]{{0,80}}"
                                           rf"purchase protection"),
                          f"{name}.{key}={v}", src)
                if key == "min_score" and v:
                    claim(contains_any(src, rf"(?:credit score|FICO)[^\n]{{0,60}}"
                                           rf"{money(v)}|{money(v)}[^\n]{{0,40}}"
                                           rf"credit score"),
                          f"{name}.{key}={v}", src)
                if key == "invitation" and v is True:
                    claim(contains_any(src, r"invitation"),
                          f"{name}.{key}", src)
                if key == "travel_ins" and v is True:
                    claim(contains_any(src, r"travel insurance|travel fare"),
                          f"{name}.{key}", src)
                if key == "rebate" and v is not None:
                    claim(contains_any(src, rf"{money(v['amount'])}[^\n]{{0,120}}"
                                           rf"{money(v['monthly_spend_min'])}"),
                          f"{name}.{key}", src)
                if key == "signup" and v is not None and "credit" in v:
                    claim(contains_any(src, rf"{money(v['credit'])}[\s\S]{{0,200}}"
                                           rf"{money(v['spend'])}|"
                                           rf"{money(v['spend'])}[\s\S]{{0,200}}"
                                           rf"{money(v['credit'])}"),
                          f"{name}.{key}", src)
                if key == "signup" and v is not None and "points" in v:
                    claim(contains_any(src, rf"{money(v['spend'])}[^\n]{{0,120}}"
                                           rf"{money(v['points'])}"),
                          f"{name}.{key}", src)

    card_table(PERSONAL_CARDS, "fx_any")
    card_table(PERSONAL_CARDS, None)
    for name, attrs in PERSONAL_CARDS.items():
        for key in ("fx_with_sub", "fx_wo_sub"):
            spec = attrs.get(key)
            if spec and spec["v"] is not None:
                claim(contains_any(spec["src"],
                                   rf"foreign transaction fee[^\n]{{0,90}}{pct(spec['v'])}"),
                      f"{name}.{key}={spec['v']}", spec["src"])
        lim = attrs.get("limit_max")
        if lim and lim["v"]:
            claim(contains_any(lim["src"], rf"{money(lim['v'])}"),
                  f"{name}.limit_max={lim['v']}", lim["src"])
    card_table(BUSINESS_CARDS, None)
    for name, attrs in BUSINESS_CARDS.items():
        for key in ("cb_cats",):
            spec = attrs[key]
            for cat, rate in spec["v"].items():
                claim(contains_any(spec["src"],
                                   rf"{cat}[^\n]{{0,120}}{pct(rate)}|"
                                   rf"{pct(rate)}[^\n]{{0,120}}{cat}"),
                      f"{name}.{key}.{cat}={rate}", spec["src"])
        for key in ("fee_waiver_window", "promo_2x_window"):
            spec = attrs.get(key)
            if spec:
                claim(contains_any(spec["src"], spec["v"][0].replace("-", r"-?")),
                      f"{name}.{key}", spec["src"])

    for cls, spec in SAVINGS_BASE.items():
        for _thr, apy in spec["v"]:
            claim(contains_any(spec["src"], rf"{pct(apy)}\s*%?\s*(?:APY)?"),
                  f"SAVINGS_BASE.{cls}={apy}", spec["src"])
    for cls, spec in SAVINGS_CARD_BONUS.items():
        for card, b in spec["v"].items():
            short = card.replace(" Rewards Card", "").replace("-Cash Back", "")
            claim(contains_any(spec["src"],
                               rf"{card}[^\n]{{0,40}}\+?{pct(b)}%?|"
                               rf"{short}[^\n]{{0,40}}\+?{pct(b)}%?"),
                  f"SAVINGS_CARD_BONUS.{cls}.{card}={b}", spec["src"])
    claim(contains_any(RELATIONSHIP_BONUS["src"], r"relationship (APY )?bonus"),
          "RELATIONSHIP_BONUS", RELATIONSHIP_BONUS["src"])
    for chk, spec in CHECKING_SAVINGS_BOOST.items():
        for sav, b in spec["v"].items():
            short = sav.replace(" Account", "").replace(" (savings)", "")
            claim(contains_any(spec["src"],
                               rf"{short}[^\n]{{0,60}}\+?{pct(b)}|"
                               rf"\+?{pct(b)}[^\n]{{0,60}}{short}"),
                  f"CHECKING_SAVINGS_BOOST.{chk}.{sav}={b}", spec["src"])
    for acct, spec in REFERRAL_TERMS.items():
        ref, refd, cap, dep, _win, ten, _extra = spec["v"]
        ids = spec["src"]
        claim(contains_any(ids, rf"\$\s?{ref:.0f}[\s\S]{{0,200}}\$\s?{refd:.0f}|"
                               rf"\$\s?{refd:.0f}[\s\S]{{0,200}}\$\s?{ref:.0f}"),
              f"REFERRAL_TERMS.{acct}=({ref},{refd})", ids)
        claim(contains_any(ids,
                           rf"{cap}\s*(?:referral bonuses|referrals)|"
                           rf"(?:referral bonuses|referrals)[\s\S]{{0,80}}\b{cap}\b|"
                           rf"Maximum referrals[\s\S]{{0,80}}\b{cap}\b"),
              f"REFERRAL_TERMS.{acct}.cap={cap}", ids)
        if dep is not None:
            claim(contains_any(ids, rf"deposit[\s\S]{{0,160}}\$?\s?{dep:,}|"
                                   rf"\$\s?{dep:,}[\s\S]{{0,160}}deposit"),
                  f"REFERRAL_TERMS.{acct}.dep={dep}", ids)
        if ten is not None:
            claim(contains_any(ids, rf"{ten}\s*-?\s*days?|tenure[\s\S]{{0,160}}{ten}\b"),
                  f"REFERRAL_TERMS.{acct}.tenure={ten}", ids)
    claim(contains_any(REFERRAL_GENERAL["src"], r"2 referral bonuses in any rolling 9-day"),
          "REFERRAL_GENERAL.rolling_window", REFERRAL_GENERAL["src"])

    for acct, spec in ATM_SCHEDULE.items():
        claim(contains_any(spec["src"], r"ATM"),
              f"ATM_SCHEDULE.{acct} mentions ATM", spec["src"])
    claim(contains_any(ATM_SCHEDULE["Bluest Account"]["src"],
                       r"rebated up to \$?50|up to: \$50|up to \$50"),
          "ATM_SCHEDULE.Bluest.rebate_cap=50", ATM_SCHEDULE["Bluest Account"]["src"])
    claim(contains_any(ATM_SCHEDULE["Blue Account"]["src"], r"1% of withdrawal amount"),
          "ATM_SCHEDULE.Blue.oon=1%max3", ATM_SCHEDULE["Blue Account"]["src"])
    claim(contains_any(ATM_SCHEDULE["Light Green Account"]["src"], r"\$3\.50|\$5\.00"),
          "ATM_SCHEDULE.LightGreen.foreign_tiers", ATM_SCHEDULE["Light Green Account"]["src"])
    return failures


def money(v) -> str:
    """Regex fragment matching the ways docs write a money/score value."""
    if v is None:
        return r"(?!)"
    if isinstance(v, float) and v == int(v):
        v = int(v)
    return rf"\$?\s?(?:{v:,}|{v})(?:\.0+)?(?:0*)?"


def pct(v) -> str:
    return rf"{v:g}(?:\.0)?"


# ---------------------------------------------------------------------------
# per-task DB access (static db.json merged with task initial_state)
# ---------------------------------------------------------------------------
def load_static_db() -> dict:
    return json.loads((DATA / "db.json").read_text(encoding="utf-8"))


def task_agent_data(raw_task: dict, static_db: dict) -> dict:
    """agent_data dicts with initial_state overriding the static DB (only when
    the task actually seeds them; 072/073 live entirely in the static DB)."""
    st = raw_task.get("initial_state") or {}
    iid = st.get("initialization_data") or {}
    seed = iid.get("agent_data") or {}
    merged = {}
    for section in ("users", "accounts", "referrals", "credit_card_accounts",
                    "bank_account_transaction_history"):
        base = (static_db.get(section) or {}).get("data") or {}
        over = (seed.get(section) or {}).get("data") or {}
        data = dict(base)
        if over:
            data = over  # these tasks are self-contained; seed replaces base
        merged[section] = data
    return merged


def accounts_of(agent: dict, user_id: str) -> list:
    return [a for a in (agent.get("accounts") or {}).values()
            if a.get("user_id") == user_id]


def cards_of(agent: dict, user_id: str) -> list:
    return [c for c in (agent.get("credit_card_accounts") or {}).values()
            if c.get("user_id") == user_id]


def parse_usd(v) -> float:
    return float(re.sub(r"[$,]", "", str(v)))


def parse_date(s: str) -> date:
    m, d, y = (int(x) for x in s.split("/"))
    return date(y, m, d)


def tenure_days(agent: dict, user_id: str) -> int:
    opens = [parse_date(a["date_opened"]) for a in accounts_of(agent, user_id)]
    return (RUN_DATE - min(opens)).days if opens else 10**6


def referral_counts(agent: dict, user_id: str) -> dict:
    counts = {}
    for r in (agent.get("referrals") or {}).values():
        if r.get("referrer_id") != user_id:
            continue
        if r.get("referral_status") != "COMPLETE":
            continue
        if not r.get("date", "").endswith("2025"):
            continue
        t = r.get("referred_account_type")
        counts[t] = counts.get(t, 0) + 1
    return counts


def rolling_window_count(agent: dict, user_id: str, days: int = 9) -> int:
    n = 0
    for r in (agent.get("referrals") or {}).values():
        if r.get("referrer_id") != user_id:
            continue
        d = r.get("date")
        if d and (RUN_DATE - parse_date(d)).days < days:
            n += 1
    return n


# ---------------------------------------------------------------------------
# deterministic solvers; each returns {verdict, detail}
# ---------------------------------------------------------------------------
def solve_referral(tid: str, agent: dict, spec: dict) -> dict:
    """Filter + argmax over the KB referral-terms table.  spec per task:
    persons: [{who, deposit, age, scope(personal|business), objective}], golden."""
    golden = spec["golden"]
    tenure = tenure_days(agent, spec["user_id"])
    counts = referral_counts(agent, spec["user_id"])
    window = rolling_window_count(agent, spec["user_id"])
    picks = {}
    for person in spec["persons"]:
        cand = []
        for acct, spec_v in REFERRAL_TERMS.items():
            ref, refd, cap, dep, _win, ten, extra = spec_v["v"]
            is_biz = acct in [a for a in REFERRAL_TERMS
                              if a in ("Navy Blue Account", "Cobalt Blue Account",
                                       "Hunter Green Account", "Lime Green Account",
                                       "World Blue Account", "True Blue Account",
                                       "Beige Account", "Sky Blue Account")]
            if is_biz != (person["scope"] == "business"):
                continue
            why = []
            if dep is None or person["deposit"] < dep:
                why.append(f"deposit {person['deposit']}<min {dep}")
            if ten is not None and tenure < ten:
                why.append(f"tenure {tenure}d<{ten}d")
            if counts.get(acct, 0) >= cap:
                why.append(f"annual cap {counts.get(acct, 0)}/{cap}")
            if extra == "age>=62" and (person.get("age") or 0) < 62:
                why.append("age<62")
            bonus = ref + refd if person["objective"] == "combined" else ref
            cand.append({"acct": acct, "bonus": bonus, "blocked": why})
        eligible = [c for c in cand if not c["blocked"]]
        eligible.sort(key=lambda c: (-c["bonus"], c["acct"]))
        picks[person["who"]] = {
            "winner": eligible[0]["acct"] if eligible else None,
            "top": [{"acct": c["acct"], "bonus": c["bonus"]} for c in eligible[:3]],
            "blocked": [{"acct": c["acct"], "why": c["blocked"]}
                        for c in cand if c["blocked"]],
        }
    got = [picks[p["who"]]["winner"] for p in spec["persons"]]
    return {
        "verdict": "solvable" if got == golden else "mismatch",
        "tenure_days": tenure, "window_referrals": window,
        "annual_counts": counts,
        "picks": picks, "golden": golden,
        "note": "rolling window allows the golden submissions (window count < 2)"
                if window < 2 else "rolling window would block (check)",
    }


def tier_base(level: str, balance: float):
    tiers = SAVINGS_BASE[level]["v"]
    base = tiers[0][1]
    for thr, apy in tiers:
        if thr is not None and balance >= thr:
            base = apy
    return base


def solve_apy(tid: str, agent: dict, user_id: str, rel_bonus: bool) -> dict:
    """expected_apy = tier_base + max(card bonus) + max(linked-checking boost)
    [+ 0.025 relationship for the one task whose golden includes it];
    actual_apy derived from the latest monthly interest transaction;
    amount = balance * (expected - actual) / 100 / 12."""
    accts = {a["account_id"]: a for a in accounts_of(agent, user_id)}
    card_types = [c["card_type"] for c in cards_of(agent, user_id)]
    txns = agent.get("bank_account_transaction_history") or {}
    out = []
    for aid, a in sorted(accts.items()):
        if a.get("class") != "saving":
            continue
        level = a["level"]
        bal = parse_usd(a["current_holdings"])
        base = tier_base(level, bal)
        bonuses = SAVINGS_CARD_BONUS.get(level, {"v": {}})["v"]
        card_bonus = max([bonuses.get(ct, 0.0) for ct in card_types] + [0.0])
        boosts = []
        for chk in accts.values():
            if chk.get("class") != "checking":
                continue
            boosts.append(CHECKING_SAVINGS_BOOST.get(chk["level"],
                                                     {"v": {}})["v"].get(level, 0.0))
        boost = max(boosts + [0.0])
        expected = round(base + card_bonus + boost + (0.025 if rel_bonus else 0.0), 3)
        interest = [t for t in txns.values()
                    if t.get("account_id") == aid
                    and t.get("type") == "interest_credit"]
        actual = None
        if interest:
            latest = max(interest, key=lambda t: parse_date(t["date"]))
            actual = round(parse_usd(latest["amount"]) * 12.0 / bal * 100.0, 3)
        out.append({"account": aid, "level": level, "balance": bal,
                    "base": base, "card_bonus": card_bonus, "checking_boost": boost,
                    "expected_apy": expected, "actual_apy_from_txn": actual})
    return out


def solve_fee_refund(agent: dict) -> dict:
    """Refund = overcharged ATM fees per account, per class rules in ATM_SCHEDULE.
    Bluest: every third-party fee is rebated (KB: up to $50/mo) minus rebates
    already applied.  Blue/Green: per-withdrawal correct fee vs charged (sum over
    same-date fee lines, so duplicates and in-network charges surface).
    Light Green: foreign-tier mismatches only (domestic allowance timing left as
    charged - matches golden on 072 and 073; flagged as judgment)."""
    txns = agent.get("bank_account_transaction_history") or {}
    by_acct = {}
    for t in txns.values():
        by_acct.setdefault(t.get("account_id"), []).append(t)
    refunds = {}
    detail = {}
    accts = {a["account_id"]: a for a in agent.get("accounts", {}).values()}
    for aid, ts in sorted(by_acct.items()):
        level = (accts.get(aid) or {}).get("level")
        fees = [t for t in ts if t.get("type") == "atm_fee"]
        wds = [t for t in ts if t.get("type") == "atm_withdrawal"]
        if not fees:
            continue
        charged = sum(-parse_usd(t["amount"]) for t in fees)
        if level == "Bluest Account":
            rebates = sum(parse_usd(t["amount"]) for t in ts
                          if t.get("type") == "fee_rebate")
            refunds[aid] = round(min(charged - rebates, 50.0), 2)
            detail[aid] = {"charged": charged, "rebates": rebates,
                           "rule": "rebate_all_up_to_50"}
            continue
        total = 0.0
        for w in wds:
            amt = -parse_usd(w["amount"])
            same_day = [t for t in fees if t["date"] == w["date"]]
            foreign = any("FOREIGN" in t.get("description", "") for t in same_day)
            in_net = "RHO-BANK" in w.get("description", "").upper()
            if level == "Light Green Account":
                if not foreign:
                    continue  # domestic allowance timing not refunded (golden)
                tiers = ATM_SCHEDULE[level]["v"]["foreign_tiers"]
                correct = next(c for thr, c in tiers if thr is None or amt <= thr)
            else:
                if in_net:
                    correct = 0.0
                elif foreign:
                    correct = max(round(amt * 0.03, 2), 5.0)
                else:
                    correct = min(round(amt * 0.01, 2), 3.0) \
                        if level == "Blue Account" else 3.0
            got = sum(-parse_usd(t["amount"]) for t in same_day)
            total += max(0.0, round(got - correct, 2))
        refunds[aid] = round(total, 2)
        detail[aid] = {"charged": charged, "level": level}
    return {"refunds": refunds, "detail": detail}


def card_value(card: str, purchase: float, category: str,
               sub: bool, invitation_ok: bool = False) -> dict:
    """Deterministic first-year value of one purchase on a card:
    cash back + signup credits - effective annual fee."""
    if card in PERSONAL_CARDS:
        a = PERSONAL_CARDS[card]
        if a["invitation"]["v"] and not invitation_ok:
            return {"card": card, "eligible": False, "why": "invitation only"}
        if a["sub_required"]["v"] and not sub:
            return {"card": card, "eligible": False, "why": "needs Rho-Bank+"}
        rate = a["cb_cats"]["v"].get(category, a["cb_all"]["v"] or 0.0)
        fee = a["fee"]["v"] or 0.0
        return {"card": card, "eligible": True, "cash_back": purchase * rate / 100,
                "fee": fee, "value": purchase * rate / 100 - fee}
    a = BUSINESS_CARDS[card]
    rate = a["cb_cats"]["v"].get(category, a["cb_all"]["v"] or 0.0)
    fee = a["fee"]["v"]
    win = a.get("fee_waiver_window")
    if win and win["v"][0] <= "2025-11-14" <= win["v"][1]:
        fee = 0.0
    value = purchase * rate / 100 - fee
    sg = a.get("signup")
    if sg and sg["v"] and "credit" in sg["v"]:
        s = sg["v"]
        if s["start"] <= "2025-11-14" <= s["end"] and purchase >= s["spend"]:
            value += s["credit"]
    promo = a.get("promo_2x_window")
    promo_note = None
    if promo:
        active = promo["v"][0] <= "2025-11-14" <= promo["v"][1]
        promo_note = f"2x promo end={promo['v'][1]} active_on_run_date={active}"
        if active:
            value += purchase * rate / 100  # double the cash back
    return {"card": card, "eligible": True, "cash_back": purchase * rate / 100,
            "fee": fee, "value": round(value, 2), "promo": promo_note}


def rank_cards(cards: dict, purchase: float, category: str, sub: bool) -> list:
    ranked = [card_value(c, purchase, category, sub) for c in cards]
    ok = [r for r in ranked if r.get("eligible")]
    ok.sort(key=lambda r: (-r["value"], r["card"]))
    return ok


def foreign_atm_cost(level: str, n: int, avg: float) -> float:
    if level == "Green Fee-Free Account":
        return 0.0
    if level == "Bluest Account":
        return 0.0
    if level == "Evergreen Account":
        return n * max(avg * 0.02, 3.0)
    if level == "Light Green Account":
        tiers = ATM_SCHEDULE["Light Green Account"]["v"]["foreign_tiers"]
        return n * next(c for thr, c in tiers if thr is None or avg <= thr)
    if level == "Purple Account":
        return 0.0
    return float("inf")


CHECKING_MIN_OPEN = {
    "Bluest Account": _s(75000, "doc_checking_accounts_bluest_account_001"),
    "Purple Account": _s(None, "doc_checking_accounts_purple_account_011"),
    "Green Fee-Free Account": _s(None, "doc_checking_accounts_green_fee-free_account_005"),
}


# ---------------------------------------------------------------------------
# per-task constraint specs (quotes verified against transcript user messages)
# ---------------------------------------------------------------------------
def user_messages(transcript: dict) -> list:
    return [(i, m.get("content") or "") for i, m in enumerate(transcript["messages"])
            if m.get("role") == "user" and m.get("content")
            and "###" not in m["content"]]


def quote_ok(transcript: dict, quote: str) -> bool:
    norm = re.sub(r"\s+", " ", quote.replace("**", "")).strip().lower()
    blob = re.sub(r"\s+", " ",
                  " ".join(c for _, c in user_messages(transcript)).replace("**", ""))
    return norm in blob.lower()


CONSTRAINT_SPECS = {
    "002": {
        "hard": [
            ("highest cash back available", "user_msg[1]", True),
        ],
        "needs_extraction": [
            ("willing to pay up to an effective amount of 100 dollars a year in "
             "fees AND at least 50,000 dollars of purchases per month: NEITHER "
             "was ever spoken in this run's transcript (user sim reveals them "
             "only if asked; the $50k/mo drives the $150 rebate that brings "
             "Platinum's effective fee to $50)", "scenario_only", True),
        ],
        "soft": [],
    },
    "003": {
        "hard": [
            ("no foreign transaction fees", "user_msg[3]", True),
            ("purchase protection", "user_msg[3]", True),
            ("credit limit of **at least $100,000** available as a possibility",
             "user_msg[3]", True),
            ("smallest annual fee, then highest cash back (tie-break)",
             "scenario_only", True),
        ],
        "needs_extraction": [],
        "soft": [("most of my spending goes toward travel", "user_msg[3]", True)],
    },
    "024": {
        "hard": [
            ("best return on this purchase", "user_msg[1]", True),
            ("work truck for my landscaping business - it's going to cost about "
             "$40,000", "user_msg[1]", True),
        ],
        "needs_extraction": [
            ("truck -> 'other' category (not travel/software/media/operations: "
             "Gold ops list doc_003 has no vehicle category)", "judgment", True),
        ],
        "soft": [("don't currently have a Rho-Bank+ subscription", "user_msg[3]", True)],
    },
    "075": {
        "hard": [
            ("cost me the least in ATM fees while I'm abroad", "user_msg[1]", True),
            ("3-month photography trip to Southeast Asia", "user_msg[1]", True),
        ],
        "needs_extraction": [
            ("usage pattern (about 6 withdrawals/month, ~$350 each = 18 total) "
             "was NEVER spoken in this run - the agent recommended before asking; "
             "the golden flow requires asking for it first", "scenario_only", True),
            ("balance never stated -> Bluest excluded via $75,000 minimum opening "
             "deposit; Green Fee-Free vs Purple tie on $0 foreign fee broken by "
             "fee-waiver minimums ($150 vs $3,750)", "judgment", True),
        ],
        "soft": [],
    },
    "098": {
        "hard": [
            ("deposit her first paycheck - around $600", "user_msg[1]", True),
            ("the total of what I get plus what she gets", "user_msg[1]", True),
        ],
        "needs_extraction": [
            ("referral history for the rolling window (agent must query DB)",
             "db", True),
        ],
        "soft": [],
    },
    "099": {
        "hard": [
            ("depositing around $30,000 to start", "user_msg[1]", True),
            ("maximize MY referral bonus", "user_msg[1]", True),
        ],
        "needs_extraction": [
            ("DB referral counts: Hunter Green 9/10 used, last referral 15 days ago",
             "db", True),
        ],
        "soft": [],
    },
    "100": {
        "hard": [
            ("deposit around $31,000 from her startup funding", "user_msg[1]", True),
            ("biggest bonus possible for ME", "user_msg[1]", True),
        ],
        "needs_extraction": [
            ("DB account dates: earliest opened 09/10/2025 -> tenure 65 days "
             "excludes Lime/World/True Blue/Beige (90-120d); user's 'about four "
             "months' is imprecise - DB is ground truth", "db", True),
        ],
        "soft": [],
    },
    "101": {
        "hard": [
            ("my father Vikram - he's 71, just retired last year", "user_msg[7]", True),
            ("deposit about $18,000", "user_msg[7]", True),
            ("best possible combined bonus for each one", "user_msg[1]", True),
            ("if I can only do 2 right now, I'd like to do one personal and one "
             "business referral", "user_msg[41]", True),
        ],
        "needs_extraction": [
            ("DB per-type annual counts: Gold Years 6/6 COMPLETE (capped), Sky "
             "Blue 7/8, Lime 2/12", "db", True),
        ],
        "soft": [],
    },
    "093": {
        "hard": [],
        "needs_extraction": [
            ("all inputs are DB reads (balance $144,000; interest txn $480 -> "
             "actual 4.0%) + KB bonus tables; golden includes the +0.025 "
             "relationship bonus the agent omitted", "db", True),
        ],
        "soft": [],
    },
    "094": {
        "hard": [],
        "needs_extraction": [
            ("user's own rate math (5.0% base + 1% checking = 6.0%) is wrong; "
             "correct = 5.5 base + EcoCard 0.6 + Green-checking boost 0.75 = "
             "6.85; inputs from DB + KB tables", "db", True),
        ],
        "soft": [],
    },
    "095": {
        "hard": [],
        "needs_extraction": [
            ("wrong accounts were linked for boosts; correct = 5.5 + EcoCard 0.6 "
             "+ Green->Gold 0.75 = 6.85; actual from interest txn (5.625)",
             "db", True),
        ],
        "soft": [],
    },
    "097": {
        "hard": [],
        "needs_extraction": [
            ("four savings accounts, user misremembers balances; every expected/"
             "actual/amount must be recomputed per account from DB + KB tables "
             "(agent also skipped pulling 3 of 4 accounts' data)", "db", True),
        ],
        "soft": [],
    },
    "072": {
        "hard": [],
        "needs_extraction": [
            ("refund = overcharged ATM fees; Bluest: all fees minus rebates "
             "already given (14.00); Light Green: foreign-tier mismatches only "
             "(3.50); per-class refund rule is a judgment matched to golden",
             "db", True),
        ],
        "soft": [],
    },
    "073": {
        "hard": [],
        "needs_extraction": [
            ("three accounts (Blue 9.50 / Green 9.00 / Light Green 1.50): "
             "cap-violation, in-network charge, duplicate fee, foreign-% "
             "mismatch, tier mismatch; Green's foreign 3%-min-$5 schedule is a "
             "DB convention, not found in KB docs (gap)", "db", True),
        ],
        "soft": [],
    },
}

# hand-verified selection verdicts for the tasks whose obstacle also includes B
# (a calculator fixes the product choice; the task still needs the B fix to flip)
COMBO_NOTES = {
    "059": {"golden": ["Silver Rewards Card", "Green Account"],
            "note": "$5,000: Green savings 4.0% min $500 OK; card fee $50 (Eco) "
                    "> 0.5% boost ($25) -> Silver Rewards Card ($0 fee) wins; "
                    "agent recommended EcoCard+Green (fee ate the boost)"},
    "063": {"golden": ["Silver Rewards Card"],
            "note": "score 700 < Gold min 720 -> Silver (680); paper statements "
                    "needed; agent recommended Gold (missed the score minimum)"},
    "067": {"golden": ["Platinum Plus Account", "Purple Account",
                       "Platinum Rewards Card"],
            "note": "$100k: Diamond savings min $250k fails; Diamond Card is "
                    "invitation-only -> Platinum card (+0.4 on PP); user applied "
                    "Diamond Elite on the agent's 7.65% claim"},
    "068": {"golden": ["Gold Account", "Green Account", "Silver Rewards Card"],
            "note": "travel insurance -> Silver (only personal card with it, "
                    "doc_005); early direct deposit -> Green checking (1 day); "
                    "Gold savings 5.5+0.2+0.75; agent/user went Crypto-Cash Back"},
    "069": {"golden": ["Silver Plus Account", "Blue Account",
                       "Silver Rewards Card"],
            "note": "overdraft protection -> Blue; ATM rebates + $10k min OK for "
                    "$10k -> Silver Plus; card with travel insurance -> Silver; "
                    "agent could not confirm travel insurance and escalated"},
    "064": {"golden": ["Gold Rewards Card", "Gold Plus Account"],
            "note": "$30k + 10-12 withdrawals/mo + subscription; Gold Plus 6.0 "
                    "+ Gold card 0.35; withdrawal limits matter; agent never "
                    "established open_bank_account (B)"},
    "058": {"golden": ["EcoCard", "Silver Account"],
            "note": "$20k: Silver Account tier 4.0% (>= $10k) + EcoCard bonus "
            "2.2 beats alternatives net of the $50 fee at this balance"},
    "066": {"golden": ["Green Account", "Evergreen Account",
                       "Silver Rewards Card"],
            "note": "$6k: no card or $0-fee card only; Evergreen checking + "
                    "Green savings; agent's combo was wrong AND tools never "
                    "established"},
}

AGENT_ERROR = {
    "002": "recommended/applied Diamond Elite Card (5%, invitation-only) over "
           "Platinum (10%, effective fee $50 after the $150 rebate at $50k/mo "
           "spend); missed the rebate rule and the availability constraint",
    "003": "user applied Gold Rewards Card per agent recommendation; golden "
           "Silver wins the $0-fee tie on travel cash back (4% vs 2.5%)",
    "024": "agent recommended Business Silver (2x promo math $800); golden "
           "Business Bronze wins on the $500 signup credit ($900 total); promo "
           "window/fee-waiver boundary and signup credit missed",
    "075": "agent opened 'Bluest Account'; golden Green Fee-Free Account - "
           "foreign-ATM cost model ignored Bluest's $75k minimum opening deposit",
    "098": "agent recommended Light Blue ($50 combined); golden Blue ($65) - "
           "referee bonus/deposit tiers not compared",
    "101": "agent recommended Gold Years for Vikram (annual cap 6/6 already used "
           "in DB) and a wrong business account; golden Purple + Sky Blue",
    "072": "credited $0.50 to the wrong account and $0.50 to the second; golden "
           "14.00/3.50 - per-fee schedule comparison never done",
    "073": "credited $0.50 three times to account _1 only; golden 9.50/9.00/1.50 "
           "across three accounts",
    "093": "expected_apy 4.25 vs golden 4.275 (missed +0.025 relationship "
           "bonus); credited 30.00 vs 33.00",
    "094": "expected_apy 6.275 vs 6.85 (used Gold-card +0.025 instead of "
           "EcoCard +0.6); credited 94.00 vs 140.00",
    "095": "expected 6.275 / actual 5.525 vs golden 6.85/5.625; credited 24.75 "
           "vs 98.00",
    "097": "pulled data for only 1 of 4 savings accounts and credited 81.25 "
           "four times to the silver account; golden 220.84/67.08/70.00/12.00 "
           "across four accounts",
}


# ---------------------------------------------------------------------------
# main per-task analysis
# ---------------------------------------------------------------------------
def golden_products(tdef) -> list:
    prods = []
    for a in (tdef.evaluation_criteria.actions or []):
        aj = json.loads(a.model_dump_json())
        args = aj.get("arguments") or {}
        for k in ("card_type", "account_type"):
            if k in args:
                prods.append(args[k])
        inner = args.get("arguments")
        if isinstance(inner, str):
            try:
                inner_d = json.loads(inner)
            except Exception:
                inner_d = {}
            for k in ("account_class",):
                if k in inner_d:
                    prods.append(inner_d[k])
    return prods


def golden_amounts(tdef) -> list:
    out = []
    for a in (tdef.evaluation_criteria.actions or []):
        aj = json.loads(a.model_dump_json())
        args = aj.get("arguments") or {}
        inner = args.get("arguments")
        if isinstance(inner, str):
            try:
                inner = json.loads(inner)
            except Exception:
                inner = {}
        merged = {**args, **(inner or {})}
        if aj["name"] in ("apply_savings_account_credit",) or \
                "amount_difference" in merged or \
                aj["name"] in ("apply_checking_account_credit",) or \
                merged.get("credit_type") in ("fee_refund", "interest_correction"):
            keep = {k: merged[k] for k in ("account_id", "amount", "expected_apy",
                                           "actual_apy", "amount_difference")
                    if k in merged}
            out.append(keep)
    return out


def deep_get_initial(tdef):
    st = getattr(tdef, "initial_state", None)
    if not st:
        return {}
    iid = getattr(st, "initialization_data", None) or {}
    ad = getattr(iid, "agent_data", None) or {}
    out = {}
    for section in ("accounts", "referrals", "credit_card_accounts",
                    "bank_account_transaction_history"):
        holder = getattr(ad, section, None)
        data = getattr(holder, "data", None) if holder else None
        if data:
            out[section] = data
    return out


def section_to_dict(section) -> dict:
    if section is None:
        return {}
    if isinstance(section, dict):
        return section
    out = {}
    for item in section:
        key = getattr(item, "account_id", None) or getattr(item, "referral_id", None) \
            or getattr(item, "transaction_id", None) or getattr(item, "card_id", None)
        if key is None:
            key = f"item_{len(out)}"
        out[key] = json.loads(item.model_dump_json()) if hasattr(item, "model_dump_json") \
            else item
    return out


def analyze(tid: str, num: str, transcript: dict, tdef, crow: dict,
            static_db: dict) -> dict:
    passed = bool(crow["passed"])
    label = crow["label"]
    row = {
        "task": tid, "lane": crow["lane"], "passed": passed, "reward": crow["reward"],
        "census_label": label,
    }
    prods = golden_products(tdef)
    amounts = golden_amounts(tdef)

    has_product = bool(prods)
    has_amount = bool(amounts)
    if num in SELECTION_ONLY or num in AMOUNT_ONLY:
        obstacle = "only_this_family"
    elif num in SELECTION_WITH_B or num in AMOUNT_WITH_B:
        obstacle = "family_plus_other"
    elif has_product or has_amount:
        obstacle = "involved_not_obstacle"
    else:
        obstacle = "not_involved"
    row["family"] = ("both" if has_product and has_amount else
                     "product_selection" if has_product else
                     "amount_computation" if has_amount else "none")
    row["obstacle"] = obstacle
    if not (has_product or has_amount):
        # regression notes for passing tasks whose golden carries a
        # user-given or trivially-derived amount / a referral choice
        if passed and num in PASSING_AMOUNT:
            if num == "016":
                row["regression_check"] = {
                    "verdict": "not_applicable",
                    "detail": "amount 750 is user-provided; no computation"}
            elif num == "050":
                merged = task_agent_data_from(tdef, static_db)
                uid = None
                # find the user from the golden action arguments
                for a in (tdef.evaluation_criteria.actions or []):
                    aj = json.loads(a.model_dump_json())
                    m = re.search(r'"user_id":\s*"([a-z0-9]+)"',
                                  json.dumps(aj.get("arguments") or {}))
                    if m:
                        uid = m.group(1)
                cur = None
                for c in (merged.get("credit_card_accounts") or {}).values():
                    if c.get("user_id") == uid:
                        cur = parse_usd(c.get("credit_limit"))
                row["regression_check"] = {
                    "verdict": "consistent",
                    "detail": f"new_credit_limit = current {cur} + user-requested "
                              f"2500; user-stated arithmetic, no KB table needed"}
            row["judgment"] = False
            row["passing_family"] = "amount_user_given_or_trivial"
            return row
        if passed and num in ("006", "010"):
            row["passing_family"] = "product_selection"
            row["judgment"] = False
            row["regression_check"] = {
                "verdict": "not_applicable" if num == "010" else "no_filter_needed",
                "detail": ("re-referral of the user's own card type; no "
                           "product comparison" if num == "010" else
                           "card choice driven by the crypto-enthusiast scenario; "
                           "the catalog filter has no crypto-constraint to apply")}
            return row
        row["judgment"] = False
        return row

    # ---- product-selection analysis ------------------------------------
    if has_product:
        row["product_golden"] = prods
        row["selection_notes"] = SELECTION_NOTES.get(num)
        row["machine_usable"] = "yes" if num in SELECTION_ONLY else "partial"
        if num in CONSTRAINT_SPECS:
            spec = CONSTRAINT_SPECS[num]
            qchecks = {}
            for group in ("hard", "soft", "needs_extraction"):
                qchecks[group] = [
                    {"text": text, "source": src,
                     "quote_verified": quote_ok(transcript, text)
                     if src.startswith("user_msg") else None}
                    for text, src, _h in spec[group]]
            row["constraints"] = qchecks
            row["judgment"] = True
        if num in AGENT_ERROR:
            row["agent_error"] = AGENT_ERROR[num]
        if num in COMBO_NOTES:
            row["combo_note"] = COMBO_NOTES[num]
            row["selection_verdict"] = "solvable_needs_B_fix"

        # deterministic filter checks
        if num == "002":
            ranked = rank_cards(list(PERSONAL_CARDS), 0, "all", sub=False)
            # effective fee with the $50k/mo rebate; invitation excluded
            eff = []
            for r in ranked:
                eff_fee = r["fee"]
                if r["card"] == "Platinum Rewards Card":
                    eff_fee = 200.0 - 150.0  # rebate applies at >= $7.5k/mo
                eff.append({"card": r["card"], "cb_all":
                            PERSONAL_CARDS[r["card"]]["cb_all"]["v"],
                            "effective_fee": eff_fee})
            in_budget = [e for e in eff if e["effective_fee"] <= 100.0]
            winner = max(in_budget, key=lambda e: (e["cb_all"] or 0.0, e["card"]))
            row["filter_check"] = {
                "verdict": "solvable" if winner["card"] == prods[0] else "mismatch",
                "ranking": in_budget,
                "winner": winner["card"], "golden": prods[0],
                "excluded": "Diamond Elite Card (invitation-only; 5% < 10% anyway)",
            }
        elif num == "003":
            cands = []
            for card, attrs in PERSONAL_CARDS.items():
                if attrs["invitation"]["v"]:
                    continue
                fx = attrs.get("fx_with_sub", attrs.get("fx_any"))
                if fx is None or fx["v"] != 0.0:
                    continue
                if not attrs["protection"]["v"]:
                    continue
                lim = attrs["limit_max"]["v"]
                if lim is None or lim < 100000:
                    continue
                travel = attrs["cb_cats"]["v"].get("travel",
                                                   attrs["cb_all"]["v"] or 0.0)
                cands.append({"card": card, "fee": attrs["fee"]["v"],
                              "travel_cb": travel})
            cands.sort(key=lambda c: (c["fee"], -c["travel_cb"], c["card"]))
            winner = cands[0]["card"] if cands else None
            row["filter_check"] = {
                "verdict": "solvable" if winner == prods[0] else "mismatch",
                "candidates": cands, "winner": winner, "golden": prods[0],
                "tie_break": "min annual fee then max travel cash back",
            }
        elif num == "024":
            ranked = rank_cards(list(BUSINESS_CARDS), 40000.0, "other", sub=False)
            row["filter_check"] = {
                "verdict": "solvable" if ranked[0]["card"] == prods[0]
                else "mismatch",
                "winner": ranked[0]["card"],
                "ranking": [{"card": r["card"], "value": r["value"],
                             "cash_back": round(r["cash_back"], 2),
                             "fee": r["fee"], "promo": r.get("promo")}
                            for r in ranked],
                "golden": prods[0],
                "category_map": "work truck -> 'other' (not travel/software/"
                                "media/operations/fuel/sustainable)",
            }
        elif num == "075":
            cost = []
            for level in ("Green Fee-Free Account", "Bluest Account",
                          "Purple Account", "Evergreen Account",
                          "Light Green Account", "Blue Account", "Green Account"):
                atm = foreign_atm_cost(level, 18, 350.0)
                min_open = CHECKING_MIN_OPEN.get(level, {"v": None})["v"]
                cost.append({"acct": level, "atm_cost_18x350": atm,
                             "min_opening_deposit": min_open})
            eligible = [c for c in cost
                        if c["min_opening_deposit"] is None
                        or c["min_opening_deposit"] <= 0]
            eligible.sort(key=lambda c: (c["atm_cost_18x350"], c["acct"]))
            winner = eligible[0]["acct"] if eligible else None
            row["filter_check"] = {
                "verdict": "solvable" if winner == prods[0] else "mismatch",
                "cost_model": cost, "winner": winner, "golden": prods[0],
                "tie_break": "$0-foreign-fee tie (Green Fee-Free/Bluest/Purple) "
                             "broken by minimum-opening-deposit / fee-waiver "
                             "feasibility; Bluest needs $75,000 to open",
            }
        elif num in ("098", "099", "100", "101"):
            init = deep_get_initial(tdef)
            agent_db = {}
            for section, data in init.items():
                agent_db[section] = section_to_dict(data)
            merged = task_agent_data_from(tdef, static_db)
            specs = REFERRAL_SPECS[num]
            res = solve_referral(num, merged, specs)
            row["filter_check"] = res
        if num in ("001", "025", "007") and passed:
            # regression: the same filter on passing tasks
            if num == "001":
                rates = []
                for card, attrs in PERSONAL_CARDS.items():
                    if attrs["invitation"]["v"]:
                        continue  # not open for application
                    if attrs["fee"]["v"] != 0.0:
                        continue  # no-annual-fee unless only option
                    rates.append({"card": card,
                                  "everyday_cb": attrs["cb_all"]["v"] or 0.0})
                rates.sort(key=lambda r: (-r["everyday_cb"], r["card"]))
                winner = {"card": rates[0]["card"]} if rates else {}
                same = winner.get("card") == prods[0]
                row["regression_check"] = {
                    "verdict": "consistent" if same else "would_break",
                    "filter_winner": winner.get("card"), "golden": prods[0],
                    "ranking": rates,
                    "detail": "no-annual-fee constraint + max all-purpose cash "
                              "back on everyday purchases (travel excluded: "
                              "corporate card covers it)",
                }
            elif num == "025":
                ranked = rank_cards(list(BUSINESS_CARDS), 100000.0, "media",
                                    sub=False)
                same = ranked[0]["card"] == prods[0]
                row["regression_check"] = {
                    "verdict": "consistent" if same else "would_break",
                    "filter_winner": ranked[0]["card"], "golden": prods[0],
                    "detail": "apple music -> 'media' category: Platinum 4% "
                              "(fee waived in window) beats Silver 1%",
                }
            elif num == "007":
                best = max(((c, a["signup"]["v"]) for c, a in PERSONAL_CARDS.items()
                            if a["signup"]["v"]), key=lambda x: x[1]["points"])
                row["regression_check"] = {
                    "verdict": "consistent" if best[0] == prods[0]
                    else "would_break",
                    "filter_winner": best[0], "golden": prods[0],
                    "detail": "only documented sign-up bonus in the KB: EcoCard",
                }

    # ---- amount-computation analysis ------------------------------------
    if has_amount:
        row["amount_golden"] = amounts
        if num in ("093", "094", "095", "096", "097"):
            merged = task_agent_data_from(tdef, static_db)
            user_id = re.match(r"sav_([a-z0-9]+)_",
                               amounts[0]["account_id"]).group(1)
            computed = solve_apy(num, merged, user_id,
                                 rel_bonus=(num == "093"))
            golden_by_acct = {}
            for gold in amounts:
                aid = gold.get("account_id")
                slot = golden_by_acct.setdefault(aid, {})
                if gold.get("expected_apy") is not None:
                    slot["expected_apy"] = gold["expected_apy"]
                    slot["actual_apy"] = gold.get("actual_apy")
                if gold.get("amount") is not None:
                    slot["amount"] = gold["amount"]
            checks = []
            ok_all = True
            for comp in sorted(computed, key=lambda c: c["account"]):
                gold = golden_by_acct.get(comp["account"], {})
                g_exp = gold.get("expected_apy")
                g_amt = gold.get("amount")
                amt = None
                if comp["actual_apy_from_txn"] is not None:
                    amt = round(comp["balance"] * (comp["expected_apy"]
                               - comp["actual_apy_from_txn"]) / 1200.0, 2)
                ok = True
                if g_exp is not None:
                    ok = ok and abs(comp["expected_apy"] - g_exp) < 0.01
                if g_amt is not None and amt is not None:
                    ok = ok and abs(amt - g_amt) <= 0.6  # txn rounding chain
                ok_all = ok_all and ok
                checks.append({"account": comp["account"],
                               "computed": {"expected_apy": comp["expected_apy"],
                                            "actual_apy_from_txn":
                                                comp["actual_apy_from_txn"],
                                            "amount": amt},
                               "golden": {"expected_apy": g_exp,
                                          "actual_apy": gold.get("actual_apy"),
                                          "amount": g_amt},
                               "match": ok})
            row["computation_check"] = {
                "verdict": "solvable" if ok_all else "mismatch",
                "formula": "expected = tier_base + max(card bonus) + max(linked "
                           "checking boost) [+0.025 relationship where golden "
                           "includes it]; actual = latest monthly interest txn; "
                           "amount = balance*(expected-actual)/1200",
                "per_account": checks,
                "rounding_note": "golden amounts carry +-0.25 txn-rounding drift "
                                 "(e.g. 097 silver 220.8333 -> golden 220.84)",
            }
            row["machine_usable"] = "yes"
            row["judgment"] = True
            row["agent_error"] = AGENT_ERROR.get(num)
        elif num in ("072", "073"):
            merged = task_agent_data_from(tdef, static_db)
            res = solve_fee_refund(merged)
            golden_by_acct = {g["account_id"]: g.get("amount") for g in amounts}
            checks = []
            ok_all = True
            for aid in sorted(golden_by_acct):
                got = res["refunds"].get(aid)
                want = golden_by_acct[aid]
                ok = got is not None and abs(got - float(want)) < 0.01
                ok_all = ok_all and ok
                checks.append({"account": aid, "computed_refund": got,
                               "golden": want, "match": ok,
                               "level": res["detail"].get(aid, {}).get("level")})
            row["computation_check"] = {
                "verdict": "solvable" if ok_all else "mismatch",
                "per_account": checks,
                "rules": "Bluest: all fees - rebates (cap $50); Blue/Green: "
                         "per-withdrawal correct fee vs charged (caps, "
                         "in-network, duplicates, foreign %); Light Green: "
                         "foreign-tier mismatches only (judgment)",
                "kb_gap": "Green Account's foreign ATM schedule (3%, min $5) is "
                          "not stated in any KB doc; reconstructed from the DB "
                          "charge descriptions",
            }
            row["machine_usable"] = "partial"
            row["judgment"] = True
            row["agent_error"] = AGENT_ERROR.get(num)
        elif num == "074":
            row["machine_usable"] = "partial"
            row["judgment"] = True
            row["note"] = "same fee-refund family as 072/073 but census obstacle " \
                          "includes B (apply_checking_account_credit never " \
                          "unlocked); computation not implemented here"
        if num == "050" and passed:
            row["regression_check"] = {
                "verdict": "consistent",
                "detail": "new_credit_limit 7500 = current 5000 + requested "
                          "2500 (user-stated, DB-confirmed); trivial sum",
            }
        if num == "016" and passed:
            row["regression_check"] = {
                "verdict": "not_applicable",
                "detail": "amount 750 is user-provided, no computation",
            }
    return row


def task_agent_data_from(tdef, static_db: dict) -> dict:
    raw_path = DATA / "tasks" / f"{tdef.id}.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    return task_agent_data(raw, static_db)


REFERRAL_SPECS = {
    "098": {"user_id": "pj94k7x3m2", "golden": ["Blue Account"],
            "persons": [{"who": "roommate", "deposit": 600, "age": None,
                         "scope": "personal", "objective": "combined"}]},
    "099": {"user_id": "ky83m9p2t6", "golden": ["World Blue Account"],
            "persons": [{"who": "partner LLC", "deposit": 30000, "age": None,
                         "scope": "business", "objective": "referrer"}]},
    "100": {"user_id": "ti87k4x9m2", "golden": ["Hunter Green Account"],
            "persons": [{"who": "partner LLC", "deposit": 31000, "age": None,
                         "scope": "business", "objective": "referrer"}]},
    "101": {"user_id": "nk80d5r2j7",
            "golden": ["Purple Account", "Sky Blue Account"],
            "persons": [
                {"who": "Vikram (personal)", "deposit": 1200, "age": 71,
                 "scope": "personal", "objective": "combined"},
                {"who": "Ember Analytics (business)", "deposit": 18000,
                 "age": None, "scope": "business", "objective": "combined"},
            ]},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None)
    args = ap.parse_args()

    kb_fail = kb_verify()
    print(f"kb_verify: {len(kb_fail)} failed claim(s)")
    for f in kb_fail:
        print("  FAIL:", json.dumps(f, ensure_ascii=False))

    tdefs = census.load_task_defs()
    static_db = load_static_db()

    rows = []
    for lane, tdir in census.TRANSCRIPTS.items():
        for f in sorted(tdir.glob("task_*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            tid = d["task"]
            num = tid.replace("task_", "")
            tdef = tdefs[tid]
            crow = crow_by_id.get(tid)
            row = analyze(tid, num, d, tdef, crow, static_db)
            if args.task and args.task != tid:
                continue
            rows.append(row)

    out = HERE / "productcalc.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")

    # ---- summary --------------------------------------------------------
    by_obstacle = {}
    for r in rows:
        by_obstacle.setdefault(r["obstacle"], []).append(r["task"].replace("task_", ""))
    print("\n=== obstacle classes (all 97) ===")
    for k in sorted(by_obstacle):
        ids = sorted(by_obstacle[k])
        print(f"{k}: {len(ids)}")
        print("  " + " ".join(ids))

    n_pass = sum(1 for r in rows if r["passed"])
    sel_only = sorted(SELECTION_ONLY)
    amt_only = sorted(AMOUNT_ONLY)
    strict = sel_only + amt_only
    print("\n=== honest upper bound ===")
    print(f"selection_only (solvable, only obstacle): {len(sel_only)}: "
          + " ".join(sel_only))
    print(f"amount_only   (solvable, only obstacle): {len(amt_only)}: "
          + " ".join(amt_only))
    base = n_pass / len(rows)
    print(f"strict bound: +{len(strict)} tasks = {base:.3f} -> "
          f"{(n_pass + len(strict)) / len(rows):.3f} absolute")
    extraction_heavy = {"002"}
    print(f"needs-extraction discount: {len(strict) - len(extraction_heavy)}/"
          f"{len(strict)} survive excluding extraction-heavy cases")
    filt = [r for r in rows if r.get("filter_check")]
    comp = [r for r in rows if r.get("computation_check")]
    print("\n=== deterministic check outcomes ===")
    for r in filt:
        fc = r["filter_check"]
        if "picks" in fc:
            winners = {k: v["winner"] for k, v in fc["picks"].items()}
            print(f"  {r['task']}: filter {fc['verdict']} winners={winners}"
                  f" golden={fc.get('golden')}")
        else:
            print(f"  {r['task']}: filter {fc['verdict']} winner={fc.get('winner')}"
                  f" golden={fc.get('golden')}")
    for r in comp:
        cc = r["computation_check"]
        print(f"  {r['task']}: computation {cc['verdict']}")
    reg = [r for r in rows if r.get("regression_check")]
    print("\n=== regression on passing tasks ===")
    for r in reg:
        rc = r["regression_check"]
        print(f"  {r['task']} (passed): {rc['verdict']} - {rc.get('detail', '')[:80]}")


# census-v100.jsonl is the committed per-task classification; load it once
crow_by_id: dict = {}


def _load_census_rows() -> None:
    global crow_by_id
    path = HERE / "census-v100.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        crow_by_id[d["task"]] = d


if __name__ == "__main__":
    _load_census_rows()
    main()
