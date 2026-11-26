"""Automated verification tests for PharmaGuard KG inference engine."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference_engine import analyze_prescription


def test_warfarin_ibuprofen_demo() -> None:
    res = analyze_prescription(
        conditions=["Diabetes", "Stomach Ulcer"],
        current_drugs=["warfarin"],
        new_drug="ibuprofen",
    )
    assert res["verdict"] == "Critical Contraindication", f"Unexpected verdict: {res['verdict']}"
    assert len(res["ddi_alerts"]) >= 1, "Expected Warfarin-Ibuprofen DDI alert"
    assert len(res["contraindications"]) >= 1, "Expected NSAIDs-Stomach Ulcer contraindication"
    alt_ids = [a["drug_id"] for a in res["alternatives"]]
    assert "acetaminophen" in alt_ids, f"Expected acetaminophen (Paracetamol) in alternatives, got {alt_ids}"
    print("[PASS] Scenario 1 (Warfarin + Ibuprofen + Stomach Ulcer -> Critical + Acetaminophen/Paracetamol)")


def test_cumulative_toxicity() -> None:
    res = analyze_prescription(
        conditions=[],
        current_drugs=["acetaminophen"],
        new_drug="atorvastatin",
    )
    organs = {t["organ"] for t in res["cumulative_toxicities"]}
    assert len(res["cumulative_toxicities"]) >= 1, "Expected shared adverse effects"
    print(f"[PASS] Scenario 2 (Cumulative toxicity detected, organs={sorted(organs)})")


def test_safe_prescription() -> None:
    res = analyze_prescription(
        conditions=["Acne"],
        current_drugs=[],
        new_drug="acetaminophen",
    )
    assert res["verdict"] == "Safe", f"Unexpected verdict: {res['verdict']}"
    print("[PASS] Scenario 3 (Safe prescription verified)")


if __name__ == "__main__":
    test_warfarin_ibuprofen_demo()
    test_cumulative_toxicity()
    test_safe_prescription()
    print("\nAll automated inference tests passed!")
