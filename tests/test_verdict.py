"""Unit tests for the verdict rules DR-01 .. DR-05 (no database needed)."""

import pytest

from src.inference_engine import CRITICAL, SAFE, WARNING, decide_verdict, triggered_rules

CRIT_DDI = {"severity": "Critical"}
MOD_DDI = {"severity": "Moderate"}
DIRECT = {"condition": "Pregnancy", "via_class": None}
INHERITED = {"condition": "Stomach Ulcer", "via_class": "Nonsteroidal anti-inflammatory drugs"}
TOX = {"side_effect": "Hepatotoxicity (Liver)", "organ": "Liver"}


@pytest.mark.parametrize(
    ("ddis", "contras", "tox", "verdict", "rule"),
    [
        ([CRIT_DDI], [], [], CRITICAL, "DR-01"),
        ([], [DIRECT], [], CRITICAL, "DR-02"),
        ([MOD_DDI], [INHERITED], [TOX], CRITICAL, "DR-02"),
        ([MOD_DDI], [], [TOX], WARNING, "DR-03"),
        ([], [], [TOX], WARNING, "DR-04"),
        ([], [], [], SAFE, "DR-05"),
    ],
)
def test_verdict_rules(ddis, contras, tox, verdict, rule):
    assert decide_verdict(ddis, contras, tox) == verdict
    result = {"ddi_alerts": ddis, "contraindications": contras, "cumulative_toxicities": tox, "alternatives": []}
    assert rule in triggered_rules(result)


def test_direct_and_inherited_contraindications_fire_different_rules():
    base = {"ddi_alerts": [], "cumulative_toxicities": [], "alternatives": []}
    assert "IR-02" in triggered_rules({**base, "contraindications": [DIRECT]})
    assert "IR-03" not in triggered_rules({**base, "contraindications": [DIRECT]})
    assert "IR-03" in triggered_rules({**base, "contraindications": [INHERITED]})


def test_exactly_one_verdict_rule_explains_a_non_critical_result():
    result = {"ddi_alerts": [MOD_DDI], "contraindications": [], "cumulative_toxicities": [TOX], "alternatives": []}
    assert {r for r in triggered_rules(result) if r.startswith("DR-")} == {"DR-03"}
