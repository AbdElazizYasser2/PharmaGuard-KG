"""End-to-end inference tests against the loaded Neo4j graph."""

import pytest

from src.db import run_read
from src.inference_engine import CRITICAL, SAFE, WARNING, analyze_prescription

pytestmark = [pytest.mark.db, pytest.mark.usefixtures("graph")]


def test_warfarin_ibuprofen_ulcer_is_critical():
    res = analyze_prescription(["Diabetes", "Stomach Ulcer"], ["warfarin"], "ibuprofen")

    assert res["verdict"] == CRITICAL
    assert [(d["other_drug_id"], d["severity"]) for d in res["ddi_alerts"]] == [("warfarin", "Critical")]
    assert {(c["condition"], c["via_class"]) for c in res["contraindications"]} == {
        ("Stomach Ulcer", "Nonsteroidal anti-inflammatory drugs")
    }
    assert {"IR-01", "IR-03", "DR-01", "DR-02"} <= set(res["triggered_rules"])


def test_alternatives_respect_every_exclusion_rule():
    conditions, current = ["Diabetes", "Stomach Ulcer"], ["warfarin"]
    res = analyze_prescription(conditions, current, "ibuprofen")
    alt_ids = [a["drug_id"] for a in res["alternatives"]]

    assert alt_ids, "expected at least one alternative for a pain drug"
    assert len(alt_ids) == len(set(alt_ids)) <= 10, "alternatives must be unique and capped at 10"
    assert "ibuprofen" not in alt_ids and "warfarin" not in alt_ids
    # The dataset records an anticoagulant interaction between warfarin and
    # acetaminophen, so the engine must not offer it to a warfarin patient.
    assert "acetaminophen" not in alt_ids

    unsafe = run_read(
        """
        MATCH (alt:Drug) WHERE alt.drug_id IN $alts
        AND ( EXISTS { MATCH (alt)-[r:INTERACTS_WITH]-(c:Drug)
                       WHERE c.drug_id IN $current AND r.severity = 'Critical' }
           OR EXISTS { MATCH (alt)-[:CONTRAINDICATED_FOR]->(m:MedicalCondition) WHERE m.name IN $conditions }
           OR EXISTS { MATCH (alt)-[:BELONGS_TO]->(:DrugClass)-[:CONTRAINDICATED_FOR]->(m:MedicalCondition)
                       WHERE m.name IN $conditions } )
        RETURN alt.drug_id AS drug_id
        """,
        {"alts": alt_ids, "current": current, "conditions": conditions},
    )
    assert unsafe == []


def test_shared_adverse_effects_give_a_warning():
    res = analyze_prescription([], ["acetaminophen"], "atorvastatin")

    assert res["verdict"] == WARNING
    assert "Liver" in {t["organ"] for t in res["cumulative_toxicities"]}
    assert "IR-04" in res["triggered_rules"]


def test_no_findings_is_safe():
    res = analyze_prescription(["Acne"], [], "acetaminophen")

    assert res["verdict"] == SAFE
    assert res["triggered_rules"] == ["DR-05", "IR-05"]
    assert not res["subgraph"]["edges"] or all(e["kind"] == "context" for e in res["subgraph"]["edges"])


@pytest.mark.parametrize(
    ("condition", "drug", "drug_class"),
    [
        ("Asthma", "propranolol", "Non-cardioselective beta blockers"),
        ("Liver Disease", "atorvastatin", "Statins"),
        ("Chronic Kidney Disease", "metformin", "Non-sulfonylureas"),
        ("Pregnancy", "losartan", "Angiotensin receptor blockers"),
    ],
)
def test_class_contraindications_that_used_to_be_dropped(condition, drug, drug_class):
    res = analyze_prescription([condition], [], drug)

    assert res["verdict"] == CRITICAL
    assert (condition, drug_class) in {(c["condition"], c["via_class"]) for c in res["contraindications"]}


def test_inputs_are_normalised():
    res = analyze_prescription([], [" Warfarin ", "warfarin", "ibuprofen", "not-a-drug"], "IBUPROFEN")

    assert res["new_drug"]["drug_id"] == "ibuprofen"
    assert [d["drug_id"] for d in res["current_drugs"]] == ["warfarin"], "duplicates and the new drug are dropped"
    assert res["ignored_drugs"] == ["not-a-drug"]


def test_unknown_new_drug_is_rejected():
    with pytest.raises(ValueError, match="Unknown drug"):
        analyze_prescription([], [], "definitely-not-a-drug")


def test_subgraph_edges_only_reference_existing_nodes():
    res = analyze_prescription(["Stomach Ulcer"], ["warfarin", "acetaminophen"], "ibuprofen")
    node_ids = {n["id"] for n in res["subgraph"]["nodes"]}

    assert all(e["source"] in node_ids and e["target"] in node_ids for e in res["subgraph"]["edges"])
    assert {n["label"] for n in res["subgraph"]["nodes"] if n["type"] == "NewDrug"} == {"Ibuprofen"}
