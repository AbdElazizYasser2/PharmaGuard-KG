"""Cypher-backed multi-hop inference engine for PharmaGuard KG."""

from __future__ import annotations

from typing import Any

from src.db import run_read

DDI_QUERY = """
MATCH (new:Drug {drug_id: $new_drug})-[r:INTERACTS_WITH]-(cur:Drug)
WHERE cur.drug_id IN $current_drugs
RETURN cur.drug_id AS other_drug_id,
       cur.name AS other_drug_name,
       r.severity AS severity,
       r.description AS description
"""

CONTRA_QUERY = """
MATCH (new:Drug {drug_id: $new_drug})
OPTIONAL MATCH (new)-[r1:CONTRAINDICATED_FOR]->(c1:MedicalCondition)
WHERE c1.name IN $conditions
OPTIONAL MATCH (new)-[:BELONGS_TO]->(dc:DrugClass)-[r2:CONTRAINDICATED_FOR]->(c2:MedicalCondition)
WHERE c2.name IN $conditions
WITH collect(DISTINCT {condition: c1.name, via_class: null, reason: r1.reason}) AS direct_c,
     collect(DISTINCT {condition: c2.name, via_class: dc.name, reason: r2.reason}) AS class_c
UNWIND (direct_c + class_c) AS item
WITH item WHERE item.condition IS NOT NULL
RETURN item.condition AS condition, item.via_class AS via_class, item.reason AS reason
"""

CUMULATIVE_TOX_QUERY = """
MATCH (new:Drug {drug_id: $new_drug})-[:HAS_ADVERSE_EFFECT]->(se:SideEffect)<-[:HAS_ADVERSE_EFFECT]-(cur:Drug)
WHERE cur.drug_id IN $current_drugs
RETURN cur.drug_id AS other_drug_id,
       cur.name AS other_drug_name,
       se.name AS side_effect,
       se.organ AS organ
"""

ALTERNATIVES_QUERY = """
MATCH (new:Drug {drug_id: $new_drug})-[:TREATS]->(target_cond:MedicalCondition)<-[:TREATS]-(alt:Drug)
WHERE alt.drug_id <> new.drug_id
  AND NOT (alt.drug_id IN $current_drugs)
  AND NOT EXISTS {
      MATCH (alt)-[r:INTERACTS_WITH]-(cur:Drug)
      WHERE cur.drug_id IN $current_drugs AND r.severity = 'Critical'
  }
  AND NOT EXISTS {
      MATCH (alt)-[:CONTRAINDICATED_FOR]->(c:MedicalCondition)
      WHERE c.name IN $conditions
  }
  AND NOT EXISTS {
      MATCH (alt)-[:BELONGS_TO]->(:DrugClass)-[:CONTRAINDICATED_FOR]->(c:MedicalCondition)
      WHERE c.name IN $conditions
  }
OPTIONAL MATCH (alt)-[mod:INTERACTS_WITH]-(cur:Drug)
WHERE cur.drug_id IN $current_drugs AND mod.severity = 'Moderate'
WITH alt, target_cond, count(mod) AS mod_count,
     CASE WHEN alt.drug_id CONTAINS '/' THEN 1 ELSE 0 END AS is_combo,
     CASE WHEN alt.rx_otc IN ['OTC', 'Rx/OTC'] THEN 0 ELSE 1 END AS is_otc,
     CASE WHEN alt.source = 'Both' THEN 0 ELSE 1 END AS has_ddi_coverage
ORDER BY is_combo ASC, has_ddi_coverage ASC, is_otc ASC, mod_count ASC, alt.name ASC
RETURN alt.drug_id AS drug_id,
       alt.name AS name,
       alt.aliases AS aliases,
       target_cond.name AS treats_condition,
       CASE WHEN mod_count > 0 THEN 'Use at controlled dose with monitoring' ELSE 'No known interaction' END AS note
LIMIT 10
"""


def get_drug_options() -> list[dict[str, str]]:
    """Return all drugs sorted by name for UI selectors."""
    return run_read(
        "MATCH (d:Drug) RETURN d.drug_id AS drug_id, d.name AS name, d.aliases AS aliases ORDER BY d.name"
    )


def get_condition_options() -> list[str]:
    """Return all medical conditions sorted alphabetically."""
    rows = run_read("MATCH (c:MedicalCondition) RETURN c.name AS name ORDER BY c.name")
    return [r["name"] for r in rows]


def get_drug_info(drug_id: str) -> dict[str, Any] | None:
    """Return metadata and classes for a single drug."""
    rows = run_read(
        """
        MATCH (d:Drug {drug_id: $drug_id})
        OPTIONAL MATCH (d)-[:BELONGS_TO]->(dc:DrugClass)
        OPTIONAL MATCH (d)-[:TREATS]->(mc:MedicalCondition)
        RETURN d.drug_id AS drug_id, d.name AS name, d.aliases AS aliases,
               d.rx_otc AS rx_otc, d.pregnancy_category AS pregnancy_category,
               collect(DISTINCT dc.name) AS classes,
               collect(DISTINCT mc.name) AS treats
        """,
        {"drug_id": drug_id},
    )
    return rows[0] if rows else None


def _build_subgraph(
    conditions: list[str],
    current_drugs: list[str],
    new_drug: str,
    ddi_alerts: list[dict[str, Any]],
    contraindications: list[dict[str, Any]],
    cumulative_toxicities: list[dict[str, Any]],
) -> dict[str, list[dict[str, str]]]:
    """Build deduplicated nodes and edges for interactive graph visualization."""
    nodes: dict[str, dict[str, str]] = {}
    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_node(nid: str, label: str, ntype: str) -> None:
        if nid not in nodes:
            nodes[nid] = {"id": nid, "label": label, "type": ntype}

    def add_edge(src: str, dst: str, label: str) -> None:
        key = (src, dst, label)
        if key not in seen_edges:
            seen_edges.add(key)
            edges.append({"source": src, "target": dst, "label": label})

    add_node("patient", "Patient", "Patient")
    new_node_id = f"drug:{new_drug}"
    add_node(new_node_id, new_drug.title(), "NewDrug")

    for cur in current_drugs:
        cid = f"drug:{cur}"
        add_node(cid, cur.title(), "CurrentDrug")
        add_edge("patient", cid, "TAKES_DRUG")

    for cond in conditions:
        cond_id = f"cond:{cond}"
        add_node(cond_id, cond, "MedicalCondition")
        add_edge("patient", cond_id, "DIAGNOSED_WITH")

    for ddi in ddi_alerts:
        other_id = f"drug:{ddi['other_drug_id']}"
        add_node(other_id, ddi["other_drug_name"], "CurrentDrug")
        add_edge(new_node_id, other_id, f"INTERACTS_WITH ({ddi['severity']})")

    for contra in contraindications:
        cond_id = f"cond:{contra['condition']}"
        add_node(cond_id, contra["condition"], "MedicalCondition")
        if contra["via_class"]:
            cls_id = f"class:{contra['via_class']}"
            add_node(cls_id, contra["via_class"], "DrugClass")
            add_edge(new_node_id, cls_id, "BELONGS_TO")
            add_edge(cls_id, cond_id, "CONTRAINDICATED_FOR")
        else:
            add_edge(new_node_id, cond_id, "CONTRAINDICATED_FOR")

    for tox in cumulative_toxicities:
        se_id = f"se:{tox['side_effect']}"
        other_id = f"drug:{tox['other_drug_id']}"
        add_node(se_id, f"{tox['side_effect']} [{tox['organ']}]", "SideEffect")
        add_edge(new_node_id, se_id, "HAS_ADVERSE_EFFECT")
        add_edge(other_id, se_id, "HAS_ADVERSE_EFFECT")

    return {"nodes": list(nodes.values()), "edges": edges}


def analyze_prescription(
    conditions: list[str], current_drugs: list[str], new_drug: str
) -> dict[str, Any]:
    """Run all Cypher inference rules and return verdict, explanations, alternatives, and subgraph."""
    params = {
        "conditions": conditions,
        "current_drugs": [d.lower().strip() for d in current_drugs],
        "new_drug": new_drug.lower().strip(),
    }

    ddi_alerts = run_read(DDI_QUERY, params) if params["current_drugs"] else []
    contraindications = run_read(CONTRA_QUERY, params) if params["conditions"] else []
    cumulative_toxicities = run_read(CUMULATIVE_TOX_QUERY, params) if params["current_drugs"] else []
    alternatives = run_read(ALTERNATIVES_QUERY, params)

    has_critical_ddi = any(a["severity"] == "Critical" for a in ddi_alerts)
    has_any_ddi = len(ddi_alerts) > 0
    has_contra = len(contraindications) > 0
    has_cum_tox = len(cumulative_toxicities) > 0

    if has_critical_ddi or has_contra:
        verdict = "Critical Contraindication"
    elif has_any_ddi or has_cum_tox:
        verdict = "Moderate Warning"
    else:
        verdict = "Safe"

    subgraph = _build_subgraph(
        conditions,
        params["current_drugs"],
        params["new_drug"],
        ddi_alerts,
        contraindications,
        cumulative_toxicities,
    )

    return {
        "verdict": verdict,
        "new_drug": get_drug_info(params["new_drug"]),
        "ddi_alerts": ddi_alerts,
        "contraindications": contraindications,
        "cumulative_toxicities": cumulative_toxicities,
        "alternatives": alternatives,
        "subgraph": subgraph,
    }
