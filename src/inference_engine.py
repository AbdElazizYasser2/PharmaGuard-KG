"""Cypher-backed multi-hop inference engine for PharmaGuard KG.

The Cypher queries (IR-01 .. IR-05) find the facts in the graph; the Python
functions below turn those facts into a verdict (DR-01 .. DR-05) and into the
small subgraph the web app draws.
"""

from __future__ import annotations

from typing import Any

from src.db import run_read

CRITICAL = "Critical Contraindication"
WARNING = "Moderate Warning"
SAFE = "Safe"

# IR-01: direct drug-drug interaction. INTERACTS_WITH is stored once per pair,
# so the pattern is matched without a direction.
DDI_QUERY = """
MATCH (new:Drug {drug_id: $new_drug})-[r:INTERACTS_WITH]-(cur:Drug)
WHERE cur.drug_id IN $current_drugs
RETURN cur.drug_id AS other_drug_id,
       cur.name AS other_drug_name,
       r.severity AS severity,
       r.description AS description
ORDER BY CASE r.severity WHEN 'Critical' THEN 0 ELSE 1 END, cur.name
"""

# IR-02 (direct) and IR-03 (inherited through the drug's class).
CONTRA_QUERY = """
MATCH (new:Drug {drug_id: $new_drug})-[r:CONTRAINDICATED_FOR]->(c:MedicalCondition)
WHERE c.name IN $conditions
RETURN c.name AS condition, null AS via_class, r.reason AS reason
UNION
MATCH (new:Drug {drug_id: $new_drug})-[:BELONGS_TO]->(dc:DrugClass)
      -[r:CONTRAINDICATED_FOR]->(c:MedicalCondition)
WHERE c.name IN $conditions
RETURN c.name AS condition, dc.name AS via_class, r.reason AS reason
"""

# IR-04: the new drug and a current drug share an adverse effect.
CUMULATIVE_TOX_QUERY = """
MATCH (new:Drug {drug_id: $new_drug})-[:HAS_ADVERSE_EFFECT]->(se:SideEffect)
      <-[:HAS_ADVERSE_EFFECT]-(cur:Drug)
WHERE cur.drug_id IN $current_drugs
RETURN cur.drug_id AS other_drug_id,
       cur.name AS other_drug_name,
       se.name AS side_effect,
       se.organ AS organ
ORDER BY se.organ, se.name, cur.name
"""

# IR-05: drugs that treat the same condition and pass the exclusion criteria.
# One row per alternative, however many conditions it shares with the new drug.
ALTERNATIVES_QUERY = """
MATCH (new:Drug {drug_id: $new_drug})-[:TREATS]->(cond:MedicalCondition)<-[:TREATS]-(alt:Drug)
WHERE alt.drug_id <> new.drug_id
  AND NOT alt.drug_id IN $current_drugs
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
WITH alt, collect(DISTINCT cond.name) AS treats
WITH alt, treats,
     COUNT {
         MATCH (alt)-[mod:INTERACTS_WITH]-(cur:Drug)
         WHERE cur.drug_id IN $current_drugs AND mod.severity = 'Moderate'
     } AS moderate_interactions,
     CASE WHEN alt.drug_id CONTAINS '/' THEN 1 ELSE 0 END AS combo_rank,
     CASE WHEN alt.source = 'Both' THEN 0 ELSE 1 END AS coverage_rank,
     CASE WHEN alt.rx_otc IN ['OTC', 'Rx/OTC'] THEN 0 ELSE 1 END AS otc_rank
ORDER BY combo_rank, coverage_rank, otc_rank, moderate_interactions, alt.name
LIMIT 10
RETURN alt.drug_id AS drug_id,
       alt.name AS name,
       alt.aliases AS aliases,
       alt.rx_otc AS rx_otc,
       treats AS treats,
       moderate_interactions AS moderate_interactions
"""


def get_drug_options() -> list[dict[str, str]]:
    """Return all drugs sorted by name for UI selectors."""
    return run_read(
        "MATCH (d:Drug) RETURN d.drug_id AS drug_id, d.name AS name, d.aliases AS aliases "
        "ORDER BY toLower(d.name)"
    )


def get_condition_options() -> list[str]:
    """Return all medical conditions sorted alphabetically."""
    rows = run_read("MATCH (c:MedicalCondition) RETURN c.name AS name ORDER BY toLower(c.name)")
    return [r["name"] for r in rows]


def get_drug_info(drug_id: str) -> dict[str, Any] | None:
    """Return metadata, classes and treated conditions for a single drug."""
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


def get_drug_names(drug_ids: list[str]) -> dict[str, str]:
    """Map drug_id -> display name for the ids that exist in the graph."""
    rows = run_read(
        "MATCH (d:Drug) WHERE d.drug_id IN $ids RETURN d.drug_id AS drug_id, d.name AS name",
        {"ids": drug_ids},
    )
    return {r["drug_id"]: r["name"] for r in rows}


def decide_verdict(
    ddi_alerts: list[dict[str, Any]],
    contraindications: list[dict[str, Any]],
    cumulative_toxicities: list[dict[str, Any]],
) -> str:
    """Apply the risk assessment rules DR-01 .. DR-05 to the graph findings."""
    if any(a["severity"] == "Critical" for a in ddi_alerts) or contraindications:
        return CRITICAL
    if ddi_alerts or cumulative_toxicities:
        return WARNING
    return SAFE


def triggered_rules(result: dict[str, Any]) -> set[str]:
    """Return the ids of the inference (IR) and verdict (DR) rules that fired."""
    ddis = result["ddi_alerts"]
    contras = result["contraindications"]
    tox = result["cumulative_toxicities"]
    critical_ddi = any(d["severity"] == "Critical" for d in ddis)

    fired: set[str] = set()
    if ddis:
        fired.add("IR-01")
    if any(not c["via_class"] for c in contras):
        fired.add("IR-02")
    if any(c["via_class"] for c in contras):
        fired.add("IR-03")
    if tox:
        fired.add("IR-04")
    if result["alternatives"]:
        fired.add("IR-05")

    if critical_ddi:
        fired.add("DR-01")
    if contras:
        fired.add("DR-02")
    if ddis and not critical_ddi and not contras:
        fired.add("DR-03")
    if tox and not ddis and not contras:
        fired.add("DR-04")
    if not (ddis or contras or tox):
        fired.add("DR-05")
    return fired


def _build_subgraph(
    conditions: list[str],
    current_names: dict[str, str],
    new_drug: dict[str, Any],
    ddi_alerts: list[dict[str, Any]],
    contraindications: list[dict[str, Any]],
    cumulative_toxicities: list[dict[str, Any]],
) -> dict[str, list[dict[str, str]]]:
    """Build the deduplicated nodes and edges that explain the verdict."""
    nodes: dict[str, dict[str, str]] = {}
    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_node(nid: str, label: str, ntype: str) -> None:
        nodes.setdefault(nid, {"id": nid, "label": label, "type": ntype})

    def add_edge(src: str, dst: str, label: str, kind: str = "context") -> None:
        key = (src, dst, label)
        if key not in seen_edges:
            seen_edges.add(key)
            edges.append({"source": src, "target": dst, "label": label, "kind": kind})

    add_node("patient", "Patient", "Patient")
    new_id = f"drug:{new_drug['drug_id']}"
    add_node(new_id, new_drug["name"], "NewDrug")

    for drug_id, name in current_names.items():
        add_node(f"drug:{drug_id}", name, "CurrentDrug")
        add_edge("patient", f"drug:{drug_id}", "TAKES")

    for cond in conditions:
        add_node(f"cond:{cond}", cond, "MedicalCondition")
        add_edge("patient", f"cond:{cond}", "DIAGNOSED_WITH")

    for ddi in ddi_alerts:
        kind = "critical" if ddi["severity"] == "Critical" else "moderate"
        add_edge(new_id, f"drug:{ddi['other_drug_id']}", f"INTERACTS_WITH ({ddi['severity']})", kind)

    for contra in contraindications:
        cond_id = f"cond:{contra['condition']}"
        if contra["via_class"]:
            cls_id = f"class:{contra['via_class']}"
            add_node(cls_id, contra["via_class"], "DrugClass")
            add_edge(new_id, cls_id, "BELONGS_TO")
            add_edge(cls_id, cond_id, "CONTRAINDICATED_FOR", "critical")
        else:
            add_edge(new_id, cond_id, "CONTRAINDICATED_FOR", "critical")

    for tox in cumulative_toxicities:
        se_id = f"se:{tox['side_effect']}"
        add_node(se_id, tox["side_effect"], "SideEffect")
        add_edge(new_id, se_id, "HAS_ADVERSE_EFFECT", "moderate")
        add_edge(f"drug:{tox['other_drug_id']}", se_id, "HAS_ADVERSE_EFFECT", "moderate")

    return {"nodes": list(nodes.values()), "edges": edges}


def analyze_prescription(
    conditions: list[str], current_drugs: list[str], new_drug: str
) -> dict[str, Any]:
    """Check a new prescription against a patient's conditions and current drugs.

    Returns the verdict, the findings behind it, safer alternatives and the
    explanation subgraph. Raises ValueError if the new drug is not in the graph.
    """
    new_id = new_drug.lower().strip()
    info = get_drug_info(new_id)
    if info is None:
        raise ValueError(f"Unknown drug: {new_drug!r}")

    # A drug cannot interact with itself, so the new drug is dropped from the
    # current list; ids that are not in the graph are reported back as ignored.
    requested = list(dict.fromkeys(d.lower().strip() for d in current_drugs))
    requested = [d for d in requested if d and d != new_id]
    current_names = get_drug_names(requested)
    current_ids = [d for d in requested if d in current_names]

    params = {"conditions": list(conditions), "current_drugs": current_ids, "new_drug": new_id}

    ddi_alerts = run_read(DDI_QUERY, params) if current_ids else []
    contraindications = run_read(CONTRA_QUERY, params) if conditions else []
    cumulative_toxicities = run_read(CUMULATIVE_TOX_QUERY, params) if current_ids else []
    alternatives = run_read(ALTERNATIVES_QUERY, params)

    result = {
        "verdict": decide_verdict(ddi_alerts, contraindications, cumulative_toxicities),
        "new_drug": info,
        "conditions": list(conditions),
        "current_drugs": [{"drug_id": d, "name": current_names[d]} for d in current_ids],
        "ignored_drugs": [d for d in requested if d not in current_names],
        "ddi_alerts": ddi_alerts,
        "contraindications": contraindications,
        "cumulative_toxicities": cumulative_toxicities,
        "alternatives": alternatives,
        "subgraph": _build_subgraph(
            list(conditions),
            {d: current_names[d] for d in current_ids},
            info,
            ddi_alerts,
            contraindications,
            cumulative_toxicities,
        ),
    }
    result["triggered_rules"] = sorted(triggered_rules(result))
    return result
