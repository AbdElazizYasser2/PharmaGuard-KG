"""Bulk-load the processed CSVs into Neo4j using constraints and batched MERGE.

Usage:
    python scripts/02_load_neo4j.py           # upsert into the existing graph
    python scripts/02_load_neo4j.py --reset   # wipe the graph first (use after re-cleaning)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from neo4j import RoutingControl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.db import NEO4J_DATABASE, NEO4J_URI, close_driver, get_driver  # noqa: E402

DATA_DIR = ROOT / "data/processed"
CONSTRAINTS_PATH = ROOT / "cypher/schema_constraints.cypher"


def reset_graph(driver) -> None:
    """Delete every node and relationship, a batch at a time so memory stays bounded."""
    while True:
        records, _, _ = driver.execute_query(
            "MATCH (n) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS deleted",
            database_=NEO4J_DATABASE,
            routing_=RoutingControl.WRITE,
        )
        if records[0]["deleted"] == 0:
            break
    print("Cleared existing graph.")


def run_batched(driver, query: str, records: list[dict], batch_size: int = 5000, label: str = "") -> None:
    """Execute a parameterized UNWIND write query in batches."""
    total = len(records)
    for start in range(0, total, batch_size):
        batch = records[start : start + batch_size]
        driver.execute_query(
            query,
            parameters_={"batch": batch},
            database_=NEO4J_DATABASE,
            routing_=RoutingControl.WRITE,
        )
    print(f"Loaded {total} {label}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reset", action="store_true", help="delete the existing graph before loading")
    args = parser.parse_args()

    driver = get_driver()
    try:
        driver.verify_connectivity()
    except Exception as exc:
        raise SystemExit(f"Cannot reach Neo4j at {NEO4J_URI}: {exc}") from exc

    if args.reset:
        reset_graph(driver)

    # 1. Apply schema constraints and indexes
    for stmt in CONSTRAINTS_PATH.read_text(encoding="utf-8").split(";"):
        stmt = stmt.strip()
        if stmt:
            driver.execute_query(stmt, database_=NEO4J_DATABASE, routing_=RoutingControl.WRITE)
    print("Applied schema constraints and indexes.")

    # 2. Load Nodes
    drugs = pd.read_csv(DATA_DIR / "drugs.csv").fillna("").to_dict("records")
    run_batched(
        driver,
        """
        UNWIND $batch AS row
        MERGE (d:Drug {drug_id: row.drug_id})
        SET d.name = row.name,
            d.generic_name = row.generic_name,
            d.aliases = row.aliases,
            d.rx_otc = row.rx_otc,
            d.pregnancy_category = row.pregnancy_category,
            d.alcohol = row.alcohol,
            d.source = row.source
        """,
        drugs,
        label="Drug nodes",
    )

    classes = pd.read_csv(DATA_DIR / "drug_classes.csv").fillna("").to_dict("records")
    run_batched(
        driver,
        "UNWIND $batch AS row MERGE (:DrugClass {name: row.name})",
        classes,
        label="DrugClass nodes",
    )

    conditions = pd.read_csv(DATA_DIR / "conditions.csv").fillna("").to_dict("records")
    run_batched(
        driver,
        "UNWIND $batch AS row MERGE (:MedicalCondition {name: row.name})",
        conditions,
        label="MedicalCondition nodes",
    )

    side_effects = pd.read_csv(DATA_DIR / "side_effects.csv").fillna("").to_dict("records")
    run_batched(
        driver,
        """
        UNWIND $batch AS row
        MERGE (s:SideEffect {name: row.name})
        SET s.organ = row.organ
        """,
        side_effects,
        label="SideEffect nodes",
    )

    # 3. Load Relationships
    belongs = pd.read_csv(DATA_DIR / "drug_belongs_to_class.csv").fillna("").to_dict("records")
    run_batched(
        driver,
        """
        UNWIND $batch AS row
        MATCH (d:Drug {drug_id: row.drug_id})
        MATCH (c:DrugClass {name: row.class_name})
        MERGE (d)-[:BELONGS_TO]->(c)
        """,
        belongs,
        label="BELONGS_TO edges",
    )

    treats = pd.read_csv(DATA_DIR / "drug_treats_condition.csv").fillna("").to_dict("records")
    run_batched(
        driver,
        """
        UNWIND $batch AS row
        MATCH (d:Drug {drug_id: row.drug_id})
        MATCH (c:MedicalCondition {name: row.condition})
        MERGE (d)-[:TREATS]->(c)
        """,
        treats,
        label="TREATS edges",
    )

    has_se = pd.read_csv(DATA_DIR / "drug_has_side_effect.csv").fillna("").to_dict("records")
    run_batched(
        driver,
        """
        UNWIND $batch AS row
        MATCH (d:Drug {drug_id: row.drug_id})
        MATCH (s:SideEffect {name: row.side_effect})
        MERGE (d)-[:HAS_ADVERSE_EFFECT]->(s)
        """,
        has_se,
        label="HAS_ADVERSE_EFFECT edges",
    )

    contras = pd.read_csv(DATA_DIR / "contraindications.csv").fillna("").to_dict("records")
    class_contras = [r for r in contras if r["target_type"] == "DrugClass"]
    drug_contras = [r for r in contras if r["target_type"] == "Drug"]

    run_batched(
        driver,
        """
        UNWIND $batch AS row
        MATCH (dc:DrugClass {name: row.source_name})
        MATCH (c:MedicalCondition {name: row.condition})
        MERGE (dc)-[r:CONTRAINDICATED_FOR]->(c)
        SET r.reason = row.reason
        """,
        class_contras,
        label="DrugClass CONTRAINDICATED_FOR edges",
    )
    run_batched(
        driver,
        """
        UNWIND $batch AS row
        MATCH (d:Drug {drug_id: row.source_name})
        MATCH (c:MedicalCondition {name: row.condition})
        MERGE (d)-[r:CONTRAINDICATED_FOR]->(c)
        SET r.reason = row.reason
        """,
        drug_contras,
        label="Drug CONTRAINDICATED_FOR edges",
    )

    ddi = pd.read_csv(DATA_DIR / "drug_interactions.csv").fillna("").to_dict("records")
    run_batched(
        driver,
        """
        UNWIND $batch AS row
        MATCH (d1:Drug {drug_id: row.drug_1})
        MATCH (d2:Drug {drug_id: row.drug_2})
        MERGE (d1)-[r:INTERACTS_WITH]->(d2)
        SET r.severity = row.severity,
            r.description = row.description
        """,
        ddi,
        batch_size=5000,
        label="INTERACTS_WITH edges",
    )

    # 4. Verify counts
    recs, _, _ = driver.execute_query(
        """
        CALL () { MATCH (d:Drug) RETURN 'Drug' AS label, count(d) AS cnt
          UNION ALL MATCH (c:MedicalCondition) RETURN 'MedicalCondition' AS label, count(c) AS cnt
          UNION ALL MATCH (s:SideEffect) RETURN 'SideEffect' AS label, count(s) AS cnt
          UNION ALL MATCH (dc:DrugClass) RETURN 'DrugClass' AS label, count(dc) AS cnt
          UNION ALL MATCH ()-[r:INTERACTS_WITH]->() RETURN 'INTERACTS_WITH' AS label, count(r) AS cnt
          UNION ALL MATCH ()-[r:CONTRAINDICATED_FOR]->() RETURN 'CONTRAINDICATED_FOR' AS label, count(r) AS cnt
        }
        RETURN label, cnt
        """,
        database_=NEO4J_DATABASE,
        routing_=RoutingControl.READ,
    )
    print("\n=== Neo4j counts ===")
    for r in recs:
        print(f"  {r['label']}: {r['cnt']}")

    close_driver()


if __name__ == "__main__":
    main()
