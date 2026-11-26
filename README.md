# PharmaGuard KG

An explainable **Clinical Decision Support System (CDSS)** powered by a **Neo4j Knowledge Graph** and a **Cypher Multi-hop Inference Engine** for polypharmacy safety.

> **Educational Disclaimer:** This project is a research and educational prototype for learning Knowledge Graphs and clinical inference systems. It is not a certified medical reference and must not be used for clinical decisions without licensed medical supervision.

## Features

- **Direct Drug–Drug Interaction (`INTERACTS_WITH`)** detection with severity classification (`Critical`, `Moderate`, `Minor`).
- **Drug–Disease Contraindication (`CONTRAINDICATED_FOR`)** reasoning — both direct and inherited via `DrugClass` (`BELONGS_TO`).
- **Cumulative Organ Toxicity (`HAS_ADVERSE_EFFECT`)** detection across a patient's polypharmacy basket (e.g., Liver, Kidney, GI).
- **Explainable Reasoning Chains & Interactive Subgraph** visualization using `PyVis`.
- **Safer Alternative Recommendations** (`TREATS` same condition without critical conflicts).

## Project Structure

```text
├── app.py                        # Streamlit web interface + PyVis subgraph viewer
├── requirements.txt              # Python dependencies
├── cypher/
│   ├── schema_constraints.cypher # Neo4j uniqueness constraints & indexes
│   └── inference_rules.cypher    # Reference Cypher multi-hop inference queries
├── scripts/
│   ├── 01_clean_and_merge.py     # Kaggle dataset cleaning & Entity Resolution
│   ├── 02_load_neo4j.py          # Batched Neo4j ingestion
│   └── test_inference.py         # Automated inference scenario tests
├── src/
│   ├── db.py                     # Singleton Neo4j Driver & parameterized query helpers
│   └── inference_engine.py       # Multi-hop inference orchestration
└── data/
    ├── raw/                      # Kaggle datasets (DrugBank DDI + Drugs.com)
    └── processed/                # Normalized CSVs ready for Neo4j
```

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Start Neo4j** (local instance on `bolt://localhost:7687`, or set `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` environment variables).
3. **Prepare & load the Knowledge Graph:**
   ```bash
   python scripts/01_clean_and_merge.py
   python scripts/02_load_neo4j.py
   ```
4. **Run automated tests:**
   ```bash
   python scripts/test_inference.py
   ```
5. **Launch the Streamlit UI:**
   ```bash
   streamlit run app.py
   ```
