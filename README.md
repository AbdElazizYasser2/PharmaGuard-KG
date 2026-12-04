# PharmaGuard KG

A clinical decision-support prototype. Given a patient's conditions, the drugs they
already take and a new drug to prescribe, it queries a Neo4j knowledge graph and
answers: is this prescription safe, why, and what could be given instead.

Built from two public Kaggle datasets: DrugBank drug-drug interactions (191k pairs)
and the Drugs.com drugs / side effects / conditions table (2.9k drugs).

> Coursework project. Not for clinical use.

## How it fits together

```
data/raw/*.csv
   │  scripts/01_clean_and_merge.py   normalise names, resolve entities, grade severity
   ▼
data/processed/*.csv
   │  scripts/02_load_neo4j.py        constraints + batched MERGE
   ▼
Neo4j graph ── src/inference_engine.py (Cypher rules + verdict) ── app.py (Streamlit)
```

Graph model:

| Node | Key | Relationships |
| --- | --- | --- |
| `Drug` | `drug_id` | `INTERACTS_WITH` Drug, `BELONGS_TO` DrugClass, `TREATS` / `CONTRAINDICATED_FOR` MedicalCondition, `HAS_ADVERSE_EFFECT` SideEffect |
| `DrugClass` | `name` | `CONTRAINDICATED_FOR` MedicalCondition |
| `MedicalCondition` | `name` | |
| `SideEffect` | `name` (+ `organ`) | |

Size after loading: 3,370 drugs, 243 classes, 54 conditions, 15 adverse effects,
191,135 interactions (12,997 graded Critical), 1,218 contraindications.

## Setup

Needs Python 3.10+ and Neo4j 5.

```bash
python -m venv .venv
.venv\Scriptsctivate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Start Neo4j any way you like, for example with Docker:

```bash
docker run -d --name pharmaguard-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/neo4j123 neo4j:5
```

The app connects to `bolt://localhost:7687` as `neo4j` / `neo4j123` by default.
To use other settings, copy `.env.example` to `.env` and edit it.

Load the graph (about a minute) and start the app:

```bash
python scripts/02_load_neo4j.py --reset
streamlit run app.py
```

`data/processed/` is committed, so the cleaning step is only needed if you change
the raw data or the cleaning rules:

```bash
python scripts/01_clean_and_merge.py
```

## Tests

```bash
pip install -r requirements-dev.txt
playwright install chromium        # only for the browser test
pytest
```

| File | What it checks | Needs |
| --- | --- | --- |
| `tests/test_cleaning.py` | name normalisation, severity grading, processed CSV integrity | nothing |
| `tests/test_verdict.py` | verdict rules DR-01..DR-05 | nothing |
| `tests/test_inference.py` | the Cypher rules against the real graph | Neo4j |
| `tests/test_website.py` | the Streamlit app in a headless browser | Neo4j, Chromium |
| `tests/test_ontology.py` | the OWL export, and that a reasoner reaches the app's verdicts | Java for the reasoner part |

Tests that need Neo4j are skipped when it is not running.

## Inference rules

### Graph inference rules (Cypher)

| Rule ID | Inference Rule                        | Condition (IF)                                                                                             | Conclusion (THEN)                                                      |
| ------- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| IR-01   | Direct Drug-Drug Interaction          | The newly prescribed drug interacts with one or more current drugs through `INTERACTS_WITH`.               | Detect the interaction and retrieve its severity and description.      |
| IR-02   | Direct Contraindication               | The new drug has a `CONTRAINDICATED_FOR` relationship with one of the patient's medical conditions.        | Detect a direct contraindication.                                      |
| IR-03   | Drug Class-Inherited Contraindication | The new drug belongs to a `DrugClass` that is contraindicated for one of the patient's medical conditions. | Detect an inherited contraindication through a multi-hop graph path.   |
| IR-04   | Cumulative Organ Toxicity             | The new drug and a current drug share the same `HAS_ADVERSE_EFFECT` relationship.                          | Detect overlapping adverse effects and the potentially affected organ. |
| IR-05   | Alternative Drug Recommendation       | Another drug treats the same medical condition and passes the implemented safety exclusion criteria.       | Recommend the drug as a potential alternative.                         |

### Verdict rules (Python)

`decide_verdict()` in `src/inference_engine.py` turns the findings into one verdict.

| Rule ID | Condition                                                                                  | Final Verdict             |
| ------- | ------------------------------------------------------------------------------------------ | ------------------------- |
| DR-01   | At least one Critical Drug-Drug Interaction is detected.                                   | Critical Contraindication |
| DR-02   | At least one direct or inherited contraindication is detected.                             | Critical Contraindication |
| DR-03   | No critical findings exist, but at least one Drug-Drug Interaction is detected.            | Moderate Warning          |
| DR-04   | No critical findings or Drug-Drug Interactions exist, but cumulative toxicity is detected. | Moderate Warning          |
| DR-05   | No Drug-Drug Interactions, contraindications, or cumulative toxicities are detected.       | Safe                      |

### How interaction severity is graded

The DrugBank descriptions follow fixed templates, so `classify_ddi_severity()` reads
the effect out of the sentence instead of searching for loose keywords.

An interaction is **Critical** when it *increases* an anticoagulant, nephrotoxic,
hepatotoxic, cardiotoxic, neurotoxic, ototoxic, arrhythmogenic, QTc-prolonging,
serotonergic, respiratory-depressant, hyperkalemic, myelosuppressive, ulcerogenic or
thrombogenic effect, when it *decreases* anticoagulation, or when it raises the risk
of bleeding, QTc prolongation, hyperkalemia or heart failure. Everything else is
**Moderate**.

### Alternative drug ranking

A candidate must treat a condition the new drug treats. It is left out if it

- is the new drug itself or one of the patient's current drugs,
- has a Critical interaction with a current drug, or
- is contraindicated (directly or through its class) for one of the patient's conditions.

The rest are ranked: single-ingredient drugs first, then drugs present in both
datasets, then OTC availability, then fewest Moderate interactions, then name.
At most 10 are returned, one row per drug.

## Ontology (Protege)

The same model is also available as an OWL ontology, `ontology/pharmaguard.owl`,
so it can be opened and reasoned over in [Protege](https://protege.stanford.edu/).
Regenerate it from the processed CSVs with:

```bash
python scripts/03_export_ontology.py
```

| Graph | Ontology |
| --- | --- |
| node labels `Drug`, `DrugClass`, `MedicalCondition`, `SideEffect` | classes with the same names; every node is an individual |
| `BELONGS_TO`, `TREATS`, `HAS_ADVERSE_EFFECT`, `CONTRAINDICATED_FOR` | object properties `belongsTo`, `treats`, `hasAdverseEffect`, `contraindicatedFor` |
| `INTERACTS_WITH` with a `severity` property | symmetric `interactsWith` with sub-properties `criticallyInteractsWith` and `moderatelyInteractsWith` |
| a request to the engine | a `PrescriptionCase` individual with `hasCondition`, `hasCurrentDrug`, `hasNewDrug` |
| verdict | inferred classes `CriticalCase` and `WarningCase` |

The rules are written in SWRL:

| Rule | SWRL |
| --- | --- |
| IR-03 | `Drug(?d) ^ belongsTo(?d, ?c) ^ contraindicatedFor(?c, ?m) -> contraindicatedFor(?d, ?m)` |
| IR-01, DR-01 | `hasNewDrug(?x, ?n) ^ hasCurrentDrug(?x, ?c) ^ criticallyInteractsWith(?n, ?c) -> CriticalCase(?x) ^ interactionAlert(?x, ?c)` |
| IR-01, DR-03 | `hasNewDrug(?x, ?n) ^ hasCurrentDrug(?x, ?c) ^ moderatelyInteractsWith(?n, ?c) -> WarningCase(?x) ^ interactionAlert(?x, ?c)` |
| IR-02, DR-02 | `hasNewDrug(?x, ?n) ^ hasCondition(?x, ?m) ^ contraindicatedFor(?n, ?m) -> CriticalCase(?x) ^ contraindicationAlert(?x, ?m)` |
| IR-04, DR-04 | `hasNewDrug(?x, ?n) ^ hasCurrentDrug(?x, ?c) ^ hasAdverseEffect(?n, ?s) ^ hasAdverseEffect(?c, ?s) -> WarningCase(?x) ^ sharedAdverseEffect(?x, ?s)` |

To see them work in Protege:

1. File > Open, choose `ontology/pharmaguard.owl`.
2. Reasoner > HermiT, then Reasoner > Start reasoner (about a minute).
3. In the Entities tab open Classes > `PrescriptionCase` > `CriticalCase`. The
   inferred members are the example cases the web app also flags as critical.
4. Open the individual `case_asthma_propranolol`: the inferred `contraindicationAlert`
   is Asthma, reached through the class "Non-cardioselective beta blockers".
5. Window > Tabs > SWRLTab lists the five rules.

To check another prescription, add a `PrescriptionCase` individual, give it
`hasNewDrug`, `hasCurrentDrug` and `hasCondition` values, and run the reasoner again.

What the ontology leaves out:

- By default only the interactions between the drugs of the example cases are
  exported, so the file stays quick to open. Use `--interactions critical` (12,997)
  or `--interactions all` (191,135) for more; reasoning gets much slower.
- IR-05 (alternatives) and the `Safe` verdict are not SWRL rules. Both need
  "nothing was found", and OWL reasoning is open-world: missing facts are unknown,
  not false. A case with no alert is simply not classified.
- A case with both kinds of finding is a member of both `CriticalCase` and
  `WarningCase`; the app reports only the more severe one.

## Known limits

- Severity comes from the wording of the dataset, not from a clinical severity
  scale. For example the data records an anticoagulant interaction between warfarin
  and acetaminophen, so acetaminophen is not offered to a warfarin patient even
  though it is the usual choice in practice.
- Adverse effects are extracted from free text with 15 regular expressions, so the
  "cumulative toxicity" rule is coarse.
- The class-level contraindications are a hand-written list of 12 rules in
  `scripts/01_clean_and_merge.py`.
- A `Safe` verdict means the rules found nothing in the available data. It does not
  mean the prescription is clinically safe.
