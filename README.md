## Inference Rules

The system uses a Cypher-based multi-hop inference engine to analyze drug interactions, contraindications, overlapping adverse effects, and alternative medications.

### 1. Knowledge Graph Inference Rules

| Rule ID | Inference Rule                        | Condition (IF)                                                                                             | Conclusion (THEN)                                                      |
| ------- | ------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| IR-01   | Direct Drug-Drug Interaction          | The newly prescribed drug interacts with one or more current drugs through `INTERACTS_WITH`.               | Detect the interaction and retrieve its severity and description.      |
| IR-02   | Direct Contraindication               | The new drug has a `CONTRAINDICATED_FOR` relationship with one of the patient's medical conditions.        | Detect a direct contraindication.                                      |
| IR-03   | Drug Class-Inherited Contraindication | The new drug belongs to a `DrugClass` that is contraindicated for one of the patient's medical conditions. | Detect an inherited contraindication through a multi-hop graph path.   |
| IR-04   | Cumulative Organ Toxicity             | The new drug and a current drug share the same `HAS_ADVERSE_EFFECT` relationship.                          | Detect overlapping adverse effects and the potentially affected organ. |
| IR-05   | Alternative Drug Recommendation       | Another drug treats the same medical condition and passes the implemented safety exclusion criteria.       | Recommend the drug as a potential alternative.                         |

### 2. Prescription Risk Assessment Rules

The Python inference engine evaluates the detected findings and assigns a final prescription verdict.

| Rule ID | Condition                                                                                  | Final Verdict             |
| ------- | ------------------------------------------------------------------------------------------ | ------------------------- |
| DR-01   | At least one Critical Drug-Drug Interaction is detected.                                   | Critical Contraindication |
| DR-02   | At least one direct or inherited contraindication is detected.                             | Critical Contraindication |
| DR-03   | No critical findings exist, but at least one Drug-Drug Interaction is detected.            | Moderate Warning          |
| DR-04   | No critical findings or Drug-Drug Interactions exist, but cumulative toxicity is detected. | Moderate Warning          |
| DR-05   | No Drug-Drug Interactions, contraindications, or cumulative toxicities are detected.       | Safe                      |

### 3. Alternative Drug Ranking

Potential alternatives are filtered and ranked according to the following criteria:

1. Non-combination drugs are prioritized.
2. Drugs with DDI data coverage from both sources are prioritized.
3. OTC and Rx/OTC drugs are prioritized.
4. Alternatives with fewer Moderate interactions are ranked higher.
5. Drug names are sorted alphabetically as the final tie-breaker.

A maximum of 10 alternative drugs is returned.

**Alternative Exclusion Criteria:**

- The candidate is the same as the newly prescribed drug.
- The candidate is already included in the patient's current medication list.
- The candidate has a Critical interaction with any current drug.
- The candidate has a direct contraindication with one of the patient's conditions.
- The candidate's drug class has a contraindication with one of the patient's conditions.

### 4. Inference Workflow

Patient Data → Cypher Inference Queries → Python Risk Assessment → Final Verdict → Alternative Recommendations and Graph Visualization

**Note:** A `Safe` verdict means that no risks were detected by the implemented rules and available knowledge graph data. It does not guarantee clinical safety.
