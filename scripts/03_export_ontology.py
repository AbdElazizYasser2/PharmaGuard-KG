"""Export the knowledge graph as an OWL ontology that opens in Protege.

The ontology has the same model as the Neo4j graph: the four node types become
classes, the relationships become object properties, and the inference rules
become SWRL rules that a reasoner (Pellet or HermiT in Protege) can run.

Usage:
    python scripts/03_export_ontology.py                       # example-case drugs only
    python scripts/03_export_ontology.py --interactions critical
    python scripts/03_export_ontology.py --interactions all    # 191k axioms, slow in Protege
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from owlready2 import (
    AllDisjoint,
    DataProperty,
    FunctionalProperty,
    Imp,
    ObjectProperty,
    SymmetricProperty,
    Thing,
    get_ontology,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data/processed"
DEFAULT_OUTPUT = ROOT / "ontology/pharmaguard.owl"
IRI = "http://pharmaguard-kg.org/ontology"

# The same four cases the web app offers as examples.
EXAMPLE_CASES = [
    ("case_warfarin_ulcer_ibuprofen", ["Diabetes", "Stomach Ulcer"], ["warfarin"], "ibuprofen"),
    ("case_asthma_propranolol", ["Asthma"], ["metformin"], "propranolol"),
    ("case_acetaminophen_atorvastatin", [], ["acetaminophen"], "atorvastatin"),
    ("case_acne_acetaminophen", ["Acne"], [], "acetaminophen"),
]

# Rule label -> SWRL text. IR-05 (alternatives) and the "Safe" verdict need
# "nothing was found", which OWL's open-world reasoning cannot conclude, so
# they stay in Cypher/Python only.
SWRL_RULES = {
    "IR-03 class-inherited contraindication": (
        "Drug(?d), belongsTo(?d, ?c), contraindicatedFor(?c, ?m) -> contraindicatedFor(?d, ?m)"
    ),
    "IR-01 + DR-01 critical interaction": (
        "hasNewDrug(?x, ?n), hasCurrentDrug(?x, ?c), criticallyInteractsWith(?n, ?c)"
        " -> CriticalCase(?x), interactionAlert(?x, ?c)"
    ),
    "IR-01 + DR-03 moderate interaction": (
        "hasNewDrug(?x, ?n), hasCurrentDrug(?x, ?c), moderatelyInteractsWith(?n, ?c)"
        " -> WarningCase(?x), interactionAlert(?x, ?c)"
    ),
    "IR-02 + DR-02 contraindication": (
        "hasNewDrug(?x, ?n), hasCondition(?x, ?m), contraindicatedFor(?n, ?m)"
        " -> CriticalCase(?x), contraindicationAlert(?x, ?m)"
    ),
    "IR-04 + DR-04 cumulative toxicity": (
        "hasNewDrug(?x, ?n), hasCurrentDrug(?x, ?c), hasAdverseEffect(?n, ?s), hasAdverseEffect(?c, ?s)"
        " -> WarningCase(?x), sharedAdverseEffect(?x, ?s)"
    ),
}


def slug(prefix: str, text: str) -> str:
    """Turn any name into a safe IRI fragment, e.g. 'Stomach Ulcer' -> 'cond_stomach_ulcer'."""
    return f"{prefix}_{re.sub(r'[^a-z0-9]+', '_', text.lower()).strip('_')}"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, keep_default_na=False)


def build_ontology(interactions: str = "examples"):
    """Build the ontology in memory and return it."""
    onto = get_ontology(IRI)

    with onto:
        # ---- classes -------------------------------------------------------
        class Drug(Thing): pass
        class DrugClass(Thing): pass
        class MedicalCondition(Thing): pass
        class SideEffect(Thing): pass
        class PrescriptionCase(Thing): pass
        class CriticalCase(PrescriptionCase): pass
        class WarningCase(PrescriptionCase): pass

        AllDisjoint([Drug, DrugClass, MedicalCondition, SideEffect, PrescriptionCase])

        # ---- relationships of the graph -------------------------------------
        class belongsTo(ObjectProperty):
            domain = [Drug]; range = [DrugClass]
        class treats(ObjectProperty):
            domain = [Drug]; range = [MedicalCondition]
        class hasAdverseEffect(ObjectProperty):
            domain = [Drug]; range = [SideEffect]
        class contraindicatedFor(ObjectProperty):
            domain = [Drug | DrugClass]; range = [MedicalCondition]
        class interactsWith(ObjectProperty, SymmetricProperty):
            domain = [Drug]; range = [Drug]
        class criticallyInteractsWith(interactsWith, SymmetricProperty): pass
        class moderatelyInteractsWith(interactsWith, SymmetricProperty): pass

        # ---- a prescription to check ----------------------------------------
        class hasCondition(ObjectProperty):
            domain = [PrescriptionCase]; range = [MedicalCondition]
        class hasCurrentDrug(ObjectProperty):
            domain = [PrescriptionCase]; range = [Drug]
        class hasNewDrug(ObjectProperty, FunctionalProperty):
            domain = [PrescriptionCase]; range = [Drug]

        # ---- filled in by the reasoner --------------------------------------
        class interactionAlert(ObjectProperty):
            domain = [PrescriptionCase]; range = [Drug]
        class contraindicationAlert(ObjectProperty):
            domain = [PrescriptionCase]; range = [MedicalCondition]
        class sharedAdverseEffect(ObjectProperty):
            domain = [PrescriptionCase]; range = [SideEffect]

        # ---- attributes -----------------------------------------------------
        class genericName(DataProperty, FunctionalProperty):
            domain = [Drug]; range = [str]
        class brandNames(DataProperty, FunctionalProperty):
            domain = [Drug]; range = [str]
        class rxOtc(DataProperty, FunctionalProperty):
            domain = [Drug]; range = [str]
        class pregnancyCategory(DataProperty, FunctionalProperty):
            domain = [Drug]; range = [str]
        class affectsOrgan(DataProperty, FunctionalProperty):
            domain = [SideEffect]; range = [str]

        Drug.comment = ["A medicine, identified by its generic name."]
        DrugClass.comment = ["A pharmacological class such as 'Statins'."]
        PrescriptionCase.comment = ["One check: a patient's conditions and current drugs plus the new drug."]
        CriticalCase.comment = ["Inferred: a critical interaction or a contraindication was found (DR-01, DR-02)."]
        WarningCase.comment = [
            "Inferred: a moderate interaction or a shared adverse effect was found (DR-03, DR-04). "
            "A case that is also a CriticalCase is reported as critical."
        ]

        # ---- individuals ----------------------------------------------------
        conditions = {}
        for name in read("conditions.csv")["name"]:
            conditions[name] = MedicalCondition(slug("cond", name), label=[name])

        classes = {}
        for name in read("drug_classes.csv")["name"]:
            classes[name] = DrugClass(slug("class", name), label=[name])

        effects = {}
        for row in read("side_effects.csv").itertuples():
            effects[row.name] = SideEffect(slug("effect", row.name), label=[row.name])
            effects[row.name].affectsOrgan = row.organ

        drugs = {}
        for row in read("drugs.csv").itertuples():
            drug = Drug(slug("drug", row.drug_id), label=[row.name])
            drug.genericName = row.generic_name
            drug.rxOtc = row.rx_otc
            if row.aliases:
                drug.brandNames = row.aliases
            if row.pregnancy_category:
                drug.pregnancyCategory = row.pregnancy_category
            drugs[row.drug_id] = drug

        for row in read("drug_belongs_to_class.csv").itertuples():
            drugs[row.drug_id].belongsTo.append(classes[row.class_name])
        for row in read("drug_treats_condition.csv").itertuples():
            drugs[row.drug_id].treats.append(conditions[row.condition])
        for row in read("drug_has_side_effect.csv").itertuples():
            drugs[row.drug_id].hasAdverseEffect.append(effects[row.side_effect])
        for row in read("contraindications.csv").itertuples():
            source = classes[row.source_name] if row.target_type == "DrugClass" else drugs[row.source_name]
            source.contraindicatedFor.append(conditions[row.condition])

        ddi = read("drug_interactions.csv")
        if interactions == "examples":
            focus = {d for _, _, current, new in EXAMPLE_CASES for d in [*current, new]}
            ddi = ddi[ddi["drug_1"].isin(focus) & ddi["drug_2"].isin(focus)]
        elif interactions == "critical":
            ddi = ddi[ddi["severity"] == "Critical"]
        for row in ddi.itertuples():
            first, second = drugs[row.drug_1], drugs[row.drug_2]
            if row.severity == "Critical":
                first.criticallyInteractsWith.append(second)
            else:
                first.moderatelyInteractsWith.append(second)

        for name, case_conditions, current, new in EXAMPLE_CASES:
            case = PrescriptionCase(name)
            case.hasCondition = [conditions[c] for c in case_conditions]
            case.hasCurrentDrug = [drugs[d] for d in current]
            case.hasNewDrug = drugs[new]

        # ---- SWRL rules -----------------------------------------------------
        for label, text in SWRL_RULES.items():
            rule = Imp()
            rule.set_as_rule(text)
            rule.label = [label]

    onto.metadata.comment.append(
        "PharmaGuard KG: drugs, classes, conditions and adverse effects with the "
        "prescription-safety rules as SWRL. Generated by scripts/03_export_ontology.py."
    )
    return onto


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--interactions",
        choices=["examples", "critical", "all"],
        default="examples",
        help="which drug-drug interactions to include (default: only between the example-case drugs)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    onto = build_ontology(args.interactions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onto.save(file=str(args.output), format="rdfxml")

    print(f"Wrote {args.output}")
    print(f"  classes: {len(list(onto.classes()))}, properties: {len(list(onto.properties()))}, "
          f"individuals: {len(list(onto.individuals()))}, SWRL rules: {len(list(onto.rules()))}")


if __name__ == "__main__":
    main()
