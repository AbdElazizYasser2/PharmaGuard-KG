"""The OWL export for Protege: structure always, reasoning when Java is available."""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def onto():
    spec = importlib.util.spec_from_file_location("export_ontology", ROOT / "scripts/03_export_ontology.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_ontology("examples")


def test_classes_and_rules_are_exported(onto):
    assert {c.name for c in onto.classes()} == {
        "Drug", "DrugClass", "MedicalCondition", "SideEffect",
        "PrescriptionCase", "CriticalCase", "WarningCase",
    }
    assert len(list(onto.rules())) == 5


def test_graph_facts_are_exported(onto):
    assert len(onto.Drug.instances()) == 3370
    assert onto.class_statins in onto.drug_atorvastatin.belongsTo
    assert onto.drug_ibuprofen in onto.drug_warfarin.criticallyInteractsWith
    # stored on the class only; the drug gets it from the IR-03 rule
    assert onto.cond_asthma in onto.class_non_cardioselective_beta_blockers.contraindicatedFor
    assert onto.cond_asthma not in onto.drug_propranolol.contraindicatedFor


def test_reasoner_reaches_the_same_verdicts_as_the_app(onto):
    import owlready2

    java_home = os.getenv("JAVA_HOME")
    java = str(Path(java_home) / "bin" / "java") if java_home else shutil.which("java")
    if not java:
        pytest.skip("Java is not installed - the reasoner cannot run")
    owlready2.JAVA_EXE = java

    with onto:
        owlready2.sync_reasoner(infer_property_values=True, debug=0)

    def verdict(case):
        if onto.CriticalCase in case.is_a:
            return "critical"
        return "warning" if onto.WarningCase in case.is_a else "none"

    assert verdict(onto.case_warfarin_ulcer_ibuprofen) == "critical"
    assert verdict(onto.case_asthma_propranolol) == "critical"
    assert verdict(onto.case_acetaminophen_atorvastatin) == "warning"
    assert verdict(onto.case_acne_acetaminophen) == "none"
    assert onto.cond_asthma in onto.drug_propranolol.contraindicatedFor
    assert onto.cond_asthma in onto.case_asthma_propranolol.contraindicationAlert
