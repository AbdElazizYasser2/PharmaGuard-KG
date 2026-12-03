"""Unit tests for the data-cleaning rules (no database needed)."""

import pytest


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Ibuprofen ", "ibuprofen"),
        ("Paracetamol", "acetaminophen"),
        ("Salbutamol", "albuterol"),
        ("Lidocaine (topical)", "lidocaine"),
        ("Tylenol Brand names: Tylenol, Mapap", "tylenol"),
        ("sodium   chloride", "sodium chloride"),
        (float("nan"), ""),
        (None, ""),
    ],
)
def test_normalize_drug_name(cleaning, raw, expected):
    assert cleaning.normalize_drug_name(raw) == expected


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("Warfarin may increase the anticoagulant activities of Ibuprofen.", "Critical"),
        ("Rifampin may decrease the anticoagulant activities of Warfarin.", "Critical"),
        ("Amiodarone may increase the QTc-prolonging activities of Sotalol.", "Critical"),
        ("Tramadol may increase the serotonergic activities of Sertraline.", "Critical"),
        ("Cisplatin may increase the nephrotoxic activities of Gentamicin.", "Critical"),
        ("The risk or severity of bleeding can be increased when A is combined with B.", "Critical"),
        ("The risk or severity of QTc prolongation can be increased when A is combined with B.", "Critical"),
        # A drug that *reduces* a toxic effect is not a critical interaction.
        ("Dexrazoxane may decrease the cardiotoxic activities of Doxorubicin.", "Moderate"),
        ("The metabolism of A can be decreased when combined with B.", "Moderate"),
        ("The risk or severity of adverse effects can be increased when A is combined with B.", "Moderate"),
        ("A may increase the hypotensive activities of B.", "Moderate"),
        (float("nan"), "Moderate"),
    ],
)
def test_classify_ddi_severity(cleaning, description, expected):
    assert cleaning.classify_ddi_severity(description) == expected


def test_every_class_contraindication_exists_in_processed_data(cleaning):
    """A misspelt class name used to drop the rule silently (4 of 12 were lost)."""
    import pandas as pd

    classes = set(pd.read_csv(cleaning.OUT_DIR / "drug_classes.csv")["name"])
    contras = pd.read_csv(cleaning.OUT_DIR / "contraindications.csv")
    loaded = contras[contras["target_type"] == "DrugClass"]

    assert {cls for cls, _, _ in cleaning.CLASS_CONTRAINDICATIONS} <= classes
    assert len(loaded) == len(cleaning.CLASS_CONTRAINDICATIONS)


def test_processed_interactions_are_unique_and_valid(cleaning):
    import pandas as pd

    ddi = pd.read_csv(cleaning.OUT_DIR / "drug_interactions.csv", keep_default_na=False)
    assert not ddi.duplicated(["drug_1", "drug_2"]).any()
    assert (ddi["drug_1"] < ddi["drug_2"]).all(), "pairs must be stored once, in sorted order"
    assert set(ddi["severity"]) == {"Critical", "Moderate"}
