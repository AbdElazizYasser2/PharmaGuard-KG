"""Clean, normalize, and merge the two Kaggle datasets using Entity Resolution."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

# Paths are anchored to the repo root so the script works from any directory.
ROOT = Path(__file__).resolve().parent.parent
RAW_DDI_PATH = ROOT / "data/raw/ddi/db_drug_interactions.csv"
RAW_DRUGS_PATH = ROOT / "data/raw/drugs/drugs_side_effects_drugs_com.csv"
OUT_DIR = ROOT / "data/processed"

# Canonical pharmacology synonyms (lowercase -> canonical lowercase)
SYNONYM_MAP: dict[str, str] = {
    "paracetamol": "acetaminophen",
    "acetylsalicylic acid": "aspirin",
    "lignocaine": "lidocaine",
    "adrenaline": "epinephrine",
    "noradrenaline": "norepinephrine",
    "frusemide": "furosemide",
    "salbutamol": "albuterol",
    "pethidine": "meperidine",
    "glyceryl trinitrate": "nitroglycerin",
    "ciclosporin": "cyclosporine",
    "rifampicin": "rifampin",
    "amoxycillin": "amoxicillin",
    "co-trimoxazole": "sulfamethoxazole / trimethoprim",
}

# Curated adverse effects & organ toxicity patterns
SIDE_EFFECT_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("GI Bleeding", "GI", re.compile(r"\b(stomach bleeding|gastrointestinal bleeding|gi bleeding|black,? tarry stools|bloody stools|vomiting blood)\b", re.I)),
    ("Stomach Ulcer / Irritation", "GI", re.compile(r"\b(stomach ulcer|peptic ulcer|gastric ulcer|stomach irritation|heartburn|stomach pain|ulceration)\b", re.I)),
    ("Hepatotoxicity (Liver)", "Liver", re.compile(r"\b(liver|hepatic|jaundice|yellowing of (the )?skin|dark urine|liver damage|hepatitis|elevated liver enzymes)\b", re.I)),
    ("Nephrotoxicity (Kidney)", "Kidney", re.compile(r"\b(kidney|renal|little or no urination|painful urination|nephrotoxicity|kidney failure)\b", re.I)),
    ("Hyperkalemia", "Metabolic", re.compile(r"\b(high potassium|hyperkalemia)\b", re.I)),
    ("Hypoglycemia", "Metabolic", re.compile(r"\b(low blood sugar|hypoglycemia)\b", re.I)),
    ("Hyperglycemia", "Metabolic", re.compile(r"\b(high blood sugar|hyperglycemia)\b", re.I)),
    ("Hypertension", "Cardiovascular", re.compile(r"\b(high blood pressure|hypertension)\b", re.I)),
    ("Hypotension", "Cardiovascular", re.compile(r"\b(low blood pressure|hypotension|light-headed)\b", re.I)),
    ("Arrhythmia / Irregular Heartbeat", "Cardiovascular", re.compile(r"\b(irregular heartbeat|arrhythmia|fast heart|slow heart|qt prolongation|palpitations)\b", re.I)),
    ("Bleeding / Bruising Risk", "Blood", re.compile(r"\b(unusual bleeding|easy bruising|anticoagulant|hemorrhage|bleeding that will not stop)\b", re.I)),
    ("CNS Depression / Drowsiness", "CNS", re.compile(r"\b(drowsiness|dizziness|sedation|confusion|slurred speech|respiratory depression)\b", re.I)),
    ("Severe Allergic Reaction", "Immune", re.compile(r"\b(anaphylaxis|hives|difficulty breathing|swelling of (your )?(face|lips|tongue|throat))\b", re.I)),
    ("Photosensitivity", "Skin", re.compile(r"\b(sunburn|photosensitivity|sensitive to sunlight)\b", re.I)),
    ("Nausea / Vomiting", "GI", re.compile(r"\b(nausea|vomiting|upset stomach)\b", re.I)),
]

# Clinical DrugClass -> MedicalCondition contraindication rules.
# Class names use the Drugs.com spelling (e.g. "Statins", not "HMG-CoA reductase
# inhibitors"); main() fails loudly if a class here is missing from the data.
CLASS_CONTRAINDICATIONS: list[tuple[str, str, str]] = [
    ("Nonsteroidal anti-inflammatory drugs", "Stomach Ulcer", "NSAIDs irritate the gastric mucosa and significantly increase the risk of GI bleeding and ulcer perforation."),
    ("Nonsteroidal anti-inflammatory drugs", "Chronic Kidney Disease", "NSAIDs reduce renal blood flow and can precipitate acute kidney injury."),
    ("Nonsteroidal anti-inflammatory drugs", "Hypertension", "NSAIDs can cause sodium/water retention and reduce antihypertensive efficacy."),
    ("Nonsteroidal anti-inflammatory drugs", "Heart Failure", "NSAIDs increase fluid retention and risk of heart failure exacerbation."),
    ("Salicylates", "Stomach Ulcer", "Salicylates irritate the gastric lining and increase GI bleeding risk."),
    ("Platelet aggregation inhibitors", "Stomach Ulcer", "Antiplatelet agents increase the risk of severe gastrointestinal bleeding."),
    ("Non-cardioselective beta blockers", "Asthma", "Non-selective beta-blockers can trigger bronchospasm in asthma patients."),
    ("Angiotensin Converting Enzyme Inhibitors", "Pregnancy", "ACE inhibitors carry fetal toxicity risk during pregnancy."),
    ("Angiotensin receptor blockers", "Pregnancy", "ARBs are contraindicated in pregnancy due to fetal toxicity."),
    ("Statins", "Liver Disease", "Statins are metabolized by the liver and contraindicated in active liver disease."),
    ("Non-sulfonylureas", "Chronic Kidney Disease", "Metformin and related agents carry lactic acidosis risk in severe renal impairment."),
    ("Sulfonylureas", "Liver Disease", "Impaired hepatic metabolism increases severe hypoglycemia risk."),
]

EXTRA_CONDITIONS = [
    "Stomach Ulcer",
    "Chronic Kidney Disease",
    "Liver Disease",
    "Heart Failure",
    "Diabetes",
    "Pregnancy",
    "Alcohol Use",
]

# The DrugBank descriptions follow a few fixed templates, e.g.
#   "A may increase the anticoagulant activities of B."
#   "The risk or severity of bleeding can be increased when A is combined with B."
# An interaction is Critical when one of these effects is *increased*.
CRITICAL_EFFECTS = (
    "anticoagulant", "nephrotoxic", "hepatotoxic", "cardiotoxic", "neurotoxic",
    "ototoxic", "arrhythmogenic", "qtc-prolonging", "serotonergic",
    "respiratory depressant", "hyperkalemic", "myelosuppressive",
    "rhabdomyolysis", "ulcerogenic", "thrombogenic",
)
CRITICAL_RISKS = ("bleeding", "hemorrhage", "qtc prolongation", "hyperkalemia", "heart failure")

_ACTIVITY_RE = re.compile(r"may (increase|decrease) the (.+?) activities", re.I)
_RISK_RE = re.compile(r"risk or severity of (.+?) can be increased", re.I)


def normalize_drug_name(raw: str | float) -> str:
    """Normalize drug strings by stripping route/brand annotations and applying synonyms."""
    if not isinstance(raw, str):
        return ""
    s = raw.strip().lower()
    s = re.sub(r"\bbrand names?:.*$", "", s).strip()
    s = re.sub(r"\s*\((?:oral|topical|intravenous|ophthalmic|nasal|rectal|injectable|route|injection)[^)]*\)", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return SYNONYM_MAP.get(s, s)


def classify_ddi_severity(description: str) -> str:
    """Classify an interaction as Critical or Moderate from its DrugBank description."""
    if not isinstance(description, str):
        return "Moderate"

    activity = _ACTIVITY_RE.search(description)
    if activity:
        direction, effect = activity.group(1).lower(), activity.group(2).lower()
        if direction == "increase" and any(e in effect for e in CRITICAL_EFFECTS):
            return "Critical"
        # Losing anticoagulation is as dangerous as too much of it.
        if direction == "decrease" and "anticoagulant" in effect:
            return "Critical"
        return "Moderate"

    risk = _RISK_RE.search(description)
    if risk and any(r in risk.group(1).lower() for r in CRITICAL_RISKS):
        return "Critical"
    return "Moderate"


def build_entity_resolution_map(
    ddi_drugs: set[str], drugs_df: pd.DataFrame
) -> dict[str, str]:
    """Map Drugs.com drug_name / generic_name to canonical DDI drug_id where possible."""
    ddi_list = sorted(ddi_drugs)
    resolution: dict[str, str] = {}

    for _, row in drugs_df.iterrows():
        raw_name = str(row["drug_name"]).strip()
        norm_name = normalize_drug_name(raw_name)
        norm_generic = normalize_drug_name(row.get("generic_name", ""))

        # 1. Exact match on normalized drug_name or generic_name
        if norm_name in ddi_drugs:
            resolution[norm_name] = norm_name
            continue
        if norm_generic and norm_generic in ddi_drugs:
            resolution[norm_name] = norm_generic
            continue

        # 2. Fuzzy match only for single-ingredient names (no '/')
        if "/" not in norm_name and len(norm_name) >= 4:
            match = process.extractOne(norm_name, ddi_list, scorer=fuzz.ratio, score_cutoff=93)
            if match:
                resolution[norm_name] = match[0]
                continue

        resolution[norm_name] = norm_name
    return resolution


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading raw Kaggle datasets...")
    ddi_df = pd.read_csv(RAW_DDI_PATH)
    drugs_df = pd.read_csv(RAW_DRUGS_PATH)

    # Normalize DDI drug names
    ddi_df["drug_1_id"] = ddi_df["Drug 1"].map(normalize_drug_name)
    ddi_df["drug_2_id"] = ddi_df["Drug 2"].map(normalize_drug_name)
    ddi_drugs = set(ddi_df["drug_1_id"]) | set(ddi_df["drug_2_id"])
    ddi_drugs.discard("")

    # Entity resolution for Drugs.com rows
    res_map = build_entity_resolution_map(ddi_drugs, drugs_df)
    drugs_df["drug_id"] = drugs_df["drug_name"].map(lambda x: res_map.get(normalize_drug_name(x), normalize_drug_name(x)))
    drugs_df["norm_generic"] = drugs_df["generic_name"].map(normalize_drug_name)

    # 1. Build canonical Drug nodes (union of both datasets)
    drug_records: dict[str, dict[str, object]] = {}
    for d_id in ddi_drugs:
        drug_records[d_id] = {
            "drug_id": d_id,
            "name": d_id.title(),
            "generic_name": d_id,
            "aliases": "Paracetamol" if d_id == "acetaminophen" else "",
            "rx_otc": "",
            "pregnancy_category": "",
            "alcohol": "",
            "source": "DrugBank_DDI",
        }

    for _, row in drugs_df.iterrows():
        d_id = row["drug_id"]
        if not d_id:
            continue
        raw_name = str(row["drug_name"]).strip()
        existing = drug_records.get(d_id)
        source = "Both" if existing and existing["source"] in ("DrugBank_DDI", "Both") else "Drugs_com"
        aliases = existing["aliases"] if existing else ""
        if raw_name.lower() != d_id and raw_name not in str(aliases):
            aliases = f"{aliases}; {raw_name}".strip("; ")
        drug_records[d_id] = {
            "drug_id": d_id,
            "name": existing["name"] if existing else raw_name,
            "generic_name": row["norm_generic"] or (existing["generic_name"] if existing else d_id),
            "aliases": aliases,
            "rx_otc": str(row["rx_otc"]) if pd.notna(row["rx_otc"]) else "",
            "pregnancy_category": str(row["pregnancy_category"]) if pd.notna(row["pregnancy_category"]) else "",
            "alcohol": str(row["alcohol"]) if pd.notna(row["alcohol"]) else "",
            "source": source,
        }

    drugs_out = sorted(drug_records.values(), key=lambda r: str(r["drug_id"]))
    pd.DataFrame(drugs_out).to_csv(OUT_DIR / "drugs.csv", index=False)

    # 2. DrugClass & BELONGS_TO
    classes_set: set[str] = set()
    belongs_edges: set[tuple[str, str]] = set()
    for _, row in drugs_df.iterrows():
        d_id = row["drug_id"]
        if pd.notna(row["drug_classes"]):
            for cls in str(row["drug_classes"]).split(","):
                c = cls.strip()
                if c:
                    classes_set.add(c)
                    belongs_edges.add((d_id, c))
    # Ensure NSAIDs link for ibuprofen explicitly if needed
    classes_set.add("Nonsteroidal anti-inflammatory drugs")
    if "ibuprofen" in drug_records:
        belongs_edges.add(("ibuprofen", "Nonsteroidal anti-inflammatory drugs"))

    pd.DataFrame([{"name": c} for c in sorted(classes_set)]).to_csv(OUT_DIR / "drug_classes.csv", index=False)
    pd.DataFrame([{"drug_id": d, "class_name": c} for d, c in sorted(belongs_edges)]).to_csv(
        OUT_DIR / "drug_belongs_to_class.csv", index=False
    )

    # 3. MedicalCondition & TREATS
    conditions_set: set[str] = set(EXTRA_CONDITIONS)
    treats_edges: set[tuple[str, str]] = set()
    for _, row in drugs_df.iterrows():
        d_id = row["drug_id"]
        cond = row["medical_condition"]
        cond = cond.strip() if isinstance(cond, str) else ""
        if cond:
            conditions_set.add(cond)
            treats_edges.add((d_id, cond))
    # Link acetaminophen to Pain & Fever/Analgesia
    if "acetaminophen" in drug_records:
        treats_edges.add(("acetaminophen", "Pain"))
    if "ibuprofen" in drug_records:
        treats_edges.add(("ibuprofen", "Pain"))

    pd.DataFrame([{"name": c} for c in sorted(conditions_set)]).to_csv(OUT_DIR / "conditions.csv", index=False)
    pd.DataFrame([{"drug_id": d, "condition": c} for d, c in sorted(treats_edges)]).to_csv(
        OUT_DIR / "drug_treats_condition.csv", index=False
    )

    # 4. SideEffect & HAS_ADVERSE_EFFECT
    se_meta = {name: organ for name, organ, _ in SIDE_EFFECT_PATTERNS}
    has_se_edges: set[tuple[str, str]] = set()
    for _, row in drugs_df.iterrows():
        d_id = row["drug_id"]
        text = row.get("side_effects")
        if not isinstance(text, str):
            continue
        for se_name, _, pattern in SIDE_EFFECT_PATTERNS:
            if pattern.search(text):
                has_se_edges.add((d_id, se_name))

    pd.DataFrame([{"name": n, "organ": o} for n, o in sorted(se_meta.items())]).to_csv(
        OUT_DIR / "side_effects.csv", index=False
    )
    pd.DataFrame([{"drug_id": d, "side_effect": s} for d, s in sorted(has_se_edges)]).to_csv(
        OUT_DIR / "drug_has_side_effect.csv", index=False
    )

    # 5. INTERACTS_WITH (deduplicated symmetric pairs; the most severe description wins)
    ddi_edges: dict[tuple[str, str], tuple[str, str]] = {}
    for _, row in ddi_df.iterrows():
        d1, d2 = row["drug_1_id"], row["drug_2_id"]
        if not d1 or not d2 or d1 == d2:
            continue
        pair = (d1, d2) if d1 < d2 else (d2, d1)
        desc = str(row["Interaction Description"]).strip()
        sev = classify_ddi_severity(desc)
        if pair not in ddi_edges or (sev == "Critical" and ddi_edges[pair][0] != "Critical"):
            ddi_edges[pair] = (sev, desc)

    ddi_out = [
        {"drug_1": p[0], "drug_2": p[1], "severity": v[0], "description": v[1]}
        for p, v in sorted(ddi_edges.items())
    ]
    pd.DataFrame(ddi_out).to_csv(OUT_DIR / "drug_interactions.csv", index=False)

    # 6. CONTRAINDICATED_FOR (class-level + drug-level pregnancy/alcohol)
    missing = sorted({cls for cls, _, _ in CLASS_CONTRAINDICATIONS} - classes_set)
    if missing:
        raise SystemExit(f"CLASS_CONTRAINDICATIONS names classes that are not in the data: {missing}")
    class_contras = [
        {"target_type": "DrugClass", "source_name": cls, "condition": cond, "reason": reason}
        for cls, cond, reason in CLASS_CONTRAINDICATIONS
    ]
    drug_contras: list[dict[str, str]] = []
    seen_drug_contra: set[tuple[str, str]] = set()
    for d_id, rec in sorted(drug_records.items()):
        if rec["pregnancy_category"] in ("D", "X") and (d_id, "Pregnancy") not in seen_drug_contra:
            seen_drug_contra.add((d_id, "Pregnancy"))
            drug_contras.append({
                "target_type": "Drug",
                "source_name": d_id,
                "condition": "Pregnancy",
                "reason": f"Pregnancy Category {rec['pregnancy_category']}: evidence of fetal risk.",
            })
        if rec["alcohol"] == "X" and (d_id, "Alcohol Use") not in seen_drug_contra:
            seen_drug_contra.add((d_id, "Alcohol Use"))
            drug_contras.append({
                "target_type": "Drug",
                "source_name": d_id,
                "condition": "Alcohol Use",
                "reason": "Drugs.com flags an interaction between this drug and alcohol.",
            })

    pd.DataFrame(class_contras + drug_contras).to_csv(OUT_DIR / "contraindications.csv", index=False)

    print(f"Processed Drugs: {len(drug_records)}")
    print(f"Processed DrugClasses: {len(classes_set)} | BELONGS_TO: {len(belongs_edges)}")
    print(f"Processed Conditions: {len(conditions_set)} | TREATS: {len(treats_edges)}")
    print(f"Processed SideEffects: {len(se_meta)} | HAS_ADVERSE_EFFECT: {len(has_se_edges)}")
    print(f"Processed INTERACTS_WITH: {len(ddi_out)}")
    print(f"Processed CONTRAINDICATED_FOR: {len(class_contras) + len(drug_contras)}")


if __name__ == "__main__":
    main()
