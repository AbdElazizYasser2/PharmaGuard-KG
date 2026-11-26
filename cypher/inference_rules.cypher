// 1. Direct Drug-Drug Interactions (undirected match on symmetric INTERACTS_WITH)
MATCH (new:Drug {drug_id: $new_drug})-[r:INTERACTS_WITH]-(cur:Drug)
WHERE cur.drug_id IN $current_drugs
RETURN cur.drug_id AS other_drug_id,
       cur.name AS other_drug_name,
       r.severity AS severity,
       r.description AS description;

// 2. Direct and DrugClass-Inherited Contraindications
MATCH (new:Drug {drug_id: $new_drug})
OPTIONAL MATCH (new)-[r1:CONTRAINDICATED_FOR]->(c1:MedicalCondition)
WHERE c1.name IN $conditions
OPTIONAL MATCH (new)-[:BELONGS_TO]->(dc:DrugClass)-[r2:CONTRAINDICATED_FOR]->(c2:MedicalCondition)
WHERE c2.name IN $conditions
WITH collect(DISTINCT {condition: c1.name, via_class: null, reason: r1.reason}) AS direct_c,
     collect(DISTINCT {condition: c2.name, via_class: dc.name, reason: r2.reason}) AS class_c
UNWIND (direct_c + class_c) AS item
WITH item WHERE item.condition IS NOT NULL
RETURN item.condition AS condition, item.via_class AS via_class, item.reason AS reason;

// 3. Cumulative Organ Toxicity / Overlapping Adverse Effects
MATCH (new:Drug {drug_id: $new_drug})-[:HAS_ADVERSE_EFFECT]->(se:SideEffect)<-[:HAS_ADVERSE_EFFECT]-(cur:Drug)
WHERE cur.drug_id IN $current_drugs
RETURN cur.drug_id AS other_drug_id,
       cur.name AS other_drug_name,
       se.name AS side_effect,
       se.organ AS organ;

// 4. Safer Alternative Drugs (same treated condition, no Critical DDI, no contraindication)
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
LIMIT 10;
