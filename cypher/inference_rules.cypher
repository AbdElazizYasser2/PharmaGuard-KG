// Reference copy of the inference queries run by src/inference_engine.py.
// Parameters: $new_drug (drug_id), $current_drugs (list of drug_id), $conditions (list of names).

// IR-01  Direct drug-drug interaction (INTERACTS_WITH is stored once per pair)
MATCH (new:Drug {drug_id: $new_drug})-[r:INTERACTS_WITH]-(cur:Drug)
WHERE cur.drug_id IN $current_drugs
RETURN cur.drug_id AS other_drug_id,
       cur.name AS other_drug_name,
       r.severity AS severity,
       r.description AS description
ORDER BY CASE r.severity WHEN 'Critical' THEN 0 ELSE 1 END, cur.name;

// IR-02 / IR-03  Direct and class-inherited contraindications
MATCH (new:Drug {drug_id: $new_drug})-[r:CONTRAINDICATED_FOR]->(c:MedicalCondition)
WHERE c.name IN $conditions
RETURN c.name AS condition, null AS via_class, r.reason AS reason
UNION
MATCH (new:Drug {drug_id: $new_drug})-[:BELONGS_TO]->(dc:DrugClass)
      -[r:CONTRAINDICATED_FOR]->(c:MedicalCondition)
WHERE c.name IN $conditions
RETURN c.name AS condition, dc.name AS via_class, r.reason AS reason;

// IR-04  Cumulative toxicity: overlapping adverse effects
MATCH (new:Drug {drug_id: $new_drug})-[:HAS_ADVERSE_EFFECT]->(se:SideEffect)
      <-[:HAS_ADVERSE_EFFECT]-(cur:Drug)
WHERE cur.drug_id IN $current_drugs
RETURN cur.drug_id AS other_drug_id,
       cur.name AS other_drug_name,
       se.name AS side_effect,
       se.organ AS organ
ORDER BY se.organ, se.name, cur.name;

// IR-05  Safer alternatives: same treated condition, no Critical DDI, no contraindication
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
       moderate_interactions AS moderate_interactions;
