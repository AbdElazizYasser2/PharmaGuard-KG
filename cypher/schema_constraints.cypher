CREATE CONSTRAINT drug_id_unique IF NOT EXISTS FOR (d:Drug) REQUIRE d.drug_id IS UNIQUE;
CREATE CONSTRAINT condition_name_unique IF NOT EXISTS FOR (c:MedicalCondition) REQUIRE c.name IS UNIQUE;
CREATE CONSTRAINT side_effect_name_unique IF NOT EXISTS FOR (s:SideEffect) REQUIRE s.name IS UNIQUE;
CREATE CONSTRAINT drug_class_name_unique IF NOT EXISTS FOR (dc:DrugClass) REQUIRE dc.name IS UNIQUE;
CREATE CONSTRAINT patient_id_unique IF NOT EXISTS FOR (p:Patient) REQUIRE p.patient_id IS UNIQUE;
CREATE INDEX drug_name_idx IF NOT EXISTS FOR (d:Drug) ON (d.name);
CREATE INDEX drug_generic_idx IF NOT EXISTS FOR (d:Drug) ON (d.generic_name);
