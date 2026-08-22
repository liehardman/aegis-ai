"""Built-in ATLS-aligned medical protocols dataset.

This is a **synthetic educational dataset** modeled on Advanced Trauma Life
Support (ATLS) principles, NOT a substitute for clinical guidelines. It exists
so the Aegis demo can vectorize real protocols into Qdrant and run hybrid
search without external dependencies.

Each protocol has:
  - id, title, category
  - trauma_types (used for Qdrant payload filtering)
  - min_age, max_age (years; 0-120 covers all)
  - contraindications (list of strings)
  - risk_level: "low" | "medium" | "high" | "critical"
  - body: full text of the protocol (used for embedding + BM25 sparse vector)
  - key_terms: short list for sparse-vector boosting
  - source: citation string

DO NOT use this for actual patient care.
"""
from __future__ import annotations

from typing import Any


PROTOCOLS: list[dict[str, Any]] = [
    {
        "id": "ATLS-CRUSH-01",
        "title": "Crush Injury Resuscitation Protocol",
        "category": "trauma_resuscitation",
        "trauma_types": ["crush", "blast", "extremity"],
        "min_age": 16,
        "max_age": 120,
        "contraindications": ["known severe CHF", "end-stage renal disease without dialysis access"],
        "risk_level": "high",
        "body": (
            "For adult crush injury with hypotension (SBP < 90) and suspected hemorrhage: "
            "establish two large-bore IVs (14-16 gauge). Administer 1 liter warmed normal "
            "saline wide open as a bolus. Reassess blood pressure and pulse every 60 seconds. "
            "If SBP remains below 90 after the first liter, transition to balanced "
            "resuscitation with packed red blood cells, fresh frozen plasma, and platelets "
            "in a 1:1:1 ratio. Apply direct pressure or tourniquet proximal to the crush "
            "site. Monitor for hyperkalemia: obtain STAT ECG looking for peaked T waves. "
            "Administer 1g calcium gluconate IV if hyperkalemia suspected. Avoid "
            "potassium-containing fluids. Transport to trauma center with pre-notification."
        ),
        "key_terms": ["crush", "resuscitation", "normal saline", "hypotension", "hemorrhage", "tourniquet", "hyperkalemia"],
        "source": "ATLS 10th edition, synthesized for educational use",
    },
    {
        "id": "ATLS-HEM-02",
        "title": "Hemorrhagic Shock - Balanced Transfusion",
        "category": "trauma_resuscitation",
        "trauma_types": ["hemorrhage", "penetrating", "blunt"],
        "min_age": 16,
        "max_age": 120,
        "contraindications": [" Jehovah's Witness refusal", "known TACO risk per local protocol"],
        "risk_level": "critical",
        "body": (
            "Class III-IV hemorrhagic shock (SBP < 70, altered mental status, weak pulse): "
            "Initiate massive transfusion protocol. Administer PRBCs, FFP, and platelets "
            "in 1:1:1 ratio. Give 1g tranexamic acid (TXA) IV over 10 minutes if within 3 "
            "hours of injury. Avoid excessive crystalloid (> 1.5L total) to prevent "
            "dilutional coagulopathy. Target SBP 80-90 until hemorrhage controlled. "
            "Administer 1 unit PRBC for every 1 unit FFP. Reassess every 60 seconds. "
            "Transport to highest-level trauma center."
        ),
        "key_terms": ["hemorrhagic shock", "transfusion", "PRBC", "FFP", "TXA", "tranexamic acid", "massive transfusion", "bleeding", "hypotension"],
        "source": "ATLS 10th edition + Holcomb 2015 Pragmatic Randomized Trial, synthesized",
    },
    {
        "id": "ATLS-AIR-03",
        "title": "Trauma Airway Management Protocol",
        "category": "airway",
        "trauma_types": ["head", "face", "neck", "blunt", "penetrating"],
        "min_age": 12,
        "max_age": 120,
        "contraindications": ["suspected tracheal disruption without confirmation capability"],
        "risk_level": "high",
        "body": (
            "Indications for definitive airway: GCS <= 8, loss of protective reflexes, "
            "hypoxemia despite oxygen, severe facial trauma with airway compromise, "
            "penetrating neck trauma with expanding hematoma. Use rapid sequence "
            "intubation: pre-oxygenate 100% O2 for 3 minutes, administer induction "
            "(etomidate 0.3 mg/kg IV) and paralytic (rocuronium 1.0 mg/kg IV). Apply "
            "cricoid pressure (release if vomiting). Have surgical airway kit ready. "
            "Confirm tube placement with waveform capnography. If three attempts fail, "
            "proceed to surgical cricothyroidotomy."
        ),
        "key_terms": ["airway", "intubation", "RSI", "rapid sequence", "etomidate", "rocuronium", "cricothyroidotomy", "GCS"],
        "source": "ATLS 10th edition, synthesized",
    },
    {
        "id": "ATLS-TBI-04",
        "title": "Traumatic Brain Injury - Prehospital Management",
        "category": "neurotrauma",
        "trauma_types": ["head", "blunt", "fall"],
        "min_age": 10,
        "max_age": 120,
        "contraindications": ["none absolute; cerebral perfusion target varies"],
        "risk_level": "critical",
        "body": (
            "Severe TBI (GCS <= 8): Secure airway and maintain SpO2 > 94%. Avoid "
            "hypotension aggressively - even single SBP < 90 doubles mortality. "
            "Maintain SBP > 110. Elevate head of bed 30 degrees if spine cleared. "
            "Do NOT hyperventilate routinely. Reserve hyperventilation (target EtCO2 "
            "30-35) for signs of herniation (unilateral fixed dilated pupil, "
            "Cushing's triad). Consider hypertonic saline 3% 250mL bolus for "
            "suspected elevated ICP. Transport to trauma center with neurosurgery "
            "capability. Pre-notify receiving hospital."
        ),
        "key_terms": ["TBI", "head injury", "GCS", "cerebral perfusion", "hyperventilate", "ICP", "hypertonic saline"],
        "source": "Brain Trauma Foundation 4th edition, synthesized",
    },
    {
        "id": "ATLS-ANAPH-05",
        "title": "Anaphylaxis - Prehospital Epinephrine Protocol",
        "category": "medical_allergy",
        "trauma_types": ["allergic", "medical"],
        "min_age": 0,
        "max_age": 120,
        "contraindications": ["none absolute; anaphylaxis is a life-threatening emergency"],
        "risk_level": "critical",
        "body": (
            "Anaphylaxis (urticaria + respiratory compromise OR hypotension + suspected "
            "allergen exposure): Administer epinephrine 0.3-0.5 mg IM (0.3 mg for "
            "adult EpiPen, 0.5 mg for adult manual injection) in the anterolateral "
            "thigh. May repeat every 5-15 minutes if no improvement. Adult IM dose "
            "is 0.01 mg/kg of 1:1000 (max 0.5 mg). For pediatric: 0.01 mg/kg IM "
            "(0.15 mg for 7.5-25 kg, 0.3 mg for > 25 kg). Supplemental O2. "
            "Albuterol nebulizer for bronchospasm. IV diphenhydramine 25-50 mg. "
            "Transport promptly, monitor for biphasic reaction."
        ),
        "key_terms": ["anaphylaxis", "epinephrine", "EpiPen", "IM", "urticaria", "allergic reaction", "bronchospasm"],
        "source": "AAAAI 2020 anaphylaxis guidelines, synthesized",
    },
    {
        "id": "ATLS-BURN-06",
        "title": "Adult Burn Fluid Resuscitation (Parkland)",
        "category": "burn",
        "trauma_types": ["burn", "thermal", "chemical"],
        "min_age": 14,
        "max_age": 120,
        "contraindications": ["pediatric patients require modified formula (Galveston)"],
        "risk_level": "high",
        "body": (
            "Adult burns > 20% total body surface area (TBSA): use Parkland formula. "
            "Total fluid = 4 mL x kg x %TBSA (second + third degree only) of "
            "Lactated Ringer's. Give half in first 8 hours from time of injury, "
            "remaining half over next 16 hours. Target urine output 0.5 mL/kg/hr. "
            "Reassess every 30 minutes. If urine output below target, increase "
            "rate by 25%. If above target, decrease by 25%. Avoid hypothermia - "
            "warm all fluids. Cover burn sites with clean dry dressing. Do NOT "
            "apply ice. Transport to burn center for > 20% TBSA, face/hands/"
            "perineum involvement, or electrical/chemical burns."
        ),
        "key_terms": ["burn", "Parkland", "TBSA", "Lactated Ringer's", "fluid resuscitation", "thermal"],
        "source": "ABA 2024 burn resuscitation guidelines, synthesized",
    },
    {
        "id": "ATLS-CSPINE-07",
        "title": "Cervical Spine Immobilization Protocol",
        "category": "spine",
        "trauma_types": ["spine", "fall", "blunt", "diving"],
        "min_age": 8,
        "max_age": 120,
        "contraindications": ["none absolute; pediatric needs appropriately sized collar"],
        "risk_level": "medium",
        "body": (
            "Indications for spinal immobilization: significant mechanism (fall > 3m, "
            "high-speed MVC, diving injury), neck pain, focal neurologic deficit, "
            "altered mental status, intoxication, distracting injury. Apply "
            "appropriately sized rigid cervical collar. Secure torso to long spine "
            "board with straps at chest, hips, knees. Pad under head for adult, "
            "under shoulders for pediatric. Avoid log-rolling on hard surface "
            "for prolonged periods - pressure injury risk. Document neurologic "
            "exam before and after immobilization."
        ),
        "key_terms": ["c-spine", "cervical", "immobilization", "spinal", "collar", "backboard"],
        "source": "NEXUS + Canadian C-Spine Rule, synthesized",
    },
    {
        "id": "ATLS-PEA-08",
        "title": "Cardiac Arrest - Trauma PEA Protocol",
        "category": "cardiac",
        "trauma_types": ["cardiac", "blunt", "penetrating", "hypovolemia"],
        "min_age": 16,
        "max_age": 120,
        "contraindications": ["medical PEA follows standard ACLS"],
        "risk_level": "critical",
        "body": (
            "Traumatic cardiac arrest typically presents as PEA. Treat reversible "
            "causes first (H&T): Hypovolemia (most common in trauma) - control "
            "hemorrhage aggressively, infuse blood products. Tension pneumothorax "
            "bilaterally - needle decompress 2nd ICS midclavicular OR 5th ICS "
            "anterior axillary line. Cardiac tamponade - pericardiocentesis if "
            "trained. Begin chest compressions at 100-120/min, depth 2-2.4 inches. "
            "Administer epinephrine 1 mg IV every 3-5 minutes. Consider bilateral "
            "thoracostomy for suspected tension pneumothorax in traumatic arrest. "
            "Transport to trauma center with ROSC-focused care. Document down-time."
        ),
        "key_terms": ["cardiac arrest", "PEA", "trauma arrest", "thoracostomy", "epinephrine", "tamponade", "tension pneumothorax"],
        "source": "ATLS + ACLS 2020, synthesized",
    },
    {
        "id": "ATLS-PED-09",
        "title": "Pediatric Trauma Assessment - Weight Estimation",
        "category": "pediatric",
        "trauma_types": ["pediatric", "blunt", "fall"],
        "min_age": 0,
        "max_age": 14,
        "contraindications": ["none"],
        "risk_level": "medium",
        "body": (
            "Pediatric weight estimation (Broselow-Luten or Parkland): For age "
            "1-10 years, estimated weight kg = (age x 2) + 8. Use Broselow tape "
            "if available for length-based estimation. Pediatric drug doses are "
            "weight-based and prone to 10-fold errors - always cross-check. "
            "Pediatric trauma scoring: Pediatric Trauma Score (PTS) < 9 indicates "
            "need for trauma center. Hypotension in children: SBP < 70 + 2 x age "
            "(years). Children compensate well - hypotension is late sign. "
            "Capillary refill > 2 seconds = shock until proven otherwise."
        ),
        "key_terms": ["pediatric", "Broselow", "weight estimation", "child", "hypotension", "PTS"],
        "source": "PALS + ATLS pediatric supplement, synthesized",
    },
    {
        "id": "ATLS-CHEM-10",
        "title": "Chemical Exposure - Decontamination Protocol",
        "category": "hazmat",
        "trauma_types": ["chemical", "burn", "industrial"],
        "min_age": 0,
        "max_age": 120,
        "contraindications": ["do not delay lifesaving airway/breathing for decon"],
        "risk_level": "high",
        "body": (
            "Chemical exposure: prioritize ABCs first, then decontamination. "
            "Remove patient from source. Strip all clothing - removes 80-90% of "
            "contaminant. Brush dry chemicals off before water irrigation. "
            "Irrigate liquid chemicals with copious water for minimum 15 minutes. "
            "For eye exposure: irrigate with sterile saline or water for 15-20 "
            "minutes, check pH. Specific antidotes: organophosphates -> atropine "
            "1-2 mg IV + pralidoxime 600 mg IM; cyanide -> hydroxocobalamin 5g IV; "
            "HF burns -> calcium gluconate gel. Notify receiving hospital of "
            "specific agent for PPE preparation."
        ),
        "key_terms": ["chemical", "decontamination", "irrigation", "organophosphate", "cyanide", "hydroxocobalamin", "HF"],
        "source": "Hazmat WMD field guide, synthesized",
    },
    {
        "id": "ATLS-OB-11",
        "title": "Trauma in Pregnancy - Modified Assessment",
        "category": "obstetric",
        "trauma_types": ["obstetric", "blunt", "fall"],
        "min_age": 12,
        "max_age": 55,
        "contraindications": ["none; pregnancy modifies normal values"],
        "risk_level": "high",
        "body": (
            "Trauma in pregnancy: mother is priority - stabilize maternal ABCs "
            "first. After 20 weeks, uterus compresses IVC in supine position - "
            "tilt patient 15-30 degrees left lateral OR manually displace uterus. "
            "Pregnant patients maintain normal BP until 30% blood loss - hypotension "
            "is late sign. Increase IV fluid volume by 50%. Assess fetal heart "
            "tones if equipment available (normal 110-160). Rh-negative mother + "
            "trauma -> administer RhoGAM within 72 hours. Vaginal bleeding + "
            "trauma = possible abruption or placenta previa. Transport to trauma "
            "center with obstetric capability."
        ),
        "key_terms": ["pregnancy", "pregnant", "obstetric", "IVC compression", "RhoGAM", "abruption", "fetal"],
        "source": "ACOG trauma in pregnancy, synthesized",
    },
    {
        "id": "ATLS-AMP-12",
        "title": "Traumatic Amputation - Field Management",
        "category": "musculoskeletal",
        "trauma_types": ["amputation", "crush", "blast", "extremity"],
        "min_age": 5,
        "max_age": 120,
        "contraindications": ["partial amputation with intact circulation - do not complete"],
        "risk_level": "high",
        "body": (
            "Traumatic amputation: control hemorrhage with direct pressure, then "
            "tourniquet if needed (apply 2-3 inches proximal to amputation, "
            "tighten until bleeding stops, document time). Immobilize the "
            "stump with bulky dressing. Recover amputated part: rinse gently "
            "with sterile saline, wrap in sterile gauze, place in waterproof "
            "plastic bag, place bag on ice (NOT directly on ice). Do NOT "
            "soak amputated part in water or saline. Transport patient and "
            "part together to facility with replant capability. Time to "
            "replantation critical: < 6 hours for warm ischemia, < 12 hours "
            "cold. Mark bag with patient ID, time of injury, time of cooling."
        ),
        "key_terms": ["amputation", "tourniquet", "replantation", "ischemia", "extremity", "hemorrhage"],
        "source": "ATLS + replantation guidelines, synthesized",
    },
    {
        "id": "ATLS-SUCK-13",
        "title": "Sucking Chest Wound - Occlusive Dressing",
        "category": "thoracic",
        "trauma_types": ["penetrating", "thoracic", "chest"],
        "min_age": 5,
        "max_age": 120,
        "contraindications": ["none; tension pneumothorax requires decompression"],
        "risk_level": "high",
        "body": (
            "Sucking chest wound (open pneumothorax): apply occlusive dressing - "
            "vented chest seal preferred (Asherman, HyFin) over wound. If no "
            "vented seal, use 3-sided occlusive dressing (tape 3 sides, leave 1 "
            "untaped to allow air escape). Monitor for tension pneumothorax: "
            "increasing respiratory distress, hypoxia, tracheal deviation, "
            "absent breath sounds, JVD. If tension develops, remove dressing "
            "momentarily to release air, then reapply. Consider needle "
            "decompression 2nd ICS midclavicular or 5th ICS anterior axillary "
            "line with 14-gauge needle. Position patient injured-side down to "
            "protect uninjured lung."
        ),
        "key_terms": ["sucking chest wound", "occlusive dressing", "chest seal", "tension pneumothorax", "needle decompression"],
        "source": "TCCC + ATLS thoracic, synthesized",
    },
    {
        "id": "ATLS-PELV-14",
        "title": "Pelvic Fracture - Binder Protocol",
        "category": "musculoskeletal",
        "trauma_types": ["blunt", "pelvic", "fall", "crush"],
        "min_age": 14,
        "max_age": 120,
        "contraindications": ["isolated hip dislocation without pelvic ring instability"],
        "risk_level": "high",
        "body": (
            "Suspected unstable pelvic fracture (lateral compression, "
            "anteroposterior compression, vertical shear): Apply pelvic binder "
            "at level of greater trochanters (NOT iliac crest). Tighten until "
            "legs internally rotate and stable. Goal: reduce pelvic volume and "
            "tamponade venous bleeding. Avoid repeated rocking of pelvis - one "
            "assessment only. Monitor for genitourinary injury: blood at "
            "urethral meatus, perineal hematoma, high-riding prostate. Do NOT "
            "place Foley if urethral injury suspected. Transport supine, "
            "consider traction for vertical shear. Pre-notify trauma center - "
            "pelvic fractures can bleed 3+ liters into retroperitoneum."
        ),
        "key_terms": ["pelvic fracture", "binder", "pelvis", "retroperitoneal", "trochanter", "hemorrhage"],
        "source": "ATLS pelvic fracture guidelines, synthesized",
    },
    {
        "id": "ATLS-HYP-15",
        "title": "Hypothermia - Prehospital Rewarming",
        "category": "environmental",
        "trauma_types": ["environmental", "exposure", "submersion"],
        "min_age": 0,
        "max_age": 120,
        "contraindications": ["none; handle hypothermic patients gently to prevent V-fib"],
        "risk_level": "medium",
        "body": (
            "Hypothermia classification: mild 35-32C, moderate 32-28C, severe "
            "< 28C. Handle all hypothermic patients gently - rough handling can "
            "trigger V-fib. Remove wet clothing, dry patient, insulate with "
            "blankets. Mild: passive rewarming, warm fluids PO if alert. "
            "Moderate: active external rewarming - warmed IV fluids (40-42C), "
            "heated blankets, warm packs to axilla/groin. Severe: do NOT "
            "rewarm extremities first - afterdrop can cause V-fib. Pulse may "
            "be very slow - check for 60 seconds before declaring death. CPR "
            "indicated only if no pulse after 60 seconds. Defibrillation "
            "limited to 3 attempts if < 30C. Continue CPR during rewarming."
        ),
        "key_terms": ["hypothermia", "rewarming", "V-fib", "afterdrop", "hypothermic", "exposure"],
        "source": "Wilderness Medical Society hypothermia guidelines, synthesized",
    },
    {
        "id": "ATLS-HEAT-16",
        "title": "Heat Stroke - Emergent Cooling Protocol",
        "category": "environmental",
        "trauma_types": ["environmental", "heat"],
        "min_age": 5,
        "max_age": 120,
        "contraindications": ["avoid cold water immersion for elderly with cardiac history"],
        "risk_level": "high",
        "body": (
            "Heat stroke (core temp > 40C + altered mental status): initiate "
            "cooling IMMEDIATELY - mortality increases with time at high temp. "
            "Remove clothing. Best: cold water immersion (target water 2-15C). "
            "If immersion not available: continuous misting with fans, ice packs "
            "to neck/axilla/groin, wet sheet with airflow. Stop cooling at "
            "core temp 39C to prevent overshoot. Do NOT give antipyretics "
            "(acetaminophen, NSAIDs) - ineffective in heat stroke. IV fluids: "
            "1-2 liters cooled normal saline. Monitor for shivering - treat "
            "with benzodiazepines (lorazepam 1-2 mg IV) as shivering generates "
            "heat. Watch for rhabdomyolysis: dark urine, elevated CK. Transport "
            "with continued cooling."
        ),
        "key_terms": ["heat stroke", "cooling", "hyperthermia", "immersion", "rhabdomyolysis", "core temp"],
        "source": "ACSM + NATA exertional heat illness, synthesized",
    },
    {
        "id": "ATLS-DROWN-17",
        "title": "Drowning - Prehospital Resuscitation",
        "category": "environmental",
        "trauma_types": ["submersion", "drowning", "environmental"],
        "min_age": 0,
        "max_age": 120,
        "contraindications": ["none"],
        "risk_level": "high",
        "body": (
            "Drowning: begin rescue breathing as soon as possible - in water "
            "if trained, on land otherwise. Do NOT attempt chest compressions "
            "in water. For pulseless patient: CPR starting with rescue breaths "
            "(30:2 ratio). Consider cervical spine injury if diving accident - "
            "immobilize. Administer 100% O2 via NRB or BVM. If respiratory "
            "distress with spontaneous breathing: CPAP or BVM with PEEP. "
            "Vomiting common during resuscitation - roll patient, suction, "
            "resume CPR. Transport ALL drowning patients even if asymptomatic "
            "- delayed pulmonary edema possible. Document submersion time, "
            "water temperature, fresh vs salt water. Target SpO2 > 94%. "
            "Therapeutic hypothermia per local post-cardiac arrest protocol."
        ),
        "key_terms": ["drowning", "submersion", "rescue breathing", "CPR", "PEEP", "pulmonary edema"],
        "source": "ILCOR + AHA drowning, synthesized",
    },
    {
        "id": "ATLS-STING-18",
        "title": "Venomous Snakebite - Field Management",
        "category": "envenomation",
        "trauma_types": ["snakebite", "envenomation", "wilderness"],
        "min_age": 0,
        "max_age": 120,
        "contraindications": ["do NOT apply ice, do NOT cut wound, do NOT apply tourniquet"],
        "risk_level": "high",
        "body": (
            "Pit viper (rattlesnake, copperhead, cottonmouth) envenomation: "
            "Move patient away from snake. Immobilize affected limb at heart "
            "level. Remove rings, watches, constrictive clothing - swelling "
            "expected. Mark leading edge of swelling with time. Do NOT apply "
            "ice, do NOT cut wound, do NOT apply tourniquet, do NOT attempt "
            "to suck venom. Transport promptly - antivenom (CroFab) is the "
            "definitive treatment and only given in hospital. Monitor vitals "
            "every 5 minutes. Watch for: hypotension, altered mental status, "
            "bleeding, fasciculations. Be prepared to intubate if airway "
            "swelling (especially Mojave rattlesnake neurotoxin). Coral snake "
            "bite: different presentation, delayed neurotoxicity - transport "
            "all coral snake bites for observation."
        ),
        "key_terms": ["snakebite", "rattlesnake", "envenomation", "CroFab", "antivenom", "venom"],
        "source": "AAPCC snakebite guidelines, synthesized",
    },
    {
        "id": "ATLS-CO-19",
        "title": "Carbon Monoxide Poisoning - High Flow O2",
        "category": "toxicology",
        "trauma_types": ["toxic", "CO", "inhalation"],
        "min_age": 0,
        "max_age": 120,
        "contraindications": ["none; treat empirically if suspected"],
        "risk_level": "high",
        "body": (
            "Carbon monoxide poisoning: remove from exposure immediately. "
            "Administer 100% O2 via non-rebreather mask at 15 L/min (decreases "
            "CO half-life from 320 min to 80 min). Check SpCO if monitor "
            "available. Pulse oximetry unreliable - falsely normal in CO "
            "poisoning. Symptoms correlate with levels: 0-10% normal "
            "(smokers), 10-20% headache/dyspnea, 20-30% throbbing headache, "
            "30-40% severe headache/nausea, 40-50% confusion/syncope, "
            ">50% seizures/coma. Indications for hyperbaric O2: loss of "
            "consciousness, neurologic symptoms, cardiac instability, "
            "SpCO > 25% (or > 20% pregnant). Transport to facility with "
            "hyperbaric chamber if indicated. Pregnant patients: lower "
            "threshold for HBO (fetal Hb binds CO more tightly)."
        ),
        "key_terms": ["carbon monoxide", "CO", "hyperbaric", "SpCO", "oxygen", "poisoning"],
        "source": "ACMT CO guidelines, synthesized",
    },
    {
        "id": "ATLS-SEIZ-20",
        "title": "Active Seizure - Prehospital Management",
        "category": "neurology",
        "trauma_types": ["neurologic", "seizure", "medical"],
        "min_age": 0,
        "max_age": 120,
        "contraindications": ["none in active seizure"],
        "risk_level": "high",
        "body": (
            "Active seizure > 5 minutes = status epilepticus (emergency). "
            "Protect patient from injury - clear area, pad head, do NOT "
            "restrain. Do NOT place anything in mouth. Position lateral "
            "recumbent if possible to maintain airway. Establish IV access. "
            "First-line: lorazepam 4 mg IV (2 mg if elderly) or diazepam "
            "10 mg IV. May repeat once at 5 minutes. If no IV: midazolam "
            "10 mg IM (5 mg if < 40kg). Second-line if continued: "
            "fosphenytoin 20 mg PE/kg IV at 150 mg PE/min. Check glucose - "
            "if < 60 mg/dL, administer 25g dextrose IV (or glucagon 1 mg IM "
            "if no IV). Thiamine 100 mg IV first if alcohol use suspected. "
            "Transport for evaluation of etiology."
        ),
        "key_terms": ["seizure", "status epilepticus", "lorazepam", "diazepam", "midazolam", "benzodiazepine"],
        "source": "AES + NCSL status epilepticus, synthesized",
    },
    {
        "id": "ATLS-STEMI-21",
        "title": "STEMI - Prehospital Field Triage",
        "category": "cardiac",
        "trauma_types": ["cardiac", "medical"],
        "min_age": 30,
        "max_age": 120,
        "contraindications": ["none absolute; aspirin contraindicated in true allergy"],
        "risk_level": "critical",
        "body": (
            "STEMI (ST-elevation MI): give 325 mg chewable aspirin NOW (if no "
            "true allergy). Administer O2 only if SpO2 < 90. Obtain 12-lead "
            "ECG and transmit to receiving hospital. Nitroglycerin "
            "0.4 mg sublingual q5min x 3 for chest pain (contraindicated "
            "if SBP < 90, recent PDE-5 inhibitor, RV infarct). Morphine 2-4 "
            "mg IV for refractory pain (use cautiously - may delay antiplatelet "
            "absorption). Transport to PCI-capable facility - target first "
            "medical contact to balloon < 90 minutes. If transport time "
            "> 30 min to PCI center, consider fibrinolysis per local protocol "
            "if no contraindications. Pre-notify receiving facility - activates "
            "cath lab."
        ),
        "key_terms": ["STEMI", "MI", "aspirin", "PCI", "ECG", "nitroglycerin", "cath lab"],
        "source": "AHA STEMI 2022, synthesized",
    },
    {
        "id": "ATLS-STROKE-22",
        "title": "Acute Stroke - Prehospital Triage",
        "category": "neurology",
        "trauma_types": ["neurologic", "stroke", "medical"],
        "min_age": 18,
        "max_age": 120,
        "contraindications": ["none absolute; document tPA exclusions for hospital"],
        "risk_level": "critical",
        "body": (
            "Acute stroke: time = brain. Establish last known well (LKW) time "
            "precisely. Perform Cincinnati Prehospital Stroke Scale (CPSS): "
            "facial droop, arm drift, speech abnormality. If any 1 of 3 "
            "positive -> stroke alert. If LKW < 4.5 hours -> transport to "
            "comprehensive stroke center (CSC) for possible tPA. If LKW "
            "< 24 hours and large vessel occlusion suspected (LAMS > 4 or "
            "RACE > 5) -> consider transport to thrombectomy-capable center. "
            "Do NOT lower BP unless > 220/120 (or > 185/110 if candidate "
            "for tPA). Glucose check - rule out hypoglycemia mimicking stroke. "
            "Pre-notify receiving hospital. Document LKW, CPSS, glucose, BP. "
            "Transport head elevated 30 degrees."
        ),
        "key_terms": ["stroke", "tPA", "Cincinnati", "CPSS", "LKW", "thrombectomy", "last known well"],
        "source": "AHA ASA stroke guidelines, synthesized",
    },
    {
        "id": "ATLS-OP-23",
        "title": "Opioid Overdose - Naloxone Protocol",
        "category": "toxicology",
        "trauma_types": ["overdose", "opioid", "medical"],
        "min_age": 0,
        "max_age": 120,
        "contraindications": ["true allergy (extremely rare)"],
        "risk_level": "high",
        "body": (
            "Opioid overdose (respiratory depression, miosis, decreased "
            "responsiveness): ventilate first with BVM 100% O2 prior to "
            "naloxone - prevents acute lung injury from sudden arousal. "
            "Administer naloxone: adult 0.4-2 mg IV/IM/IN (4 mg IN preferred "
            "if no IV). Pediatric: 0.1 mg/kg. Titrate to respiratory rate "
            "> 12, NOT full alertness - prevents withdrawal + agitation. "
            "Repeat every 2-3 minutes as needed (half-life shorter than most "
            "opioids). Monitor for re-narcotization: fentanyl/methadone can "
            "outlast naloxone. Transport all overdose patients even if "
            "reversed - re-sedation common. Co-administer thiamine + "
            "glucose if altered mental status etiology uncertain."
        ),
        "key_terms": ["naloxone", "Narcan", "opioid", "overdose", "fentanyl", "respiratory depression"],
        "source": "ACMT opioid guidelines, synthesized",
    },
    {
        "id": "ATLS-ASTHMA-24",
        "title": "Acute Severe Asthma - Prehospital",
        "category": "respiratory",
        "trauma_types": ["respiratory", "asthma", "medical"],
        "min_age": 2,
        "max_age": 120,
        "contraindications": ["none absolute"],
        "risk_level": "high",
        "body": (
            "Severe asthma exacerbation (inability to speak full sentences, "
            "RR > 30, SpO2 < 90, accessory muscle use): Administer O2 to "
            "target SpO2 94-98%. Albuterol 5 mg + ipratropium 0.5 mg "
            "nebulized, repeat q20min x 3 (or continuous). If no response "
            "or impending fatigue: IV magnesium sulfate 2g over 20 minutes "
            "(bronchodilator). Consider IM epinephrine 0.3 mg for anaphylaxis "
            "mimic or refractory bronchospasm. Steroids: methylprednisolone "
            "125 mg IV OR prednisone 60 mg PO. Watch for silent chest - "
            "absent wheeze + poor air movement = pre-arrest. Bilevel PPV "
            "(BiPAP) may prevent intubation. Avoid sedatives. CPAP/"
            "BiPAV contraindicated if altered mental status."
        ),
        "key_terms": ["asthma", "albuterol", "ipratropium", "magnesium", "steroid", "bronchospasm"],
        "source": "NHLBI + GINA asthma guidelines, synthesized",
    },
    {
        "id": "ATLS-GI-25",
        "title": "GI Bleed - Prehospital Stabilization",
        "category": "medical",
        "trauma_types": ["GI", "bleed", "medical"],
        "min_age": 18,
        "max_age": 120,
        "contraindications": ["none absolute"],
        "risk_level": "medium",
        "body": (
            "Acute GI bleed (hematemesis, melena, hematochezia): Assess for "
            "shock - hypotension, tachycardia, altered mental status. Two "
            "large-bore IVs. Normal saline bolus 500mL, reassess, repeat "
            "if needed. Target SBP > 90. Restrict crystalloid if known "
            "cirrhosis (worsens coagulopathy + ascites). Position lateral "
            "recumbent if vomiting - aspiration risk. Suction available. "
            "Determine anticoagulant use - document for hospital. Avoid "
            "NSAIDs. If known varices + bleeding: octreotide 50 mcg IV "
            "bolus + 50 mcg/hr infusion per local protocol. Antibiotics "
            "(ceftriaxone 1g IV) in cirrhotic patients - decreases "
            "infection-related mortality. Transport to facility with GI/"
            "interventional capabilities. Pre-notify for possible transfusion."
        ),
        "key_terms": ["GI bleed", "hematemesis", "melena", "octreotide", "varices", "cirrhosis"],
        "source": "ACG GI bleed guidelines, synthesized",
    },
]


# Synthetic historical triage cases for the similar_triage_cases collection.
# These are completely fictional but realistic-looking scenarios for demo
# purposes - they let Aegis retrieve "past resolved trauma cases" for risk
# tiering.
SAMPLE_CASES: list[dict[str, Any]] = [
    {
        "id": "CASE-2026-0001",
        "primary_trauma": "crush_leg",
        "initial_vitals": {"sbp": 82, "dbp": 50, "hr": 134, "rr": 24, "spo2": 94, "gcs": 15},
        "interventions": ["tourniquet", "1L NS bolus", "pain management"],
        "outcome_status": "survived",
        "outcome_los_days": 8,
        "er_department_assigned": "trauma_surgery",
        "risk_tier": "high",
        "summary": "35M crush injury left leg, SBP 82/50, responded to 1L NS.",
    },
    {
        "id": "CASE-2026-0002",
        "primary_trauma": "penetrating_chest",
        "initial_vitals": {"sbp": 70, "dbp": 40, "hr": 140, "rr": 32, "spo2": 88, "gcs": 13},
        "interventions": ["chest seal", "needle decompression", "1L NS", "PRBC x2"],
        "outcome_status": "survived",
        "outcome_los_days": 14,
        "er_department_assigned": "trauma_surgery",
        "risk_tier": "critical",
        "summary": "28M GSW chest, tension pneumo, decompressed, transfused.",
    },
    {
        "id": "CASE-2026-0003",
        "primary_trauma": "head_blunt",
        "initial_vitals": {"sbp": 150, "dbp": 90, "hr": 60, "rr": 8, "spo2": 96, "gcs": 6},
        "interventions": ["RSI", "vent", "3% saline", "transport neurosurg"],
        "outcome_status": "deceased",
        "outcome_los_days": 3,
        "er_department_assigned": "neurotrauma",
        "risk_tier": "critical",
        "summary": "55F fall 20ft, GCS 6, herniation signs, deceased.",
    },
    {
        "id": "CASE-2026-0004",
        "primary_trauma": "anaphylaxis",
        "initial_vitals": {"sbp": 78, "dbp": 45, "hr": 130, "rr": 28, "spo2": 90, "gcs": 14},
        "interventions": ["epi 0.3mg IM", "diphenhydramine", "albuterol", "fluid bolus"],
        "outcome_status": "survived",
        "outcome_los_days": 1,
        "er_department_assigned": "emergency_medicine",
        "risk_tier": "critical",
        "summary": "42F bee sting, anaphylaxis, epi IM, full recovery.",
    },
    {
        "id": "CASE-2026-0005",
        "primary_trauma": "burn_thermal",
        "initial_vitals": {"sbp": 110, "dbp": 70, "hr": 110, "rr": 22, "spo2": 96, "gcs": 15},
        "interventions": ["Parkland resuscitation", "wound care", "transport burn center"],
        "outcome_status": "survived",
        "outcome_los_days": 21,
        "er_department_assigned": "burn_center",
        "risk_tier": "high",
        "summary": "30M 35% TBSA burn, Parkland formula, transferred to burn center.",
    },
    {
        "id": "CASE-2026-0006",
        "primary_trauma": "pediatric_fall",
        "initial_vitals": {"sbp": 90, "dbp": 60, "hr": 130, "rr": 28, "spo2": 98, "gcs": 14},
        "interventions": ["c-spine immobilization", "head CT", "observation"],
        "outcome_status": "survived",
        "outcome_los_days": 2,
        "er_department_assigned": "pediatric_trauma",
        "risk_tier": "medium",
        "summary": "7F fall from bike, c-spine precaution, mild TBI observed.",
    },
    {
        "id": "CASE-2026-0007",
        "primary_trauma": "stemi",
        "initial_vitals": {"sbp": 100, "dbp": 65, "hr": 95, "rr": 20, "spo2": 95, "gcs": 15},
        "interventions": ["aspirin", "nitro", "transport PCI center"],
        "outcome_status": "survived",
        "outcome_los_days": 4,
        "er_department_assigned": "cardiology",
        "risk_tier": "critical",
        "summary": "62M STEMI anterior, PCI door-to-balloon 65 min, stent placed.",
    },
    {
        "id": "CASE-2026-0008",
        "primary_trauma": "stroke",
        "initial_vitals": {"sbp": 195, "dbp": 110, "hr": 80, "rr": 16, "spo2": 97, "gcs": 12},
        "interventions": ["stroke alert", "transport CSC", "tPA"],
        "outcome_status": "survived",
        "outcome_los_days": 7,
        "er_department_assigned": "stroke_service",
        "risk_tier": "critical",
        "summary": "70M R MCA stroke, LKW 90 min, tPA given, good recovery.",
    },
]


def all_protocols() -> list[dict[str, Any]]:
    """Return all built-in protocols (immutable reference)."""
    return [dict(p) for p in PROTOCOLS]


def all_cases() -> list[dict[str, Any]]:
    """Return all built-in historical cases."""
    return [dict(c) for c in SAMPLE_CASES]
