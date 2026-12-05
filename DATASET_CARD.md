---
license: cc-by-4.0
task_categories:
  - tabular-classification
pretty_name: Sri Lanka Day-1 Leptospirosis Clinical Triage Dataset
language:
  - en
tags:
  - healthcare
  - clinical-triage
  - leptospirosis
  - sri-lanka
  - tabular
  - explainable-ai
size_categories:
  - 1K<n<10K
---

# Sri Lanka Day-1 Leptospirosis Clinical Triage Dataset

## 1. Dataset Overview & Public Health Relevance

Leptospirosis is a life-threatening zoonotic bacterial infection endemic across Sri Lanka's wet, intermediate, and dry agricultural zones, with pronounced seasonal surges tied to the Southwest (Yala, May–September) and Northeast (Maha, October–January) monsoons and paddy cultivation cycles. Early clinical presentation closely mimics dengue, viral hepatitis, and other undifferentiated acute febrile illnesses, while gold-standard confirmatory tests (quantitative PCR and paired Microscopic Agglutination Test [MAT]) are centralized, delayed, or unavailable at first point of care.

This processed dataset (`sl_leptospirosis_day1_triage.csv`, with deterministic stratified 80/20 splits `train.csv` and `test.csv`) provides a **leakage-free Day-1 admission triage benchmark** derived from multi-center Sri Lankan hospital surveillance data. All confirmatory test results, post-admission longitudinal trajectories (Days 2–10), ICU outcomes, and administrative identifiers have been strictly excluded so models rely solely on information available at initial clinical presentation.

- **Total records**: `1,734` patients (`2016–2019`)
- **Train / Test split**: `1,387` train (`80%`) / `347` test (`20%`), stratified by `leptospirosis_confirmed` (`random_state=42`)
- **Class balance**:
  - **Full**: `591` Confirmed (`34.08%`) / `1,143` Not detected (`65.92%`)
  - **Train**: `473` Confirmed (`34.10%`) / `914` Not detected (`65.90%`)
  - **Test**: `118` Confirmed (`34.01%`) / `229` Not detected (`65.99%`)
- **Columns**: `103` total (`2` audit-only columns + `100` Day-1 model features + `1` binary target)

---

## 2. Original Source & Citation

Derived from the multi-center Sri Lankan leptospirosis clinical surveillance cohort curated by researchers at **Rajarata University of Sri Lanka**, **University of Peradeniya**, and **Yale University**:

- **Paper**: *Data in Brief* (Elsevier, 2022) — DOI: [`10.1016/j.dib.2022.108378`](https://doi.org/10.1016/j.dib.2022.108378)
- **Original Repository**: Mendeley Data (`zmxmp42g9p`)
- **Hugging Face Dataset**: [`LahiruPramuditha2003/sl-leptospirosis-triage-app`](https://huggingface.co/datasets/LahiruPramuditha2003/sl-leptospirosis-triage-app)
- **DagsHub MLflow Experiments**: [`sl-leptospirosis-triage-ml.mlflow`](https://dagshub.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml.mlflow)
- **GitHub Repository**: [`LahiruPramuditha2003/sl-leptospirosis-triage-ml`](https://github.com/LahiruPramuditha2003/sl-leptospirosis-triage-ml)
- **License**: CC BY 4.0

### Downstream Production Benchmark (`EBM_v3_XAI_Optuna_Tuned`)
- **Engineered Schema**: `24` Day-1 features derived from the `100` Day-1 columns via `ClinicalFeatureEngineer` (`src/features.py`)
- **Held-Out Test Metrics (`n = 347`)**: `ROC-AUC = 0.724`, `PR-AUC = 0.587`, `Brier Score = 0.194`, Clinical F2 Threshold = `0.289` (`Sensitivity = 0.797`, `Specificity = 0.480`)

---

## 3. Column Schema Dictionary (`103` Columns)

> **CSV Reading Note**: `TertiaryEducation` contains the valid string category `'None'` (`1,217` rows, denoting no tertiary education). When loading processed CSVs in pandas, use `keep_default_na=False, na_values=["", "NA", "N/A", "nan", "NaN", "null", "NULL"]` so `'None'` is not coerced into `NaN`.

### A. Target & Audit-Only Columns (`3` columns)
| Column | Role | Dtype / Values | Missing % | Description |
| :--- | :--- | :--- | :---: | :--- |
| `leptospirosis_confirmed` | **Target** | `int` (`1` = Confirmed, `0` = Not detected) | 0.0% | Mapped from raw `Final` confirmatory outcome |
| `Hospital` | **Audit-only** | `str` (8 Sri Lankan hospitals) | 0.0% | Held out from model features for site-level fairness & prevalence-shift auditing |
| `Ethnicity` | **Audit-only** | `str` (`Sinhalese`, `Sri Lankan Tamil`, `Sri Lankan Moor/ Malay`, `Other`) | 10.4% | Held out from model features for demographic fairness auditing |

### B. Admission Context & Demographics (`11` features)
| Column | Dtype / Values | Missing % | Description |
| :--- | :--- | :---: | :--- |
| `Month` | `str` (`January`–`December`) | 0.0% | Month of hospital presentation (monsoon seasonality signal) |
| `OPD` | `str` (`Inward`, `OPD`) | 5.9% | Admission setting (inpatient ward vs outpatient department) |
| `Sex` | `str` (`Male`, `Female`) | 10.4% | Biological sex |
| `Age` | `float` (`2.0`–`87.0` years; bounded `[0, 110]`) | 12.3% | Patient age in years |
| `Income` | `float` (`3,000`–`350,000` LKR) | 37.6% | Reported monthly household income (LKR) |
| `Education` | `float` (`0.0`–`13.0` years) | 26.0% | Years of formal school education completed |
| `TertiaryEducation` | `str` (`None`, `Diploma`, `Degree`) | 26.0% | Highest tertiary qualification (`'99.0'` sentinel cleaned to `NaN`) |
| `Prophylactics` | `str` (`Yes`, `No`, `Don't Know`) | 22.0% | Prior doxycycline/prophylactic use |
| `Pasttreatments` | `str` (`Yes`, `No`) | 21.6% | Prior medical treatment before admission |
| `Pastantibiotics` | `str` (`Yes`, `No`, `Not aware`) | 21.8% | Prior antibiotic exposure before admission |
| `Chronicillness` | `str` (`Yes`, `No`) | 23.0% | History of pre-existing chronic illness |

### C. Exposure History (`15` features)
| Column | Dtype / Values | Missing % | Description |
| :--- | :--- | :---: | :--- |
| `Possibleexposure` | `str` (`Yes`, `No`) | 22.3% | Clinician/patient assessment of any potential environmental exposure |
| `Paddyfieldexposure` | `str` (`Yes`, `No`) | 69.3% | Exposure to paddy fields |
| `Floodexposure` | `str` (`Yes`, `No`) | 68.5% | Exposure to floodwater |
| `Marshlandexposure` | `str` (`Yes`, `No`) | 69.4% | Exposure to marshlands/wetlands |
| `Wetsoilexposure` | `str` (`Yes`, `No`) | 69.7% | Direct contact with wet soil/mud |
| `Stagnantwaterexposure` | `str` (`Yes`, `No`) | 69.4% | Contact with stagnant water (ponds, lakes, tanks) |
| `Naturalrunningwaterexposure` | `str` (`Yes`, `No`) | 69.3% | Contact with streams, rivers, or canals |
| `Walkingbarefootoutdoor` | `str` (`never`, `rarely`, `often`, `always`) | 73.7% | Frequency of walking barefoot outdoors |
| `Rathome` | `str` (`never`, `once a week or less`, `>once a week`, `daily`) | 71.4% | Rodent sightings at home |
| `RatWorkplace` | `str` (`never`, `once a week or less`, `>once a week`, `daily`) | 76.7% | Rodent sightings at workplace |
| `RatNeighbourhood` | `str` (`never`, `once a week or less`, `>once a week`, `daily`) | 73.8% | Rodent sightings in neighbourhood |
| `CattleHandle` | `str` (`Yes`, `No`) | 70.6% | Direct handling of cattle |
| `Doghandle` | `str` (`Yes`, `No`) | 70.6% | Direct handling of dogs |
| `Homeworkingpaddyfield` | `str` (`Yes`, `No`) | 71.6% | Working paddy field near home |
| `WorkPlaceworkingpaddyfield` | `str` (`Yes`, `No`) | 76.2% | Working paddy field at workplace |

### D. Presenting Symptoms at Onset (`24` features; `25.4%–26.3%` missing)
All `Yes`/`No` binary indicators capturing symptom presence at illness onset:
`Feveronset`, `Headacheonset`, `Musclepainonset`, `Cnsuffusiononset` (conjunctival suffusion), `Jaundiceonset`, `Skinrashonset`, `Oliguriaonset`, `Anuriaonset`, `SOBonset`, `Coughonset`, `Haemoptasisonset`, `Chestpainonset`, `Nauseaonset`, `Vomitingonset`, `Diarrhoeaonset`, `Bleedingonset`, `Mucosalrashonset`, `Prostrationonset`, `Rigorsonset`, `Photophobiaonset`, `Chillsonset`, `Muscletendernessonset`, `Psychoticsymptomsonset`, `Confusiononset`.

### E. Day-1 Admission Symptoms & Signs (`29` features; `31.3%–32.9%` missing)
All `Yes`/`No` binary indicators documented upon hospital admission:
`Feverad`, `Headachead`, `Chillsad`, `Rigorsad`, `Musclepainad`, `Muscletendernessad`, `Nauseaad`, `Vomitingadmission`, `Cnsuffusionad`, `Skinrashad`, `Mucosalrashad`, `Prostrationad`, `Diarrhoeaad`, `OliguriaAd`, `Anuriaad`, `Jaundicead`, `Hepatictendernessad`, `Hepatomegalyad`, `Spleenimegalyad`, `Lympadenopathyad`, `Photophobiaad`, `Neckstiffnessad`, `Psychoticsymptomsad`, `Confusionad`, `Coughad`, `Haemoptasisad`, `SOBadd`, `Chestpainad`, `Bleedingad`.

### F. Day-1 Vitals (`3` features)
| Column | Dtype / Bounds | Missing % | Description |
| :--- | :--- | :---: | :--- |
| `PRad` | `float` (`[30, 220]` bpm) | 57.3% | Pulse rate on admission |
| `SBPadd` | `float` (`[50, 260]` mmHg) | 57.0% | Systolic blood pressure on admission |
| `DBPadd` | `float` (`[25, 160]` mmHg) | 57.0% | Diastolic blood pressure on admission |

### G. Day-1 Routine Labs (`18` features)
| Column | Dtype / Range & Cleaning | Missing % | Description |
| :--- | :--- | :---: | :--- |
| `WBCcount` | `float` (`/uL`) | 31.5% | First recorded white blood cell count |
| `Ncount` | `float` (`/uL`) | 46.8% | Absolute neutrophil count |
| `N` | `float` (`[0, 100]` %) | 46.8% | Neutrophil percentage |
| `Lcount` | `float` (`/uL`) | 48.3% | Absolute lymphocyte count |
| `L` | `float` (`[0, 100]` %) | 46.4% | Lymphocyte percentage (`3` values `>100` nullified) |
| `Plateletcount` | `float` (`/uL`) | 46.4% | Platelet count |
| `PCV` | `float` (`[10, 70]` %) | 47.4% | Packed cell volume (`2` values `>70` nullified) |
| `RBC` | `float` (`/uL`) | 54.8% | Red blood cell count |
| `Na` | `float` (`mmol/L`) | 65.1% | Serum sodium |
| `K` | `float` (`mmol/L`) | 65.6% | Serum potassium |
| `AST` | `float` (`U/L`) | 63.3% | Aspartate aminotransferase |
| `ALT` | `float` (`U/L`) | 63.1% | Alanine aminotransferase |
| `S.creatinine` | `float` (`umol/L`) | 64.6% | Serum creatinine |
| `B.urea` | `float` (`mg/dL` or `mmol/L`) | 70.1% | Blood urea |
| `CRP` | `float` (`mg/L`) | 76.4% | C-reactive protein |
| `ESR` | `float` (`mm/hr`) | 76.8% | Erythrocyte sedimentation rate |
| `T.Bilirubin` | `float` (`umol/L`) | 77.6% | Total bilirubin |
| `Puscells` | `str` (`None (0)`, `Low (1-3)`, `Occasional`, `Field_full`) | 81.3% | Urine microscopy pus cells (`'99.0'` sentinel nullified) |

---

## 4. Preprocessing & Leakage-Removal Changelog (`806` -> `103` Columns)

Implemented reproducibly in [`src/preprocess.py`](src/preprocess.py) and parameterized via [`config/params.yaml`](config/params.yaml):

1. **Strict Day-1 Leakage Firewall (`-703` columns removed)**:
   - Removed all `83` confirmatory test columns (`WPqPCRDiagnosis`, `UrineqPCRDiagnosis`, `CultureqPCRDia`, `SerumqPCRDiagnosis`, `UFqPCRDiag`, `Isolate`, `MAT_set_1`, and all serovar MAT titers `Pomona` through `FU_Patoc`).
   - Removed all `504` longitudinal Days 2–10 symptom, vital, and lab columns (e.g., `Fever2..10`, `SBP2..10` including literal `'99.'` sentinels in `SBP2`/`SBP8`, `WBCcount2..10`).
   - Removed identifiers, temporal/outcome leak risks, and sparse redundant/specialty cols (`Serial`, `Indexno`, `Year`, `ICU`, `WBC_first_day`, `WBCCount1`, detailed environmental frequency/duration sub-questions, and >83%-missing urine/biochemistry columns like `Samylase`, `Sphosphate`, `@GT`, `PulseRate`, `PulseRhythem`).
   - Programmatic `assert` checks verify zero confirmatory, longitudinal, or forbidden ID/outcome columns exist in the output.
2. **Target Encoding**: `Final` mapped cleanly (`Confirmed` -> `1` [`591`], `Not detected` -> `0` [`1,143`]) with `0` nulls.
3. **Sentinel & Category Sanitization**:
   - Preserved `1,217` valid `'None'` entries in `TertiaryEducation`; converted `1` `'99.0'` sentinel cell to `NaN`.
   - Standardized `Puscells`: `235` `'99.0'` sentinels -> `NaN`; `11` `'Fiel'` -> `'Field_full'`; `1` `'occ'` -> `'Occasional'`; `22` `'0'` -> `'None (0)'`; `291` `'1'/'2'/'3'` -> `'Low (1-3)'`.
4. **Physiological Plausibility Filtering**:
   - Nullified `5` out-of-range cells: `3` rows with `L > 100` (`100.57%`, `138.89%`, `145.25%`) and `2` rows with `PCV > 70` (`90.0%`, `90.6%`).

---

## 5. Known Limitations & Ethical / Clinical Disclaimer

- **Not for Standalone Clinical Diagnosis**: This dataset and any models trained on it are intended strictly for **research, decision-support prototyping, and Day-1 triage prioritization**—never as a replacement for clinician judgment or confirmatory PCR/MAT testing.
- **Hospital Prevalence & Referral Bias**: Positivity varies sharply across hospitals (from `38.2%` at Teaching Hospital Peradeniya and `38.0%` at Teaching Hospital Anuradhapura down to `15.6%` at Base Hospital Awissawella and `0.0%` [0/10] at Sri Jayawardanapura General Hospital), alongside inpatient vs outpatient (`35.6%` Inward vs `19.6%` OPD) and seasonal monsoon shifts (`16.2%` in July vs `58.8%` in February). `Hospital` and `Ethnicity` are held out for subgroup fairness evaluation rather than used as predictors.
- **Conditional & Site-Dependent Missingness**: Detailed exposure variables (`68%–76%` missing) and specialized labs (`63%–81%` missing) exhibit structured missingness across sites (`Puscells == '99.0'` occurred predominantly in `PGH` and `Karawanella`).
- **Timing Nuance on First WBC**: In raw surveillance records, `WBCcount` represents the patient's *first available* WBC count (taken between illness Days 1 and 10 according to `WBC_first_day` when recorded). Because `WBC_first_day` itself is not a causal Day-1 clinical feature, it is excluded from modeling features; downstream clinical deployment should validate specifically on true Day-0/Day-1 admission blood draws.
