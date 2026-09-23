# DrugPredict

Machine-learning notebook that recommends **drug categories** (and representative drugs) for hospital patients based on their ICD-10 diagnoses and admission details.

Given a patient's diagnoses, length of stay, patient type and referral code, the model returns the most likely drug categories with a probability for each, plus the top drugs within each category.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| [`drug_prediction.ipynb`](drug_prediction.ipynb) | Predicts drug categories and representative drugs from ICD codes |

## Project structure

```
DrugPredict/
├── drug_prediction.ipynb   # data cleaning, training and inference
├── requirements.txt        # Python dependencies
└── artifacts/              # created when the notebook runs (models + mappings)
```

## Dataset

[`abyansetya/icdcode-dataset`](https://www.kaggle.com/datasets/abyansetya/icdcode-dataset) on Kaggle, file `icd_klasif_tiplesekunder.csv` (semicolon-separated, ~441k rows). The notebook downloads it automatically with `kagglehub`.

| Column | Description |
| --- | --- |
| `no_registrasi` | Registration number |
| `ICD_Primer` | Primary ICD-10 diagnosis |
| `ICD_Sekunder1..3` | Secondary ICD-10 diagnoses (optional) |
| `lama_rawat` | Length of stay in days |
| `tipe_pasien` | Patient type (e.g. `IN` = inpatient) |
| `kode_rujukan` | Referral code |
| `Obat_DT` | Drug / item given |
| `Labor_DT` | Laboratory test (sparse) |
| `Radio_DT` | Radiology procedure (sparse) |

## Pipeline

1. **Load:** download the dataset and read the CSV.
2. **Clean:**
   - drop rows with `lama_rawat <= 0`
   - normalise drug names by removing dosage words, numbers and symbols
   - remove medical supplies and equipment (needles, syringes, catheters, IV sets…) from the drug column
   - drop duplicates
3. **Categorise drugs:** map each drug to one of ~50 categories (analgesik, antibiotik, antiemetik, …) by keyword, then drop drugs that match no category.
4. **Group:** merge rows with identical patient features. The label is the most frequent category among them. Rows with any missing ICD column are dropped here.
5. **Encode:** label-encode the ICD codes, patient type, referral code and target, and standard-scale the length of stay.
6. **Train:** two `RandomForestClassifier` models (`class_weight="balanced"`), tuned with `GridSearchCV` over `n_estimators ∈ {50, 100}` and `max_depth ∈ {10, 20}`, on an 80/10/10 train/val/test split.
   - **Category model:** predicts the drug category.
   - **Drug model:** predicts a representative drug (the first drug listed for each category).
7. **Inference:** `build_features(...)` turns raw patient values into a feature row. `recommend(...)` returns the top 4 categories with the top 2 drugs each.

### Features

`ICD_Primer`, `ICD_Sekunder1`, `ICD_Sekunder2`, `ICD_Sekunder3`, `lama_rawat`, `tipe_pasien`, `kode_rujukan`

## Results

These are from the original run, on 3,842 grouped patient profiles:

| Model | Validation accuracy | Test accuracy |
| --- | --- | --- |
| Category | 0.401 | 0.403 |
| Drug | 0.404 | 0.403 |

Best hyperparameters for both models: `max_depth=20`, `n_estimators=100`.

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook drug_prediction.ipynb
```

Run all cells. Trained models and mappings are written to `artifacts/`.

### Output artifacts

| File | Contents |
| --- | --- |
| `category_model.pkl` | Drug category classifier |
| `procedure_model.pkl` | Representative drug classifier |
| `category_encoder.pkl`, `drug_encoder.pkl` | Target label encoders |
| `icd_encoders.pkl` | One `LabelEncoder` per ICD column (dict) |
| `patient_encoders.pkl` | Encoders for `tipe_pasien` and `kode_rujukan` (dict) |
| `scaler.pkl`, `scaler_params.json` | Length-of-stay scaler |
| `icd_encoded_mapping.json` | ICD code → encoded value |
| `tipe_pasien_kode_rujukan.json` | Patient type / referral code → encoded value |
| `drug_category_mapping.json` | Categories present in the data and their drugs |
| `drug_cat_encoded_mapping.json`, `drug_encoded_mapping.json` | Category / drug → encoded value |

### Example

```python
X_input = build_features(
    icd_codes={"ICD_Primer": "D06.9", "ICD_Sekunder1": "C53.9",
               "ICD_Sekunder2": "D63.0", "ICD_Sekunder3": "E87.6"},
    lama_rawat=4,
    tipe_pasien="IN",
    kode_rujukan="A",
)
print_recommendations(recommend(X_input))
```

The output looks like this (the numbers are only an illustration):

```
antiemetik: 0.351
    ondansetron: 0.351
analgesik: 0.110
    paracetamol: 0.110
...
```

Codes passed to `build_features` must have been seen during training. Otherwise the encoder raises a `ValueError`.

## Limitations

- Only ~3% of drug rows match a known category; the rest are labelled `unknown` and dropped.
- The drug model learns one fixed drug per category, so in practice it mirrors the category model.
- Several categories have very few samples, which limits accuracy (~40%).
- This is a research prototype and is **not** for clinical decision-making.
