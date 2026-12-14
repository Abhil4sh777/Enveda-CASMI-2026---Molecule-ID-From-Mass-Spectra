# Enveda CASMI 2026 — MS/MS Molecule ID

Reproducible pipeline for the Enveda CASMI 2026 molecule-ID challenge. One notebook
cleans MS/MS spectra, retrieves candidates from a spectral library by neutral mass (Layer 1), generates
structural candidates from PubChem and COCONUT (Layer 2), and merges both lists into the
final Top-25 `submission.csv` (Layer 3).

## Requirements

- Python 3.10+
- The packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

- A GPU is optional. When CUDA is available, the DreaMS encoder and fingerprint head run
  on the GPU; otherwise they run on the CPU (slower).
- The notebook downloads the DreaMS encoder checkpoint from Hugging Face on the first run.

## Input data

Put these files in the project root. They are not in git (`.gitignore` excludes
`*.parquet` and `*.csv`):

| File | Purpose |
| --- | --- |
| `train.parquet` | Training library: about 2.5M spectra, 275,810 molecules (`inchikey14` key) |
| `test.parquet` | Test set: 1,213 spectra, 400 molecules |
| `sample_submission.csv` | Submission schema (`molecule_id,smiles`) |

The PubChem dumps (`CID-Mass.gz`, `CID-SMILES.gz`) and the COCONUT release
(`coconut_csv_lite`) are downloaded to `data_cache/` when they are missing.

## Run

```bash
jupyter notebook notebook.ipynb
```

Run the cells in order. The notebook is resumable: large intermediates are written to
`data_cache/` and to SQLite, and are reused on later runs.

## What the notebook does

### 1–3. Spectra cleaning

Each spectrum goes through six steps. The same steps apply to `train.parquet` and
`test.parquet`. Training is processed by streaming record batches, so the full file is
never in memory.

1. Drop peaks above `precursor_mz + 0.5 Da`.
2. Drop peaks below 1% of the base peak.
3. Deisotope: remove a peak if a more intense peak sits 1.003355 ± 0.01 Da below it.
4. Keep only the 6 most intense peaks in each 50 Da window.
5. Apply `sqrt` compression, then scale the base peak to 1.0.
6. Count the surviving peaks and flag spectra with fewer than 5.

The output adds `num_peaks_clean` and `low_peak_count`. For training,
`inchikey14` is also exported as `molecule_id`, so both files share one grouping key.

### 4. Layer 1 — library retrieval

- Convert every `precursor_mz` to a neutral mass with `ADDUCT_SHIFTS` (`[M+H]+`, `[M-H]-`,
  `[M+Na]+`, ...). Do the same for the preprocessed training spectra, using their `adduct`
  column. Filter on neutral mass, not on precursor m/z, so one compound matches even when the
  query and the library record different adducts. Window: ±20 ppm (or a fixed ±Da window).
- Skip spectra whose adduct is not in `ADDUCT_SHIFTS` (dimers such as `[2M+H]+`, multiply
  charged ions); they have no neutral mass.
- Score pairs with `matchms` `ModifiedCosine` (0.1 m/z fragment tolerance). The spectra keep
  their own `precursor_mz` metadata, so the precursor-shift alignment still works across adducts.
- Average scores per compound (`normalized_smiles`) and take the Top 25 per test molecule.

### 5. Layer 2 — structural candidates

- Convert `precursor_mz` to neutral mass with `ADDUCT_SHIFTS`.
- Build `structural_candidates.sqlite` with PubChem and COCONUT structures, indexed by
  exact neutral mass (±15 ppm build window). Select candidates at ±10 ppm.
- Encode each test spectrum with the frozen DreaMS TorchScript encoder (1024-d), then
  predict a 2048-bit Morgan fingerprint with a trained two-layer head.
- Rank candidates by generalized Tanimoto between the predicted and the candidate ECFP4
  fingerprint; average over the spectra of a molecule; take the Top 25.

### 6. Layer 3 — ensemble and export

- Ensemble: `score = w1 * score_L1 + w2 * score_L2` (a missing score counts as 0).
- Keep the largest fragment, remove charges, take the RDKit canonical tautomer, and
  collapse candidates that share the first 14 InChIKey characters.
- Cut to 25 and write `submission.csv` in the sample schema: 25 semicolon-separated
  SMILES per molecule.
- Weights are tuned on a held-out slice of the training library (100 molecules, of which 75
  get candidates) with MRR@25. The selected pair is `w1 = 0.4`, `w2 = 0.6`
  (validation MRR@25 = 0.0489).

## Outputs

| File | Contents |
| --- | --- |
| `train_preprocessed.parquet` | Cleaned training spectra (2.5M rows, 92.1% fewer peaks) |
| `test_preprocessed.parquet` | Cleaned test spectra (1.2k rows) |
| `layer1_candidate_scores.csv` | Ranked Layer 1 candidates per test molecule |
| `structural_candidates.sqlite` | Mass-indexed PubChem + COCONUT structures (6.46M) |
| `layer2_candidate_scores.csv` | Ranked Layer 2 candidates per test molecule |
| `layer2_submission.csv` | Layer 2 Top-25 only |
| `submission.csv` | Final Layer 3 Top-25 per test molecule |
| `validation_candidates.sqlite` | Validation-only structure index |
| `validation_layer2_candidate_scores.csv` | Validation Layer 2 scores |

## Known limits

- Flagged spectra (fewer than 5 peaks) are kept, not dropped. Filter them with
  `low_peak_count` before model training.
- Layer 1 matches on neutral mass with the eight adducts in `ADDUCT_SHIFTS`. A compound
  recorded under an adduct outside that table (a dimer, a multiply charged ion) has no neutral
  mass and is skipped. Cross-adduct pairs score lower than same-adduct pairs, so the mean
  cosine of a compound can drop when it is measured under several adducts. Molecules with
  fewer than 25 candidates are padded with empty SMILES.
- Layer 2 assumes singly charged adducts in `ADDUCT_SHIFTS`; an unknown adduct gives no
  mass query. A true structure outside PubChem and COCONUT, or outside the ppm window,
  cannot be found.
- Layer 2 similarity ranks candidates; it is not a calibrated probability.
- Layer 3 weights come from 75 validation molecules, so they are a coarse estimate. The other
  24 of the 100 sampled molecules drop out because their only library spectra carry an adduct
  outside `ADDUCT_SHIFTS`, so Layer 1 has no neutral mass for them.
  Tautomer and InChIKey14 deduplication collapse stereoisomers and isotopes of the same
  skeleton into one slot.
