# Implementation Document: NLP Project Proposal on `stratified_subset`

This document describes the exact implementation completed in this workspace to run the proposed project on the local `stratified_subset` dataset (text + audio).

## 1) Objective Implemented

Implemented an end-to-end runnable pipeline aligned with your `NLP_Project_Proposal`:

- Data preparation from `stratified_subset`
- Text cleaning modes (`cleaned` and `verbatim`)
- Label normalization to `HC`, `MCI`, `AD`
- Train/test split generation per language
- Baseline pipeline compatibility (TF-IDF / E5 scripts already in repo)
- New multimodal audio+text classifier with gated fusion and ordinal-loss option
- Orchestration script to run the whole pipeline

## 2) Files Added and Updated

## Added

- `scripts/prepare_stratified_subset.py`
- `Experiments/multimodal_fusion_classifier.py`
- `scripts/run_proposal_on_subset.py`
- `IMPLEMENTATION_ON_STRATIFIED_SUBSET.md` (this file)

## Updated

- `requirements.txt` (added `torchaudio>=2.0`)

---

## 3) Exact Changes Implemented

## A. `scripts/prepare_stratified_subset.py`

Created a new data-prep script specifically for `stratified_subset`.

### What it does

1. Reads `metadata.jsonl` for each language folder in:
  - `stratified_subset/en`
  - `stratified_subset/es`
  - `stratified_subset/zh`
  - `stratified_subset/el`
  - `stratified_subset/ko`
  - `stratified_subset/de`
2. Normalizes diagnosis labels into paper-style classes:
  - `HC` class includes values like `HC`, `Control`, `Healthy`
  - `MCI` class includes values like `MCI`, `ProbableMCI`, `PD-MCI`
  - `AD` class includes values like `Dementia`, `AD`, `Alzheimer`
3. Applies transcript cleaning:
  - `verbatim`: minimal cleaning, keeps disfluency-like content
  - `cleaned`: stronger normalization and artifact removal
4. Filters very short transcripts (`MIN_TEXT_CHARS = 30`)
5. Resolves **local** subset file paths directly from folder structure:
  - transcript: `<subset>/<lang>/<DiagnosisFolder>/<File_ID>.txt`
  - audio: `<subset>/<lang>/<DiagnosisFolder>/<File_ID>.(wav|mp3|flac|m4a|ogg)`
   Notes:
  - AD entries are mapped to `Dementia` folder for path resolution.
  - This avoids stale absolute paths from older metadata exports.
6. Writes train/test JSONL outputs to:
  - `preprocessed_data/verbatim/train_<lang>.jsonl`
  - `preprocessed_data/verbatim/test_<lang>.jsonl`
  - `preprocessed_data/cleaned/train_<lang>.jsonl`
  - `preprocessed_data/cleaned/test_<lang>.jsonl`
7. Splitting behavior:
  - Stratified split when class counts are sufficient
  - Train-only fallback for tiny language sets

### Output schema produced

Each output row includes:

- `PID`
- `File_ID`
- `Dataset`
- `Languages`
- `lang`
- `Diagnosis`
- `Age`
- `Gender`
- `MMSE`
- `text_clean`
- `subset_audio_path`
- `subset_transcript_path`

---

## B. `Experiments/multimodal_fusion_classifier.py`

Created a new multimodal classifier script aligned with the proposal architecture.

### Model design implemented

1. **Text encoder**:
  - `xlm-roberta-base` (default), configurable via `--text_model`
2. **Audio encoder**:
  - `facebook/wav2vec2-base` (default), configurable via `--audio_model`
3. **Fusion mechanism**:
  - Projects text/audio features into shared hidden space
  - Computes gated fusion:
    - gate = `sigmoid(W[audio;text])`
    - fused = `gate * audio + (1-gate) * text`
4. **Loss options**:
  - `ordinal` (default for ternary)
  - `ce` (cross-entropy)
5. **Tasks**:
  - `ternary` (`HC`, `MCI`, `AD`)
  - `binary` (`HC`, `AD`, drops `MCI`)
6. **Evaluation metrics**:
  - accuracy
  - macro-F1
  - classification report
  - confusion matrix

### Data handling implemented

- Loads `train_<lang>.jsonl` and `test_<lang>.jsonl` from `preprocessed_data/<mode>/`
- Drops rows with missing or non-existent audio paths
- Loads and resamples audio with `torchaudio` to 16kHz
- Truncates audio by `--max_audio_seconds`
- Tokenizes text with max length `--max_text_len`

### CLI support implemented

Supports:

- language setup (`--test_language`, `--train_languages`)
- task setup (`--task`)
- text mode (`--mode`)
- optimization setup (`--epochs`, `--batch_size`, `--lr`)
- model identifiers (`--text_model`, `--audio_model`)
- result export (`--output_json`)

---

## C. `scripts/run_proposal_on_subset.py`

Created orchestration script to execute the proposal pipeline in one command.

### Pipeline flow

1. Runs subset prep:
  - `scripts/prepare_stratified_subset.py`
2. Optional baseline matrix:
  - `scripts/run_baselines.py`
  - can include dense runs via `--include_dense`
3. Optional multimodal run:
  - `Experiments/multimodal_fusion_classifier.py`
4. Writes results to timestamped folder:
  - `results/proposal_subset_<timestamp>/`

### Useful flags implemented

- `--skip_baselines`
- `--include_dense`
- `--skip_multimodal`
- `--mode`
- `--task`
- `--test_language`
- `--train_languages`

---

## D. `requirements.txt`

Added:

- `torchaudio>=2.0`

Reason:

- Required for waveform loading/resampling in multimodal training.

---

## 4) Validation Performed

## Syntax validation

Ran:

```bash
python -m py_compile scripts/prepare_stratified_subset.py Experiments/multimodal_fusion_classifier.py scripts/run_proposal_on_subset.py
```

Result:

- Passed (no syntax errors).

## Data prep validation

Ran:

```bash
python scripts/prepare_stratified_subset.py --mode verbatim
```

Observed output:

- Loaded `216` usable rows
- Diagnosis distribution:
  - `HC: 99`
  - `MCI: 75`
  - `AD: 42`
- Generated per-language splits under `preprocessed_data/verbatim`
- `de` had train-only fallback due to small sample size

---

## 5) Step-by-Step Reproduction Guide

## Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Build subset train/test files

Verbatim only:

```bash
python scripts/prepare_stratified_subset.py --mode verbatim
```

Cleaned only:

```bash
python scripts/prepare_stratified_subset.py --mode cleaned
```

Both:

```bash
python scripts/prepare_stratified_subset.py --mode both
```

## Step 3: Run full proposal pipeline

Example (ternary, verbatim, English test):

```bash
python scripts/run_proposal_on_subset.py --mode verbatim --task ternary --test_language en
```

## Step 4: Run multimodal only (direct)

```bash
python Experiments/multimodal_fusion_classifier.py \
  --mode verbatim \
  --task ternary \
  --test_language en \
  --train_languages en es zh el \
  --output_json results/multimodal_en.json
```

## Step 5: Run baselines only

```bash
python scripts/run_baselines.py --mode verbatim --languages en es zh el --tasks ternary
```

Optional dense baseline:

```bash
python scripts/run_baselines.py --mode verbatim --languages en es zh el --tasks ternary --include_dense
```

---

## 6) Notes and Current Scope

- The implementation now uses local subset audio and transcript files.
- Path resolution does not rely on old absolute metadata paths.
- For very low-resource splits (e.g., `de`), train-only fallback is expected during split creation.
- Multimodal training is implemented and ready; runtime depends on available CPU/GPU.

---

## 7) One-Command Recommended Run

Use this as the default reproducible entrypoint:

```bash
python scripts/run_proposal_on_subset.py --mode verbatim --task ternary --test_language en
```

