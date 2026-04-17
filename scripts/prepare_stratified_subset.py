"""
Prepare train/test JSONL files from stratified_subset metadata.

This script normalizes diagnosis labels to {HC, MCI, AD}, cleans transcript text,
and writes language-wise train/test files under preprocessed_data/<mode>/.

Usage:
  python scripts/prepare_stratified_subset.py --mode both
"""
import argparse
import json
import os
import re
from typing import Dict, List, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INPUT_DIR = os.path.join(PROJECT_ROOT, "stratified_subset")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "preprocessed_data")
DEFAULT_LANGUAGES = ["en", "es", "zh", "el", "ko", "de"]
AUD_EXTS = [".wav", ".mp3", ".flac", ".m4a", ".ogg"]

MIN_TEXT_CHARS = 30
TEST_SIZE = 0.2
RANDOM_STATE = 42

DIAGNOSIS_MAP: Dict[str, str] = {
    "hc": "HC",
    "control": "HC",
    "healthy": "HC",
    "mci": "MCI",
    "probablemci": "MCI",
    "pdmci": "MCI",
    "dementia": "AD",
    "ad": "AD",
    "alzheimers": "AD",
    "alzheimer": "AD",
}


def normalize_diagnosis(value: str) -> str:
    if value is None:
        return ""
    key = str(value).strip().lower().replace("_", "").replace("-", "")
    return DIAGNOSIS_MAP.get(key, "")


def clean_verbatim(text: str) -> str:
    text = text or ""
    text = re.sub(r"\d{3,}_\d{3,}", "", text)
    text = re.sub(r"\bPAR\d*:\s*", "", text)
    text = re.sub(r"\bINT:\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_cleaned(text: str) -> str:
    text = clean_verbatim(text)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"<[^>]*>", "", text)
    text = re.sub(r"&[-=]\w+", "", text)
    text = re.sub(r"&\*\w+:\w+", "", text)
    text = re.sub(r"\(\.\.*\)", "", text)
    text = re.sub(r"\b(?:xxx|www)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[\\+^\"„]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_lang_records(input_dir: str, lang: str) -> List[dict]:
    metadata_path = os.path.join(input_dir, lang, "metadata.jsonl")
    if not os.path.isfile(metadata_path):
        return []

    records: List[dict] = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            normalized = normalize_diagnosis(row.get("Diagnosis"))
            if normalized not in {"HC", "MCI", "AD"}:
                continue

            records.append(
                {
                    "PID": row.get("PID"),
                    "File_ID": row.get("File_ID"),
                    "Dataset": row.get("Dataset"),
                    "Languages": row.get("Languages"),
                    "lang": lang,
                    "Diagnosis": normalized,
                    "Age": row.get("Age"),
                    "Gender": row.get("Gender"),
                    "MMSE": row.get("MMSE"),
                    "Text_participant": row.get("Text_participant", ""),
                }
            )
    return records


def _diagnosis_folders(normalized_dx: str) -> List[str]:
    """Subset layout uses HC/MCI plus AD split across Dementia/ and AD/ folders."""
    if normalized_dx == "HC":
        return ["HC"]
    if normalized_dx == "MCI":
        return ["MCI"]
    if normalized_dx == "AD":
        return ["Dementia", "AD"]
    return []


def _file_stems(lang: str, dataset: Optional[str], file_id: str) -> List[str]:
    """Files are often {File_ID}.* (Delaware) or {lang}_{Dataset}{File_ID}.* (Hopkins, Ivanova, ...)."""
    fid = str(file_id or "").strip()
    if not fid:
        return []
    stems = [fid]
    ds = re.sub(r"[^A-Za-z0-9]+", "", str(dataset or ""))
    if ds and lang:
        stems.append(f"{lang}_{ds}_{fid}")
    # de-dup, preserve order
    seen = set()
    out: List[str] = []
    for s in stems:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def resolve_media_path(
    input_dir: str,
    lang: str,
    dataset: Optional[str],
    file_id: str,
    normalized_dx: str,
    exts: List[str],
) -> Optional[str]:
    if not file_id or not normalized_dx:
        return None
    for folder in _diagnosis_folders(normalized_dx):
        base = os.path.join(input_dir, lang, folder)
        if not os.path.isdir(base):
            continue
        for stem in _file_stems(lang, dataset, file_id):
            for ext in exts:
                candidate = os.path.join(base, f"{stem}{ext}")
                if os.path.isfile(candidate):
                    return candidate
    return None


def split_lang(df: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
    counts = df["Diagnosis"].value_counts()
    can_stratify = (counts.min() >= 2) and (len(df) >= 5)
    if not can_stratify:
        train_df = df.sample(frac=1.0, random_state=RANDOM_STATE).copy()
        return train_df, pd.DataFrame()

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["Diagnosis"],
    )
    return train_df, test_df


def process_mode(all_df: pd.DataFrame, mode: str, output_dir: str, input_dir: str) -> None:
    cleaner = clean_verbatim if mode == "verbatim" else clean_cleaned
    mode_dir = os.path.join(output_dir, mode)
    os.makedirs(mode_dir, exist_ok=True)

    for lang in sorted(all_df["lang"].unique()):
        df = all_df[all_df["lang"] == lang].copy()
        df["text_clean"] = df["Text_participant"].fillna("").apply(cleaner)
        df = df[df["text_clean"].str.len() >= MIN_TEXT_CHARS].copy()
        df["subset_transcript_path"] = df.apply(
            lambda r: resolve_media_path(
                input_dir=input_dir,
                lang=r["lang"],
                dataset=r.get("Dataset"),
                file_id=r.get("File_ID", ""),
                normalized_dx=r["Diagnosis"],
                exts=[".txt"],
            ),
            axis=1,
        )
        df["subset_audio_path"] = df.apply(
            lambda r: resolve_media_path(
                input_dir=input_dir,
                lang=r["lang"],
                dataset=r.get("Dataset"),
                file_id=r.get("File_ID", ""),
                normalized_dx=r["Diagnosis"],
                exts=AUD_EXTS,
            ),
            axis=1,
        )
        if df.empty:
            print(f"[{lang}] skipped: no usable rows after filtering")
            continue

        train_df, test_df = split_lang(df)
        cols = [
            "PID", "File_ID", "Dataset", "Languages", "lang", "Diagnosis",
            "Age", "Gender", "MMSE", "text_clean", "subset_audio_path", "subset_transcript_path",
        ]

        train_path = os.path.join(mode_dir, f"train_{lang}.jsonl")
        train_df[cols].to_json(train_path, orient="records", lines=True, force_ascii=False)

        if not test_df.empty:
            test_path = os.path.join(mode_dir, f"test_{lang}.jsonl")
            test_df[cols].to_json(test_path, orient="records", lines=True, force_ascii=False)
            print(f"[{lang}] train={len(train_df)} test={len(test_df)} -> {mode_dir}")
        else:
            print(f"[{lang}] train-only={len(train_df)} (insufficient for stratified test split)")


def main():
    parser = argparse.ArgumentParser(description="Prepare stratified_subset for experiments")
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--languages", nargs="+", default=DEFAULT_LANGUAGES)
    parser.add_argument("--mode", choices=["cleaned", "verbatim", "both"], default="both")
    args = parser.parse_args()

    rows: List[dict] = []
    for lang in args.languages:
        lang_rows = load_lang_records(args.input_dir, lang)
        rows.extend(lang_rows)

    if not rows:
        raise RuntimeError("No usable rows found in stratified_subset. Check input path and labels.")

    all_df = pd.DataFrame(rows)
    print(f"Loaded {len(all_df)} usable rows across languages: {sorted(all_df['lang'].unique())}")
    print(f"Diagnosis distribution: {all_df['Diagnosis'].value_counts().to_dict()}")

    modes = ["cleaned", "verbatim"] if args.mode == "both" else [args.mode]
    for mode in modes:
        process_mode(all_df, mode, args.output_dir, args.input_dir)

    print(f"Done. Files written to: {args.output_dir}")


if __name__ == "__main__":
    main()
