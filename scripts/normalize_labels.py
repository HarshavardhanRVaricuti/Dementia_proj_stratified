"""
Post-extraction label normalization: reads raw JSONL files from jsonl_files/,
applies a global label map, drops unlabeled samples,
and writes clean JSONL files to jsonl_files_normalized/.

Target taxonomy: HC, MCI, Dementia
"""
import os
import json

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LABEL_MAP = {
    # Healthy controls
    "Control": "HC",
    "Conrol": "HC",       # typo in Lu corpus
    "Healthy": "HC",
    "HC": "HC",
    # Dementia variants
    "ProbableAD": "Dementia",
    "PossibleAD": "Dementia",
    "Probable": "Dementia",
    "Alzheimer's": "Dementia",
    "Aphasia": "Dementia",
    "Pick's": "Dementia",
    "Vascular": "Dementia",
    "Dementia": "Dementia",
    "DTA": "Dementia",
    "AD": "Dementia",
    # MCI variants
    "Memory": "MCI",
    "ProbableMCI": "MCI",
    "PD-MCI": "MCI",
    "MCI": "MCI",
    # Drop
    "Other": "_exclude",
}


def normalize_file(input_path: str, output_path: str) -> dict:
    """Normalize labels in a single JSONL file. Returns count stats."""
    dataset_name = os.path.splitext(os.path.basename(input_path))[0]

    stats = {"kept": 0, "dropped_unknown": 0, "dropped_empty": 0, "dropped_exclude": 0}
    records = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            raw_diag = record.get("Diagnosis", "Unknown")

            if not raw_diag or raw_diag.strip() == "":
                stats["dropped_empty"] += 1
                continue

            if raw_diag == "Unknown":
                stats["dropped_unknown"] += 1
                continue

            mapped = LABEL_MAP.get(raw_diag)
            if mapped == "_exclude":
                stats["dropped_exclude"] += 1
                continue

            if mapped is None:
                print(f"  WARNING: unmapped label '{raw_diag}' in {dataset_name}, dropping")
                stats["dropped_unknown"] += 1
                continue

            record["Diagnosis"] = mapped
            records.append(record)
            stats["kept"] += 1

    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")

    return stats


def main():
    input_dir = os.path.join(project_root, "jsonl_files")
    output_dir = os.path.join(project_root, "jsonl_files_normalized")
    os.makedirs(output_dir, exist_ok=True)

    total_kept = 0
    total_dropped = 0
    diag_counts = {}

    print(f"\n{'Dataset':25s} | {'Kept':>5s} | {'Dropped':>7s} | Distribution")
    print("-" * 80)

    for fname in sorted(os.listdir(input_dir)):
        if not fname.endswith(".jsonl"):
            continue

        input_path = os.path.join(input_dir, fname)
        output_path = os.path.join(output_dir, fname)
        stats = normalize_file(input_path, output_path)

        dropped = stats["dropped_unknown"] + stats["dropped_empty"] + stats["dropped_exclude"]
        total_kept += stats["kept"]
        total_dropped += dropped

        if stats["kept"] > 0:
            with open(output_path, "r", encoding="utf-8") as f:
                ds_diag = {}
                for line in f:
                    d = json.loads(line).get("Diagnosis", "?")
                    ds_diag[d] = ds_diag.get(d, 0) + 1
                    diag_counts[d] = diag_counts.get(d, 0) + 1
                dist_str = ", ".join(f"{k}: {v}" for k, v in sorted(ds_diag.items()))
        else:
            dist_str = "(empty)"
            os.remove(output_path)

        dataset = fname.replace(".jsonl", "")
        print(f"  {dataset:25s} | {stats['kept']:5d} | {dropped:7d} | {dist_str}")

    print(f"\n{'='*80}")
    print(f"Total kept: {total_kept}  |  Total dropped: {total_dropped}")
    print(f"\n--- Final Label Distribution ---")
    for k, v in sorted(diag_counts.items()):
        print(f"  {k}: {v}")
    print(f"\nOutput directory: {output_dir}")


if __name__ == "__main__":
    main()
