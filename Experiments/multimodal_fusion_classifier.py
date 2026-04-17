"""
Multimodal (audio+text) dementia classifier with gated fusion and optional ordinal loss.

Implements key ideas from NLP_Project_Proposal:
- XLM-R text encoder
- wav2vec2-style acoustic encoder
- gated cross-modal fusion
- optional ordinal objective for HC < MCI < AD

Usage:
  python Experiments/multimodal_fusion_classifier.py --test_language en --task ternary
  python Experiments/multimodal_fusion_classifier.py --test_language el --task ternary --train_languages en es zh el
"""
import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, Wav2Vec2Model, Wav2Vec2Processor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AVAILABLE_LANGUAGES = ["en", "es", "zh", "el", "ko", "de"]
LABEL_TO_ID = {"HC": 0, "MCI": 1, "AD": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


def parse_args():
    parser = argparse.ArgumentParser(description="Multimodal gated-fusion classifier")
    parser.add_argument("--test_language", required=True, choices=AVAILABLE_LANGUAGES)
    parser.add_argument("--task", default="ternary", choices=["binary", "ternary"])
    parser.add_argument("--mode", default="verbatim", choices=["cleaned", "verbatim"])
    parser.add_argument("--train_languages", nargs="+", default=None)
    parser.add_argument("--data_dir", default=os.path.join(PROJECT_ROOT, "preprocessed_data"))
    parser.add_argument("--text_model", default="xlm-roberta-base")
    parser.add_argument("--audio_model", default="facebook/wav2vec2-base")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_audio_seconds", type=float, default=20.0)
    parser.add_argument("--max_text_len", type=int, default=256)
    parser.add_argument("--loss_type", default="ordinal", choices=["ordinal", "ce"])
    parser.add_argument("--output_json", default=None)
    return parser.parse_args()


def _normalize_frame_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace/BOM from column names (common on transferred JSONL)."""
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    if "diagnosis" in df.columns and "Diagnosis" not in df.columns:
        df = df.rename(columns={"diagnosis": "Diagnosis"})
    return df


def load_split(data_dir: str, mode: str, split: str, lang: str):
    p = os.path.join(data_dir, mode, f"{split}_{lang}.jsonl")
    if not os.path.isfile(p):
        return None
    df = pd.read_json(p, lines=True)
    return _normalize_frame_columns(df)


class MultimodalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, sr: int = 16000):
        self.df = df.reset_index(drop=True)
        self.sr = sr

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            "text": row["text_clean"],
            "audio_path": row.get("subset_audio_path"),
            "label": int(row["label_id"]),
        }


@dataclass
class BatchCollator:
    tokenizer: AutoTokenizer
    audio_processor: Wav2Vec2Processor
    max_text_len: int
    max_audio_seconds: float
    target_sr: int = 16000

    def _load_audio(self, path: str):
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        wav = wav.squeeze(0)
        if sr != self.target_sr:
            wav = torchaudio.functional.resample(wav, sr, self.target_sr)
        max_len = int(self.max_audio_seconds * self.target_sr)
        if wav.numel() > max_len:
            wav = wav[:max_len]
        return wav.numpy()

    def __call__(self, batch):
        texts = [x["text"] for x in batch]
        labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        audio_arrays = [self._load_audio(x["audio_path"]) for x in batch]

        tok = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )
        aud = self.audio_processor(
            audio_arrays,
            sampling_rate=self.target_sr,
            return_tensors="pt",
            padding=True,
        )
        return {
            "input_ids": tok["input_ids"],
            "attention_mask": tok["attention_mask"],
            "audio_values": aud["input_values"],
            "audio_attention_mask": aud.get("attention_mask"),
            "labels": labels,
        }


class OrdinalHead(nn.Module):
    def __init__(self, hidden_dim: int, num_classes: int = 3):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, num_classes - 1)

    def forward(self, x):
        return self.linear(x)

    @staticmethod
    def loss(logits, labels):
        # CORAL-like targets: y>0, y>1
        levels = torch.stack([(labels > i).float() for i in range(logits.shape[1])], dim=1)
        return nn.functional.binary_cross_entropy_with_logits(logits, levels)

    @staticmethod
    def predict(logits):
        probs = torch.sigmoid(logits)
        return (probs > 0.5).sum(dim=1)


class GatedFusionModel(nn.Module):
    def __init__(self, text_model_name: str, audio_model_name: str, num_classes: int = 3, loss_type: str = "ordinal"):
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.audio_encoder = Wav2Vec2Model.from_pretrained(audio_model_name)
        text_h = self.text_encoder.config.hidden_size
        audio_h = self.audio_encoder.config.hidden_size
        hidden = 512
        self.text_proj = nn.Linear(text_h, hidden)
        self.audio_proj = nn.Linear(audio_h, hidden)
        self.gate = nn.Linear(hidden * 2, hidden)
        self.loss_type = loss_type
        if loss_type == "ordinal":
            self.head = OrdinalHead(hidden, num_classes=num_classes)
        else:
            self.head = nn.Linear(hidden, num_classes)

    def forward(self, input_ids, attention_mask, audio_values, audio_attention_mask=None, labels=None):
        t_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        a_out = self.audio_encoder(input_values=audio_values, attention_mask=audio_attention_mask).last_hidden_state.mean(dim=1)
        t = self.text_proj(t_out)
        a = self.audio_proj(a_out)
        gate = torch.sigmoid(self.gate(torch.cat([a, t], dim=1)))
        fused = gate * a + (1.0 - gate) * t
        logits = self.head(fused)

        loss = None
        if labels is not None:
            if self.loss_type == "ordinal":
                loss = OrdinalHead.loss(logits, labels)
            else:
                loss = nn.functional.cross_entropy(logits, labels)
        return {"loss": loss, "logits": logits}


def evaluate(model, loader, device, loss_type):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                audio_values=batch["audio_values"],
                audio_attention_mask=batch["audio_attention_mask"],
            )
            if loss_type == "ordinal":
                pred = OrdinalHead.predict(out["logits"]).cpu().numpy()
            else:
                pred = out["logits"].argmax(dim=1).cpu().numpy()
            y_pred.extend(pred.tolist())
            y_true.extend(batch["labels"].cpu().numpy().tolist())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=["HC", "MCI", "AD"], output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def main():
    args = parse_args()
    train_langs = args.train_languages or [args.test_language]

    train_parts = []
    for lang in train_langs:
        df = load_split(args.data_dir, args.mode, "train", lang)
        if df is not None and not df.empty:
            train_parts.append(df)
    if not train_parts:
        raise RuntimeError("No training data found. Run scripts/prepare_stratified_subset.py first.")

    test_df = load_split(args.data_dir, args.mode, "test", args.test_language)
    if test_df is None:
        raise RuntimeError(f"No test split found for {args.test_language}.")

    train_df = pd.concat(train_parts, ignore_index=True)
    train_df = _normalize_frame_columns(train_df)
    test_df = _normalize_frame_columns(test_df)

    required = ["text_clean", "subset_audio_path", "Diagnosis"]
    missing_train = [c for c in required if c not in train_df.columns]
    missing_test = [c for c in required if c not in test_df.columns]
    if missing_train:
        raise ValueError(
            f"Training splits missing columns {missing_train}. "
            f"Found columns: {train_df.columns.tolist()}. "
            f"Re-run: python scripts/prepare_stratified_subset.py --mode {args.mode}"
        )
    if missing_test:
        raise ValueError(
            f"Test split missing columns {missing_test}. "
            f"Found columns: {test_df.columns.tolist()}. "
            f"Re-run: python scripts/prepare_stratified_subset.py --mode {args.mode}"
        )

    use_cols = ["text_clean", "subset_audio_path", "Diagnosis"]
    train_df = train_df[use_cols].dropna()
    test_df = test_df[use_cols].dropna()
    train_df = train_df[train_df["subset_audio_path"].map(os.path.isfile)]
    test_df = test_df[test_df["subset_audio_path"].map(os.path.isfile)]

    if args.task == "binary":
        train_df = train_df[train_df["Diagnosis"] != "MCI"]
        test_df = test_df[test_df["Diagnosis"] != "MCI"]
        label_map = {"HC": 0, "AD": 1}
    else:
        label_map = LABEL_TO_ID

    train_df = train_df[train_df["Diagnosis"].isin(label_map.keys())].copy()
    test_df = test_df[test_df["Diagnosis"].isin(label_map.keys())].copy()
    train_df["label_id"] = train_df["Diagnosis"].map(label_map)
    test_df["label_id"] = test_df["Diagnosis"].map(label_map)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    audio_processor = Wav2Vec2Processor.from_pretrained(args.audio_model)
    collator = BatchCollator(tokenizer, audio_processor, args.max_text_len, args.max_audio_seconds)

    train_loader = DataLoader(MultimodalDataset(train_df), batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    test_loader = DataLoader(MultimodalDataset(test_df), batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    model = GatedFusionModel(
        text_model_name=args.text_model,
        audio_model_name=args.audio_model,
        num_classes=(2 if args.task == "binary" else 3),
        loss_type=args.loss_type if args.task == "ternary" else "ce",
    ).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                audio_values=batch["audio_values"],
                audio_attention_mask=batch["audio_attention_mask"],
                labels=batch["labels"],
            )
            optim.zero_grad()
            out["loss"].backward()
            optim.step()
            running += out["loss"].item()
        print(f"Epoch {epoch+1}/{args.epochs} loss={running / max(1, len(train_loader)):.4f}")

    metrics = evaluate(model, test_loader, device, model.loss_type)
    print(f"Accuracy={metrics['accuracy']:.4f} Macro-F1={metrics['macro_f1']:.4f}")

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        payload: Dict = {
            "representation": "multimodal_gated_fusion",
            "task": args.task,
            "mode": args.mode,
            "test_language": args.test_language,
            "train_languages": train_langs,
            "loss_type": model.loss_type,
            "train_size": int(len(train_df)),
            "test_size": int(len(test_df)),
            "metrics": metrics,
        }
        with open(args.output_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved metrics to {args.output_json}")


if __name__ == "__main__":
    main()
