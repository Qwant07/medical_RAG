from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

try:
    from .icd_hierarchy import normalize_icd_code
except ImportError:
    from icd_hierarchy import normalize_icd_code


def clean_filename(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text[:120] or "case"


def read_table(path: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(path, usecols=columns, low_memory=False)


def load_icd10_diagnoses(path: str, mode: str) -> pd.DataFrame:
    diagnoses = read_table(
        path,
        columns=["subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"],
    )
    diagnoses = diagnoses[diagnoses["icd_version"].astype(str) == "10"].copy()
    diagnoses["icd_code"] = diagnoses["icd_code"].map(normalize_icd_code)
    diagnoses = diagnoses[diagnoses["icd_code"] != ""]
    diagnoses["seq_num"] = pd.to_numeric(diagnoses["seq_num"], errors="coerce")

    if mode == "primary":
        diagnoses = diagnoses[diagnoses["seq_num"] == 1]

    return diagnoses.sort_values(["hadm_id", "seq_num", "icd_code"])


def build_label_rows(diagnoses: pd.DataFrame, mode: str) -> pd.DataFrame:
    grouped = (
        diagnoses.groupby("hadm_id", sort=False)["icd_code"]
        .apply(lambda codes: list(dict.fromkeys(codes)))
        .reset_index(name="icd_codes")
    )
    grouped["gt"] = grouped["icd_codes"].map(lambda codes: codes[0] if codes else "")
    grouped = grouped[grouped["gt"] != ""]
    grouped["dataset_mode"] = f"mimic4_{'primary' if mode == 'primary' else 'multilabel'}"
    return grouped


def load_descriptions(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    descriptions = read_table(path, columns=["icd_code", "icd_version", "long_title"])
    descriptions = descriptions[descriptions["icd_version"].astype(str) == "10"].copy()
    descriptions["icd_code"] = descriptions["icd_code"].map(normalize_icd_code)
    return {
        row["icd_code"]: str(row["long_title"])
        for _, row in descriptions.dropna(subset=["icd_code", "long_title"]).iterrows()
        if row["icd_code"]
    }


def prepare_cases(
    discharge_path: str,
    diagnoses_path: str,
    descriptions_path: str | None,
    output_dir: str,
    mode: str,
    limit: int,
    min_text_chars: int,
) -> int:
    labels = build_label_rows(load_icd10_diagnoses(diagnoses_path, mode), mode)
    descriptions = load_descriptions(descriptions_path)
    notes = read_table(discharge_path, columns=["note_id", "subject_id", "hadm_id", "text"])
    notes = notes.dropna(subset=["hadm_id", "text"]).copy()
    notes["hadm_id"] = pd.to_numeric(notes["hadm_id"], errors="coerce")
    notes = notes.dropna(subset=["hadm_id"])
    notes["hadm_id"] = notes["hadm_id"].astype(labels["hadm_id"].dtype)
    notes["text"] = notes["text"].astype(str)
    notes = notes[notes["text"].str.len() >= min_text_chars]

    merged = notes.merge(labels, on="hadm_id", how="inner")
    merged = merged.sort_values(["hadm_id", "note_id"])
    if limit > 0:
        merged = merged.head(limit)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written = 0
    for _, row in merged.iterrows():
        case_id = row.get("note_id") or f"hadm_{row['hadm_id']}"
        record = {
            "case_id": str(case_id),
            "query": row["text"],
            "gt": row["gt"],
            "icd_codes": row["icd_codes"],
            "icd_titles": {code: descriptions[code] for code in row["icd_codes"] if code in descriptions},
            "source_dataset": "mimic-iv-note",
            "dataset_format": f"mimic4_{'primary' if mode == 'primary' else 'multilabel'}",
            "hadm_id": int(row["hadm_id"]),
        }
        path = out / f"{written:06d}_{clean_filename(case_id)}.json"
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written += 1

    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare MIMIC-IV-Note discharge summaries for ICD-10 RAG evaluation."
    )
    parser.add_argument("--discharge_path", required=True, help="MIMIC-IV-Note discharge.csv or .csv.gz")
    parser.add_argument("--diagnoses_path", required=True, help="MIMIC-IV hosp diagnoses_icd.csv or .csv.gz")
    parser.add_argument("--descriptions_path", default="", help="Optional MIMIC-IV hosp d_icd_diagnoses.csv or .csv.gz")
    parser.add_argument("--output_dir", default="data/mimic4_eval")
    parser.add_argument("--mode", choices=["primary", "multilabel"], default="primary")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--min_text_chars", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written = prepare_cases(
        discharge_path=args.discharge_path,
        diagnoses_path=args.diagnoses_path,
        descriptions_path=args.descriptions_path or None,
        output_dir=args.output_dir,
        mode=args.mode,
        limit=args.limit,
        min_text_chars=args.min_text_chars,
    )
    print(f"Wrote {written} MIMIC-IV cases to {args.output_dir}")


if __name__ == "__main__":
    main()
