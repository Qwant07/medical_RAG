from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from sentence_transformers import InputExample, SentenceTransformer, losses
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from torch.utils.data import DataLoader
from tqdm import tqdm


def as_clean_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def normalize_icd_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            text = as_clean_text(item)
            if text:
                out.append(text)
        return out
    text = as_clean_text(value)
    return [text] if text else []


def tokenize_for_overlap(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def choose_positive_chunk(query: str, chunk_texts: list[str], max_candidates: int) -> str:
    candidates = chunk_texts[:max_candidates] if max_candidates > 0 else chunk_texts
    if len(candidates) == 1:
        return candidates[0]

    query_tokens = tokenize_for_overlap(query)
    best_chunk = candidates[0]
    best_score = -1

    for chunk in candidates:
        chunk_tokens = tokenize_for_overlap(chunk[:1200])
        overlap = len(query_tokens & chunk_tokens)
        if overlap > best_score:
            best_score = overlap
            best_chunk = chunk

    return best_chunk


def load_chunks_by_protocol(chunks_path: Path) -> dict[str, list[str]]:
    by_protocol: dict[str, list[str]] = defaultdict(list)
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            protocol_id = as_clean_text(rec.get("protocol_id"))
            text = as_clean_text(rec.get("text"))
            icd_codes = normalize_icd_list(rec.get("icd_codes"))
            if not protocol_id or not text or not icd_codes:
                continue
            by_protocol[protocol_id].append(text)
    if not by_protocol:
        raise RuntimeError("No valid protocol chunks loaded.")
    return by_protocol


def build_pairs(
    files: list[Path],
    chunks_by_protocol: dict[str, list[str]],
    max_candidates: int,
    max_pairs: int,
) -> list[tuple[str, str, str]]:
    if not files:
        raise RuntimeError("No files provided to build_pairs")

    pairs: list[tuple[str, str, str]] = []
    skipped_no_query = 0
    skipped_no_protocol = 0
    skipped_no_chunks = 0

    for path in tqdm(files, desc="Building pairs"):
        with path.open("r", encoding="utf-8") as handle:
            rec = json.load(handle)

        query = as_clean_text(rec.get("query"))
        protocol_id = as_clean_text(rec.get("protocol_id"))
        if not query:
            skipped_no_query += 1
            continue
        if not protocol_id:
            skipped_no_protocol += 1
            continue
        chunks = chunks_by_protocol.get(protocol_id)
        if not chunks:
            skipped_no_chunks += 1
            continue

        pos_chunk = choose_positive_chunk(query, chunks, max_candidates=max_candidates)
        pairs.append((query, pos_chunk, protocol_id))

    dedup: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for q, p, pid in pairs:
        key = (q, p)
        if key in seen:
            continue
        seen.add(key)
        dedup.append((q, p, pid))

    if max_pairs > 0:
        dedup = dedup[:max_pairs]

    print(
        f"Pairs: {len(dedup)} | skipped_no_query={skipped_no_query} | "
        f"skipped_no_protocol={skipped_no_protocol} | skipped_no_chunks={skipped_no_chunks}"
    )
    if not dedup:
        raise RuntimeError("No usable training pairs.")
    return dedup


def split_test_files(
    files: list[Path],
    holdout_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    """Split test files into finetune-train and held-out-eval sets.

    Fine-tuning uses only finetune_files. Holdout files must never appear in
    training pairs — evaluate sweep_embeddings.py on them to get a clean metric.

    Returns (finetune_files, holdout_files).
    """
    rnd = random.Random(seed)
    shuffled = files[:]
    rnd.shuffle(shuffled)
    if len(shuffled) < 2:
        return shuffled, []
    n_holdout = max(1, int(len(shuffled) * holdout_ratio))
    n_holdout = min(n_holdout, len(shuffled) - 1)
    return shuffled[n_holdout:], shuffled[:n_holdout]


def split_pairs(
    pairs: list[tuple[str, str, str]],
    val_ratio: float,
    seed: int,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    rnd = random.Random(seed)
    pairs = pairs[:]
    rnd.shuffle(pairs)
    if len(pairs) < 2:
        return pairs, []
    val_n = max(1, int(len(pairs) * val_ratio))
    val_n = min(val_n, len(pairs) - 1)
    val_pairs = pairs[:val_n]
    train_pairs = pairs[val_n:]
    return train_pairs, val_pairs


def apply_prefixes(
    query: str,
    passage: str,
    base_model: str,
    query_prefix: str,
    passage_prefix: str,
    auto_e5_prefix: bool,
) -> tuple[str, str]:
    q_prefix = query_prefix
    p_prefix = passage_prefix
    if auto_e5_prefix and "e5" in base_model.lower() and not q_prefix and not p_prefix:
        q_prefix = "query: "
        p_prefix = "passage: "
    return f"{q_prefix}{query}", f"{p_prefix}{passage}"


def build_ir_evaluator(
    val_pairs: list[tuple[str, str, str]],
    base_model: str,
    query_prefix: str,
    passage_prefix: str,
    auto_e5_prefix: bool,
) -> InformationRetrievalEvaluator | None:
    if not val_pairs:
        return None

    corpus: dict[str, str] = {}
    queries: dict[str, str] = {}
    relevant_docs: dict[str, set[str]] = {}

    for idx, (query, passage, _) in enumerate(val_pairs):
        q_text, p_text = apply_prefixes(
            query,
            passage,
            base_model=base_model,
            query_prefix=query_prefix,
            passage_prefix=passage_prefix,
            auto_e5_prefix=auto_e5_prefix,
        )
        qid = f"q{idx}"
        did = f"d{idx}"
        queries[qid] = q_text
        corpus[did] = p_text
        relevant_docs[qid] = {did}

    return InformationRetrievalEvaluator(
        queries=queries,
        corpus=corpus,
        relevant_docs=relevant_docs,
        name="val-ir",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--chunks_path", default="data/chunks.jsonl")
    parser.add_argument("--test_dir", default="data/test_set")
    parser.add_argument("--output_dir", required=True)

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument(
        "--holdout_ratio",
        type=float,
        default=0.2,
        help="Fraction of test cases held out for evaluation (never used in fine-tuning). "
             "Default 0.2 = ~44 holdout cases out of 221. "
             "After training, evaluate sweep_embeddings.py ONLY on holdout_eval_files "
             "listed in <output_dir>/finetune_split.json.",
    )
    parser.add_argument("--max_pairs", type=int, default=0)
    parser.add_argument("--max_candidates_per_protocol", type=int, default=20)
    parser.add_argument("--eval_steps", type=int, default=0)

    parser.add_argument("--query_prefix", default="")
    parser.add_argument("--passage_prefix", default="")
    parser.add_argument("--auto_e5_prefix", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    chunks_path = Path(args.chunks_path)
    test_dir = Path(args.test_dir)
    output_dir = Path(args.output_dir)

    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing chunks file: {chunks_path}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Missing test directory: {test_dir}")

    print("Loading chunks...")
    chunks_by_protocol = load_chunks_by_protocol(chunks_path)
    print(f"Protocols with chunks: {len(chunks_by_protocol)}")

    # Split test files BEFORE building pairs to avoid data leakage.
    # Fine-tuning uses only finetune_files; holdout_files are reserved for eval.
    all_test_files = sorted(test_dir.glob("*.json"))
    if not all_test_files:
        raise RuntimeError(f"No test files in {test_dir}")

    finetune_files, holdout_files = split_test_files(
        all_test_files,
        holdout_ratio=args.holdout_ratio,
        seed=args.seed,
    )
    print(
        f"Test files: {len(all_test_files)} total | "
        f"{len(finetune_files)} for fine-tuning | "
        f"{len(holdout_files)} held out for evaluation"
    )

    # Save split so you know which files to evaluate on with sweep_embeddings.py.
    holdout_info = {
        "total_files": len(all_test_files),
        "finetune_files": sorted(f.name for f in finetune_files),
        "holdout_eval_files": sorted(f.name for f in holdout_files),
        "holdout_ratio": args.holdout_ratio,
        "seed": args.seed,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "finetune_split.json").open("w", encoding="utf-8") as handle:
        json.dump(holdout_info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"Split saved: {output_dir}/finetune_split.json")
    print("IMPORTANT: After training, evaluate sweep_embeddings.py ONLY on holdout_eval_files.")

    print("Building train pairs...")
    pairs = build_pairs(
        files=finetune_files,
        chunks_by_protocol=chunks_by_protocol,
        max_candidates=args.max_candidates_per_protocol,
        max_pairs=args.max_pairs,
    )
    train_pairs, val_pairs = split_pairs(
        pairs=pairs,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"Train pairs: {len(train_pairs)} | Val pairs: {len(val_pairs)}")

    if not train_pairs:
        raise RuntimeError("No training pairs after split.")

    print(f"Loading model: {args.base_model}")
    model = SentenceTransformer(args.base_model, device=args.device)
    model.max_seq_length = args.max_seq_length

    train_examples: list[InputExample] = []
    for query, passage, _ in train_pairs:
        q_text, p_text = apply_prefixes(
            query,
            passage,
            base_model=args.base_model,
            query_prefix=args.query_prefix,
            passage_prefix=args.passage_prefix,
            auto_e5_prefix=args.auto_e5_prefix,
        )
        train_examples.append(InputExample(texts=[q_text, p_text]))

    train_loader = DataLoader(
        train_examples,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )
    train_loss = losses.MultipleNegativesRankingLoss(model)

    warmup_steps = int(len(train_loader) * args.epochs * args.warmup_ratio)
    evaluator = build_ir_evaluator(
        val_pairs=val_pairs,
        base_model=args.base_model,
        query_prefix=args.query_prefix,
        passage_prefix=args.passage_prefix,
        auto_e5_prefix=args.auto_e5_prefix,
    )
    eval_steps = args.eval_steps
    if evaluator is not None and eval_steps <= 0:
        eval_steps = max(50, len(train_loader) // 2)

    fit_kwargs = dict(
        train_objectives=[(train_loader, train_loss)],
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": args.learning_rate},
        weight_decay=args.weight_decay,
        output_path=str(output_dir),
        show_progress_bar=True,
    )
    if evaluator is not None:
        fit_kwargs["evaluator"] = evaluator
        fit_kwargs["evaluation_steps"] = eval_steps

    print("Training...")
    model.fit(**fit_kwargs)

    output_dir.mkdir(parents=True, exist_ok=True)
    run_info = {
        "base_model": args.base_model,
        "output_dir": str(output_dir),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "finetune_files": len(finetune_files),
        "holdout_files": len(holdout_files),
        "holdout_ratio": args.holdout_ratio,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_seq_length": args.max_seq_length,
        "device": args.device,
        "seed": args.seed,
        "auto_e5_prefix": args.auto_e5_prefix,
        "query_prefix": args.query_prefix,
        "passage_prefix": args.passage_prefix,
    }
    with (output_dir / "finetune_run_info.json").open("w", encoding="utf-8") as handle:
        json.dump(run_info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print("\nFine-tuning complete")
    print(f"Saved model: {output_dir}")
    print("Next: evaluate with sweep_embeddings.py using hf:<output_dir>")
    print(
        f"Example: python sweep_embeddings.py --models hf:{output_dir} --output_root data/model_sweep_finetuned"
    )


if __name__ == "__main__":
    main()
