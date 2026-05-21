

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import requests
from tqdm import tqdm

try:
    from .icd_hierarchy import (
        ICDHierarchy,
        apply_hierarchy_boost,
        best_hierarchical_relevance,
        normalize_icd_code,
    )
except ImportError:
    from icd_hierarchy import (
        ICDHierarchy,
        apply_hierarchy_boost,
        best_hierarchical_relevance,
        normalize_icd_code,
    )

# Reduce native thread/process side effects on CPU runs.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
faiss = None


def require_faiss():
    global faiss
    if faiss is not None:
        return faiss
    try:
        import faiss as _faiss
    except ImportError as exc:
        raise RuntimeError(
            "faiss is required for indexing/search. Install dependencies with "
            "`pip install -r requirements.txt` or `pip install faiss-cpu`."
        ) from exc
    faiss = _faiss
    return faiss


@dataclass
class ModelSpec:
    raw: str
    kind: str
    name: str
    query_model: str = ""
    doc_model: str = ""


def parse_model_spec(spec: str) -> ModelSpec:
    if spec.startswith("ollama:"):
        model_name = spec.split(":", 1)[1].strip()
        if not model_name:
            raise ValueError(f"Invalid ollama spec: {spec}")
        return ModelSpec(raw=spec, kind="ollama", name=model_name)

    if spec.startswith("hf:"):
        model_name = spec.split(":", 1)[1].strip()
        if not model_name:
            raise ValueError(f"Invalid hf spec: {spec}")
        return ModelSpec(raw=spec, kind="hf", name=model_name)

    if spec.startswith("dpr:"):
        payload = spec.split(":", 1)[1].strip()
        parts = payload.split("|")
        if len(parts) != 2:
            raise ValueError(
                "DPR spec must be dpr:<question_encoder>|<context_encoder>"
            )
        q_model = parts[0].strip()
        d_model = parts[1].strip()
        if not q_model or not d_model:
            raise ValueError(f"Invalid dpr spec: {spec}")
        short_name = f"{q_model}__{d_model}"
        return ModelSpec(
            raw=spec,
            kind="dpr",
            name=short_name,
            query_model=q_model,
            doc_model=d_model,
        )

    raise ValueError(
        f"Unknown model spec: {spec}. Use ollama:..., hf:..., or dpr:...|..."
    )


def slugify(text: str) -> str:
    lowered = text.lower().strip()
    cleaned = re.sub(r"[^a-z0-9]+", "-", lowered)
    cleaned = re.sub(r"-+", "-", cleaned).strip("-")
    return cleaned or "model"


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
            item_text = as_clean_text(item)
            if item_text:
                out.append(item_text)
        return out
    item_text = as_clean_text(value)
    return [item_text] if item_text else []


def normalize_icd_targets(value: object) -> list[str]:
    return [code for code in (normalize_icd_code(v) for v in normalize_icd_list(value)) if code]


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float32), q))


def load_chunks(
    chunks_path: Path,
    max_chunks: int,
) -> tuple[list[str], list[dict]]:
    texts: list[str] = []
    metadata: list[dict] = []
    skipped_empty = 0
    skipped_no_icd = 0

    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if max_chunks > 0 and len(texts) >= max_chunks:
                break
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            text = as_clean_text(rec.get("text"))
            if not text:
                skipped_empty += 1
                continue

            icd_codes = normalize_icd_list(rec.get("icd_codes"))
            if not icd_codes:
                skipped_no_icd += 1
                continue

            texts.append(text)
            meta_entry = {
                "chunk_id": as_clean_text(rec.get("chunk_id")),
                "protocol_id": as_clean_text(rec.get("protocol_id")),
                "source_file": as_clean_text(rec.get("source_file")),
                "icd_codes": icd_codes,
                "text": text,
            }
            # Preserve optional fields from advanced preprocessing
            if "section" in rec:
                meta_entry["section"] = rec["section"]
            if "icd_weights" in rec:
                meta_entry["icd_weights"] = rec["icd_weights"]
            metadata.append(meta_entry)

    if not texts:
        raise RuntimeError("No valid chunks loaded from chunks.jsonl")

    print(
        f"Loaded chunks: {len(texts)} | skipped_empty={skipped_empty} | skipped_no_icd={skipped_no_icd}"
    )
    return texts, metadata


def load_test_cases(test_dir: Path, limit_test: int) -> list[Path]:
    files = sorted(test_dir.glob("*.json"))
    if limit_test > 0:
        files = files[:limit_test]
    if not files:
        raise RuntimeError(f"No .json test files found in {test_dir}")
    return files


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_metadata(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class BaseEncoder:
    def encode_docs(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        return


class OllamaEncoder(BaseEncoder):
    def __init__(
        self,
        model_name: str,
        ollama_url: str,
        timeout_s: float,
        doc_max_chars: int,
        query_max_chars: int,
    ):
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.timeout_s = timeout_s
        self.doc_max_chars = doc_max_chars
        self.query_max_chars = query_max_chars

    def _embed_one(self, text: str, max_chars: int) -> np.ndarray:
        text = text[:max_chars] if len(text) > max_chars else text
        response = requests.post(
            self.ollama_url,
            json={"model": self.model_name, "prompt": text},
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        vec = np.array(response.json()["embedding"], dtype=np.float32)
        vec = vec.reshape(1, -1)
        vec = normalize_rows(vec)
        return vec[0]

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for text in tqdm(texts, desc="Embedding docs (ollama)"):
            vectors.append(self._embed_one(text, self.doc_max_chars))
        return np.vstack(vectors).astype(np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for text in texts:
            vectors.append(self._embed_one(text, self.query_max_chars))
        return np.vstack(vectors).astype(np.float32)


class SentenceTransformerEncoder(BaseEncoder):
    def __init__(
        self,
        model_name: str,
        batch_size: int,
        device: str,
        query_prefix: str,
        doc_prefix: str,
        trust_remote_code: bool,
    ):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.model = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=trust_remote_code,
        )

    def _apply_prefix(self, texts: list[str], prefix: str) -> list[str]:
        if not prefix:
            return texts
        return [f"{prefix}{text}" for text in texts]

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        docs = self._apply_prefix(texts, self.doc_prefix)
        vecs = self.model.encode(
            docs,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        queries = self._apply_prefix(texts, self.query_prefix)
        vecs = self.model.encode(
            queries,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def close(self) -> None:
        if hasattr(self, 'model'):
            try:
                self.model.cpu()
            except Exception:
                pass
            del self.model
            gc.collect()
            try:
                import torch as _t
                if _t.cuda.is_available():
                    _t.cuda.empty_cache()
            except Exception:
                pass


class HFTransformersEncoder(BaseEncoder):
    def __init__(
        self,
        model_name: str,
        batch_size: int,
        device: str,
        max_length: int,
        query_prefix: str,
        doc_prefix: str,
        trust_remote_code: bool,
        pooling: str,
        use_fast_tokenizer: bool,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.batch_size = batch_size
        self.device = device
        self.max_length = max_length
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.pooling = pooling
        self.use_fast_tokenizer = use_fast_tokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            use_fast=use_fast_tokenizer,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        ).to(device)
        self.model.eval()

    def _apply_prefix(self, texts: list[str], prefix: str) -> list[str]:
        if not prefix:
            return texts
        return [f"{prefix}{text}" for text in texts]

    def _mean_pool(
        self,
        last_hidden_state,
        attention_mask,
    ):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = (last_hidden_state * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-12)
        return summed / denom

    def _encode(self, texts: list[str], prefix: str, desc: str, show_progress: bool) -> np.ndarray:
        texts = self._apply_prefix(texts, prefix)
        all_vecs: list[np.ndarray] = []
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc=desc)

        with self.torch.no_grad():
            for start in iterator:
                batch = texts[start : start + self.batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                if self.pooling == "cls":
                    vec = outputs.last_hidden_state[:, 0, :]
                else:
                    vec = self._mean_pool(
                        outputs.last_hidden_state,
                        inputs["attention_mask"],
                    )
                vec = vec.detach().cpu().numpy().astype(np.float32)
                all_vecs.append(vec)

        mat = np.vstack(all_vecs)
        return normalize_rows(mat).astype(np.float32)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode(
            texts=texts,
            prefix=self.doc_prefix,
            desc="Embedding docs (hf-transformers)",
            show_progress=True,
        )

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(
            texts=texts,
            prefix=self.query_prefix,
            desc="Embedding queries (hf-transformers)",
            show_progress=False,
        )

    def close(self) -> None:
        if hasattr(self, 'model'):
            del self.model
            gc.collect()


class DPREncoder(BaseEncoder):
    def __init__(
        self,
        query_model: str,
        doc_model: str,
        batch_size: int,
        device: str,
        max_length: int,
        query_prefix: str,
        doc_prefix: str,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.batch_size = batch_size
        self.max_length = max_length
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.device = device

        self.q_tokenizer = AutoTokenizer.from_pretrained(query_model)
        self.q_model = AutoModel.from_pretrained(query_model).to(device)
        self.q_model.eval()

        self.d_tokenizer = AutoTokenizer.from_pretrained(doc_model)
        self.d_model = AutoModel.from_pretrained(doc_model).to(device)
        self.d_model.eval()

    def _apply_prefix(self, texts: list[str], prefix: str) -> list[str]:
        if not prefix:
            return texts
        return [f"{prefix}{text}" for text in texts]

    def _encode(
        self,
        texts: list[str],
        tokenizer,
        model,
        prefix: str,
        desc: str,
    ) -> np.ndarray:
        texts = self._apply_prefix(texts, prefix)
        all_vecs: list[np.ndarray] = []
        with self.torch.no_grad():
            iterator = range(0, len(texts), self.batch_size)
            iterator = tqdm(iterator, desc=desc)
            for start in iterator:
                batch = texts[start : start + self.batch_size]
                tokenized = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                tokenized = {k: v.to(self.device) for k, v in tokenized.items()}
                outputs = model(**tokenized)
                if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    vec = outputs.pooler_output
                else:
                    vec = outputs.last_hidden_state[:, 0, :]
                vec = vec.detach().cpu().numpy().astype(np.float32)
                all_vecs.append(vec)
        mat = np.vstack(all_vecs)
        return normalize_rows(mat).astype(np.float32)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode(
            texts=texts,
            tokenizer=self.d_tokenizer,
            model=self.d_model,
            prefix=self.doc_prefix,
            desc="Embedding docs (dpr)",
        )

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(
            texts=texts,
            tokenizer=self.q_tokenizer,
            model=self.q_model,
            prefix=self.query_prefix,
            desc="Embedding queries (dpr)",
        )

    def close(self) -> None:
        del self.q_model
        del self.d_model
        gc.collect()


def default_prefixes(model_name: str, query_prefix: str, doc_prefix: str) -> tuple[str, str]:
    if query_prefix or doc_prefix:
        return query_prefix, doc_prefix
    if "e5" in model_name.lower():
        return "query: ", "passage: "
    return "", ""


def build_encoder(spec: ModelSpec, args: argparse.Namespace) -> BaseEncoder:
    if spec.kind == "ollama":
        return OllamaEncoder(
            model_name=spec.name,
            ollama_url=args.ollama_url,
            timeout_s=args.timeout_s,
            doc_max_chars=args.doc_max_chars,
            query_max_chars=args.query_max_chars,
        )

    if spec.kind == "hf":
        q_prefix, d_prefix = default_prefixes(
            spec.name, args.query_prefix, args.doc_prefix
        )
        if args.hf_backend == "transformers":
            return HFTransformersEncoder(
                model_name=spec.name,
                batch_size=args.batch_size,
                device=args.device,
                max_length=args.max_length,
                query_prefix=q_prefix,
                doc_prefix=d_prefix,
                trust_remote_code=args.trust_remote_code,
                pooling=args.hf_pooling,
                use_fast_tokenizer=args.use_fast_tokenizer,
            )
        return SentenceTransformerEncoder(
            model_name=spec.name,
            batch_size=args.batch_size,
            device=args.device,
            query_prefix=q_prefix,
            doc_prefix=d_prefix,
            trust_remote_code=args.trust_remote_code,
        )

    if spec.kind == "dpr":
        return DPREncoder(
            query_model=spec.query_model,
            doc_model=spec.doc_model,
            batch_size=args.batch_size,
            device=args.device,
            max_length=args.max_length,
            query_prefix=args.query_prefix,
            doc_prefix=args.doc_prefix,
        )

    raise ValueError(f"Unsupported spec kind: {spec.kind}")


def rank_icd_codes(
    scores: np.ndarray,
    indices: np.ndarray,
    metadata: list[dict],
    predict_k: int,
) -> tuple[list[str], dict[str, float]]:
    code_scores: dict[str, float] = {}
    for score, idx in zip(scores, indices):
        idx = int(idx)
        if idx < 0 or idx >= len(metadata):
            continue
        item = metadata[idx]
        icd_codes = normalize_icd_list(item.get("icd_codes"))
        if not icd_codes:
            continue
        contribution = max(0.0, float(score))
        # Use per-code weights if available (from refine_icd_assignment.py),
        # otherwise normalize by number of codes.
        icd_weights = item.get("icd_weights")
        if icd_weights:
            # Redistribute contribution proportionally to per-code weights.
            # Divide by sum(weights) so the total budget equals contribution,
            # rather than dividing by len(icd_codes) which would double-penalize
            # multi-code protocols that already have weights < 1.0.
            total_weight = sum(float(icd_weights.get(c, 0.5)) for c in icd_codes)
            if total_weight <= 0:
                total_weight = len(icd_codes)
            for code in icd_codes:
                norm_code = normalize_icd_code(code)
                if not norm_code:
                    continue
                w = float(icd_weights.get(code, 0.5))
                code_scores[norm_code] = code_scores.get(norm_code, 0.0) + contribution * w / total_weight
        else:
            weight = contribution / len(icd_codes)
            for code in icd_codes:
                norm_code = normalize_icd_code(code)
                if not norm_code:
                    continue
                code_scores[norm_code] = code_scores.get(norm_code, 0.0) + weight
    ranked = sorted(code_scores.items(), key=lambda x: (-x[1], x[0]))
    predictions = [code for code, _ in ranked[:predict_k]]
    return predictions, code_scores


def rank_icd_codes_protocol_first(
    scores: np.ndarray,
    indices: np.ndarray,
    metadata: list[dict],
    predict_k: int,
) -> tuple[list[str], dict[str, float]]:
    """Rank ICD codes by combining protocol relevance with code-level evidence.

    For each retrieved chunk, codes explicitly mentioned in the chunk text
    get a strong score boost.  Codes only listed in the protocol's global
    icd_codes (but not mentioned in the chunk) get a weak contribution.
    This disambiguates codes *within* a protocol — the key bottleneck.
    """
    from collections import defaultdict

    code_scores: dict[str, float] = defaultdict(float)

    for score, idx in zip(scores, indices):
        idx = int(idx)
        if idx < 0 or idx >= len(metadata):
            continue
        item = metadata[idx]
        icd_codes = normalize_icd_list(item.get("icd_codes"))
        if not icd_codes:
            continue
        s = max(0.0, float(score))
        chunk_text = item.get("text", "")

        for code in icd_codes:
            norm_code = normalize_icd_code(code)
            if not norm_code:
                continue
            compact_code = norm_code.replace(".", "")
            mentions_code = (
                re.search(rf"(?<!\w){re.escape(norm_code)}(?!\w)", chunk_text)
                or re.search(rf"(?<!\w){re.escape(compact_code)}(?!\w)", chunk_text)
            )
            if mentions_code:
                code_scores[norm_code] += s  # mentioned in text = full score
            else:
                code_scores[norm_code] += s * 0.05  # listed but not mentioned = weak

    ranked = sorted(code_scores.items(), key=lambda x: (-x[1], x[0]))
    predictions = [code for code, _ in ranked[:predict_k]]
    return predictions, dict(ranked[:predict_k])


def maybe_apply_hierarchy_boost(
    code_scores: dict[str, float],
    hierarchy: ICDHierarchy | None,
    hierarchy_mode: str,
    parent_weight: float,
    chapter_weight: float,
) -> dict[str, float]:
    if hierarchy is None or hierarchy_mode != "boost" or not code_scores:
        return code_scores
    return apply_hierarchy_boost(
        code_scores=code_scores,
        hierarchy=hierarchy,
        parent_weight=parent_weight,
        chapter_weight=chapter_weight,
    )


def predictions_from_scores(code_scores: dict[str, float], predict_k: int) -> list[str]:
    ranked = sorted(code_scores.items(), key=lambda x: (-x[1], x[0]))
    return [code for code, _ in ranked[:predict_k]]


def relevant_codes_for_case(gt: str, valid_icd_codes: set[str], dataset_format: str) -> list[str]:
    if dataset_format == "mimic4_multilabel":
        return sorted(valid_icd_codes)
    return [gt] if gt else []


def compute_mrr(results: list[dict]) -> float:
    """Mean Reciprocal Rank of the ground-truth ICD code within the predictions list."""
    rr_sum = 0.0
    counted = 0
    for r in results:
        relevant = set(r.get("relevant_icd_codes") or normalize_icd_targets(r.get("gt", "")))
        preds = r.get("predictions", [])
        if not relevant or r.get("query_was_empty"):
            continue
        counted += 1
        rank = next((i + 1 for i, pred in enumerate(preds) if pred in relevant), None)
        if rank is not None:
            rr_sum += 1.0 / rank
    return rr_sum / counted if counted > 0 else 0.0


def compute_ndcg_at_k(results: list[dict], k: int = 5) -> float:
    """NDCG@K treating the ground-truth ICD code as the single relevant item."""
    import math

    ndcg_sum = 0.0
    counted = 0
    for r in results:
        relevant = set(r.get("relevant_icd_codes") or normalize_icd_targets(r.get("gt", "")))
        preds = r.get("predictions", [])[:k]
        if not relevant or r.get("query_was_empty"):
            continue
        counted += 1
        rank = next((i + 1 for i, pred in enumerate(preds) if pred in relevant), None)
        if rank is not None:
            dcg = 1.0 / math.log2(rank + 1)
        else:
            dcg = 0.0
        idcg = 1.0 / math.log2(2)  # ideal: gt at rank 1
        ndcg_sum += dcg / idcg
    return ndcg_sum / counted if counted > 0 else 0.0


def compute_hierarchical_mrr(results: list[dict]) -> float:
    rr_sum = 0.0
    counted = 0
    for r in results:
        if r.get("query_was_empty"):
            continue
        counted += 1
        for i, rel in enumerate(r.get("hierarchical_relevance_by_rank", []), start=1):
            if float(rel) > 0:
                rr_sum += float(rel) / i
                break
    return rr_sum / counted if counted else 0.0


def summarize_hierarchy(results: list[dict]) -> dict:
    scored = [r for r in results if not r.get("query_was_empty")]
    if not scored:
        return {
            "hierarchical_accuracy_at_1_percent": 0.0,
            "hierarchical_mrr": 0.0,
            "avg_icd_distance_at_1": None,
            "near_miss_same_parent_percent": 0.0,
            "near_miss_same_chapter_percent": 0.0,
        }

    rel_hits = sum(1 for r in scored if float(r.get("hierarchical_relevance_at_1", 0.0)) > 0)
    distances = [r.get("icd_distance_at_1") for r in scored if r.get("icd_distance_at_1") is not None]
    same_parent = sum(1 for r in scored if r.get("hierarchical_relation_at_1") == "parent")
    same_chapter = sum(1 for r in scored if r.get("hierarchical_relation_at_1") == "chapter")

    return {
        "hierarchical_accuracy_at_1_percent": round(100.0 * rel_hits / len(scored), 2),
        "hierarchical_mrr": round(compute_hierarchical_mrr(scored), 4),
        "avg_icd_distance_at_1": round(statistics.mean(distances), 4) if distances else None,
        "near_miss_same_parent_percent": round(100.0 * same_parent / len(scored), 2),
        "near_miss_same_chapter_percent": round(100.0 * same_chapter / len(scored), 2),
    }


def rerank_results(
    results: list[dict],
    ollama_model: str,
    ollama_base_url: str,
    max_chunks: int,
    max_chars_per_chunk: int,
    timeout_s: float,
) -> tuple[list[dict], float, float]:
    """Apply LLM reranking to results that have _retrieved_chunks.

    Returns (updated_results, reranked_strict_acc_percent, reranked_lenient_acc_percent).
    """
    import requests as _requests

    def _call_llm(query: str, chunks: list[dict]) -> str:
        # Group chunks by ICD code to present as differential diagnosis candidates.
        code_evidence: dict[str, list[str]] = {}
        all_codes: list[str] = []
        seen: set[str] = set()
        for ch in chunks[:max_chunks]:
            text = ch.get("text", "")[:max_chars_per_chunk]
            for c in ch.get("icd_codes", []):
                if c not in seen:
                    seen.add(c)
                    all_codes.append(c)
                code_evidence.setdefault(c, [])
                if len(code_evidence[c]) < 2:  # max 2 snippets per code
                    code_evidence[c].append(text[:300])

        if not all_codes:
            return ""

        # Build differential diagnosis prompt
        candidates = []
        for i, code in enumerate(all_codes[:15]):
            snippets = code_evidence.get(code, [])
            evidence = " | ".join(s[:200] for s in snippets) if snippets else "нет данных"
            candidates.append(f"{i+1}. {code}: {evidence}")

        system = (
            "Вы — медицинский эксперт. Проведите дифференциальную диагностику.\n"
            "Ответьте ТОЛЬКО одним кодом МКБ-10."
        )
        user = (
            f"Симптомы пациента:\n{query}\n\n"
            f"Кандидаты для диагноза:\n" + "\n".join(candidates) +
            f"\n\nКакой код МКБ-10 наиболее соответствует симптомам? Ответьте ТОЛЬКО кодом:"
        )
        try:
            resp = _requests.post(
                f"{ollama_base_url}/api/chat",
                json={
                    "model": ollama_model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=timeout_s,
            )
            resp.raise_for_status()
            raw = resp.json().get("message", {}).get("content", "").strip()
        except Exception:
            return ""

        # Extract first token and validate against available codes.
        token = raw.split()[0].strip(".,;:!?()[]\"'") if raw.strip() else ""
        if token in all_codes:
            return token
        for c in all_codes:
            if c in raw:
                return c
        return ""

    scored = [r for r in results if not r.get("query_was_empty")]
    n_scored = len(scored) if scored else 1

    strict_hits = 0
    lenient_hits = 0
    for r in results:
        if r.get("query_was_empty") or not r.get("_retrieved_chunks"):
            r["reranked_prediction"] = r.get("top_prediction", "")
            r["reranked_strict_accuracy_at_1"] = r.get("strict_accuracy_at_1", 0)
            r["reranked_accuracy_at_1"] = r.get("accuracy_at_1", 0)
        else:
            pred = _call_llm(r["_query"], r["_retrieved_chunks"])
            if not pred:
                pred = r.get("top_prediction", "")
            gt = r.get("gt", "")
            valid = set(r.get("valid_icd_codes", []))
            strict = 1 if pred and pred == gt else 0
            lenient = 1 if pred and pred in valid else 0
            r["reranked_prediction"] = pred
            r["reranked_strict_accuracy_at_1"] = strict
            r["reranked_accuracy_at_1"] = lenient
            strict_hits += strict
            lenient_hits += lenient

    return (
        results,
        round(100.0 * strict_hits / n_scored, 2),
        round(100.0 * lenient_hits / n_scored, 2),
    )


def ensure_finite(name: str, mat: np.ndarray) -> None:
    if np.isfinite(mat).all():
        return
    bad = int(np.size(mat) - np.isfinite(mat).sum())
    raise RuntimeError(f"{name} contains {bad} non-finite values (NaN/Inf)")


def _corpus_fingerprint(chunk_texts: list[str]) -> str:
    """Fast fingerprint: count + hash of first/last chunk texts."""
    import hashlib
    h = hashlib.md5()
    h.update(str(len(chunk_texts)).encode())
    if chunk_texts:
        h.update(chunk_texts[0][:200].encode("utf-8", errors="replace"))
        h.update(chunk_texts[-1][:200].encode("utf-8", errors="replace"))
    return h.hexdigest()


def build_or_load_index(
    model_dir: Path,
    encoder: BaseEncoder,
    chunk_texts: list[str],
    chunk_metadata: list[dict],
    rebuild: bool,
) -> tuple[faiss.Index, list[dict]]:
    faiss_lib = require_faiss()
    index_path = model_dir / "index.faiss"
    meta_path = model_dir / "index_meta.jsonl"
    manifest_path = model_dir / "index_manifest.json"

    corpus_fp = _corpus_fingerprint(chunk_texts)

    if not rebuild and index_path.exists() and meta_path.exists():
        # Check manifest fingerprint to detect stale cache
        manifest_ok = False
        if manifest_path.exists():
            with manifest_path.open() as f:
                manifest = json.load(f)
            manifest_ok = manifest.get("corpus_fingerprint") == corpus_fp

        if not manifest_ok:
            print("Corpus changed since last index build, rebuilding...")
        else:
            index = faiss_lib.read_index(str(index_path))
            metadata = load_metadata(meta_path)
            if index.ntotal == len(metadata):
                for i, item in enumerate(metadata):
                    if "text" not in item and i < len(chunk_texts):
                        item["text"] = chunk_texts[i]
                print("Using cached index")
                return index, metadata
            print("Cached index/metadata mismatch, rebuilding...")

    print("Building index from chunks...")
    embeddings = encoder.encode_docs(chunk_texts)
    ensure_finite("Document embeddings", embeddings)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    index = faiss_lib.IndexFlatIP(dim)
    index.add(embeddings)

    model_dir.mkdir(parents=True, exist_ok=True)
    faiss_lib.write_index(index, str(index_path))
    write_jsonl(meta_path, chunk_metadata)
    with manifest_path.open("w") as f:
        json.dump({"corpus_fingerprint": corpus_fp, "num_chunks": len(chunk_texts)}, f)
    return index, chunk_metadata


def evaluate_model(
    encoder: BaseEncoder,
    index: faiss.Index,
    metadata: list[dict],
    test_files: list[Path],
    retrieve_k: int,
    predict_k: int,
    recall_k: int,
    aggregation: str = "code_level",
    chunk_texts: list[str] | None = None,
    store_chunks_for_rerank: bool = False,
    cross_encoder=None,
    hierarchy: ICDHierarchy | None = None,
    hierarchy_mode: str = "none",
    hierarchy_parent_weight: float = 0.35,
    hierarchy_chapter_weight: float = 0.10,
    dataset_format: str = "local_single",
) -> tuple[list[dict], dict, list[dict]]:
    results: list[dict] = []
    errors: list[dict] = []

    for file_path in tqdm(test_files, desc="Evaluating"):
        try:
            with file_path.open("r", encoding="utf-8") as handle:
                case = json.load(handle)

            query = as_clean_text(case.get("query"))
            gt = normalize_icd_code(case.get("gt"))
            protocol_id = as_clean_text(case.get("protocol_id"))
            case_dataset_format = as_clean_text(case.get("dataset_format")) or dataset_format
            valid_icd_codes = set(normalize_icd_targets(case.get("icd_codes")))
            if gt:
                valid_icd_codes.add(gt)
            relevant_icd_codes = relevant_codes_for_case(
                gt=gt,
                valid_icd_codes=valid_icd_codes,
                dataset_format=case_dataset_format,
            )

            retrieved_chunks: list[dict] = []
            if not query:
                predictions: list[str] = []
                code_scores: dict[str, float] = {}
                latency_s = 0.0
                query_was_empty = True
            else:
                t0 = time.perf_counter()
                q_vec = encoder.encode_queries([query])
                ensure_finite("Query embedding", q_vec)
                q_vec = q_vec.reshape(1, -1).astype(np.float32)
                k = min(retrieve_k, index.ntotal)
                if k <= 0:
                    predictions = []
                    code_scores = {}
                    retrieved_chunks = []
                else:
                    scores, indices = index.search(q_vec, k=k)

                    # Cross-encoder re-scoring: replace FAISS scores
                    if cross_encoder is not None and chunk_texts is not None:
                        pairs = []
                        valid_positions = []
                        for pos, raw_idx in enumerate(indices[0]):
                            raw_idx = int(raw_idx)
                            if 0 <= raw_idx < len(chunk_texts):
                                pairs.append((query, chunk_texts[raw_idx]))
                                valid_positions.append(pos)
                        if pairs:
                            ce_scores = cross_encoder.predict(pairs)
                            # Replace FAISS scores with cross-encoder scores
                            for i, pos in enumerate(valid_positions):
                                scores[0][pos] = float(ce_scores[i])
                            # Re-order by cross-encoder score (descending)
                            order = np.argsort(-scores[0])
                            scores[0] = scores[0][order]
                            indices[0] = indices[0][order]

                    rank_fn = rank_icd_codes_protocol_first if aggregation == "protocol_level" else rank_icd_codes
                    predictions, code_scores = rank_fn(
                        scores=scores[0],
                        indices=indices[0],
                        metadata=metadata,
                        predict_k=predict_k,
                    )
                    code_scores = maybe_apply_hierarchy_boost(
                        code_scores=code_scores,
                        hierarchy=hierarchy,
                        hierarchy_mode=hierarchy_mode,
                        parent_weight=hierarchy_parent_weight,
                        chapter_weight=hierarchy_chapter_weight,
                    )
                    if hierarchy is not None and hierarchy_mode == "boost":
                        predictions = predictions_from_scores(code_scores, predict_k)
                    if store_chunks_for_rerank and chunk_texts is not None:
                        retrieved_chunks = []
                        for raw_idx in indices[0]:
                            raw_idx = int(raw_idx)
                            if 0 <= raw_idx < len(metadata):
                                m = metadata[raw_idx]
                                t = chunk_texts[raw_idx] if raw_idx < len(chunk_texts) else ""
                                retrieved_chunks.append({
                                    "text": t,
                                    "icd_codes": m.get("icd_codes", []),
                                    "section": m.get("section", ""),
                                })
                latency_s = time.perf_counter() - t0
                query_was_empty = False

            top_prediction = predictions[0] if predictions else ""
            if case_dataset_format == "mimic4_multilabel":
                strict_acc1 = 1 if top_prediction and top_prediction in valid_icd_codes else 0
            else:
                strict_acc1 = 1 if top_prediction == gt and top_prediction else 0
            acc1 = 1 if top_prediction and top_prediction in valid_icd_codes else 0
            rec_k = 1 if any(c in valid_icd_codes for c in predictions[:recall_k]) else 0
            top_scores = sorted(code_scores.items(), key=lambda x: (-x[1], x[0]))[:predict_k]
            hierarchy_rel = 0.0
            hierarchy_relation = ""
            hierarchy_distance = None
            hierarchy_by_rank: list[float] = []
            if hierarchy is not None and hierarchy_mode in {"boost", "metrics"}:
                hierarchy_rel, hierarchy_relation, hierarchy_distance = best_hierarchical_relevance(
                    prediction=top_prediction,
                    targets=relevant_icd_codes,
                    hierarchy=hierarchy,
                    parent_weight=hierarchy_parent_weight,
                    chapter_weight=hierarchy_chapter_weight,
                )
                hierarchy_by_rank = [
                    best_hierarchical_relevance(
                        prediction=pred,
                        targets=relevant_icd_codes,
                        hierarchy=hierarchy,
                        parent_weight=hierarchy_parent_weight,
                        chapter_weight=hierarchy_chapter_weight,
                    )[0]
                    for pred in predictions
                ]

            row: dict = {
                "file": file_path.name,
                "case_id": as_clean_text(case.get("case_id")),
                "source_dataset": as_clean_text(case.get("source_dataset")),
                "dataset_format": case_dataset_format,
                "protocol_id": protocol_id,
                "gt": gt,
                "valid_icd_codes": sorted(valid_icd_codes),
                "relevant_icd_codes": relevant_icd_codes,
                "predictions": predictions,
                "top_prediction": top_prediction,
                "top_code_scores": [
                    {"icd_code": c, "score": round(s, 6)} for c, s in top_scores
                ],
                "accuracy_at_1": acc1,
                "strict_accuracy_at_1": strict_acc1,
                "recall_at_k": rec_k,
                "latency_s": round(latency_s, 6),
                "query_was_empty": query_was_empty,
            }
            if hierarchy is not None and hierarchy_mode in {"boost", "metrics"}:
                row.update({
                    "hierarchical_relevance_at_1": round(hierarchy_rel, 6),
                    "hierarchical_relation_at_1": hierarchy_relation,
                    "icd_distance_at_1": hierarchy_distance,
                    "hierarchical_relevance_by_rank": hierarchy_by_rank,
                })
            if store_chunks_for_rerank:
                row["_query"] = query
                row["_retrieved_chunks"] = retrieved_chunks if not query_was_empty else []
            results.append(row)
        except Exception as exc:
            errors.append({"file": file_path.name, "error": str(exc)})

    total = len(results)
    if total == 0:
        raise RuntimeError("All cases failed for this model.")

    acc1 = 100.0 * sum(r["accuracy_at_1"] for r in results) / total
    strict_acc1 = 100.0 * sum(r["strict_accuracy_at_1"] for r in results) / total
    rec_k = 100.0 * sum(r["recall_at_k"] for r in results) / total
    latencies = [float(r["latency_s"]) for r in results]
    empty_query_cases = sum(1 for r in results if r.get("query_was_empty"))

    summary = {
        "cases_total": len(test_files),
        "cases_scored": total,
        "cases_failed": len(errors),
        "cases_with_empty_query": empty_query_cases,
        # strict_accuracy_at_1 matches the official qazcode-nu/evaluate.py grader
        # (top prediction must equal gt exactly).
        "strict_accuracy_at_1_percent": round(strict_acc1, 2),
        # lenient_accuracy_at_1: top prediction is any code in the valid_icd_codes list.
        # Useful for measuring protocol-level retrieval quality but NOT the official metric.
        "lenient_accuracy_at_1_percent": round(acc1, 2),
        f"recall_at_{recall_k}_percent": round(rec_k, 2),
        "mrr": round(compute_mrr(results), 4),
        f"ndcg_at_{predict_k}": round(compute_ndcg_at_k(results, k=predict_k), 4),
        "latency_avg_s": round(statistics.mean(latencies), 4),
        "latency_p50_s": round(statistics.median(latencies), 4),
        "latency_p95_s": round(percentile(latencies, 95), 4),
        "latency_max_s": round(max(latencies), 4),
        "retrieve_k": retrieve_k,
        "predict_k": predict_k,
        "recall_k": recall_k,
        "dataset_format": dataset_format,
    }
    if hierarchy is not None and hierarchy_mode in {"boost", "metrics"}:
        summary.update(summarize_hierarchy(results))
        summary["hierarchy_mode"] = hierarchy_mode
        summary["hierarchy_parent_weight"] = hierarchy_parent_weight
        summary["hierarchy_chapter_weight"] = hierarchy_chapter_weight
    return results, summary, errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model specs: ollama:..., hf:..., dpr:query|doc",
    )
    parser.add_argument("--chunks_path", default="data/chunks.jsonl")
    parser.add_argument("--test_dir", default="data/test_set")
    parser.add_argument("--output_root", default="data/model_sweep")
    parser.add_argument("--retrieve_k", type=int, default=20)
    parser.add_argument("--predict_k", type=int, default=5)
    parser.add_argument("--recall_k", type=int, default=3)
    parser.add_argument("--limit_test", type=int, default=0)
    parser.add_argument("--max_chunks", type=int, default=0)
    parser.add_argument("--rebuild", action="store_true")

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument(
        "--hf_backend",
        choices=["sentence_transformers", "transformers"],
        default="sentence_transformers",
    )
    parser.add_argument(
        "--hf_pooling",
        choices=["mean", "cls"],
        default="mean",
    )
    parser.add_argument(
        "--use_fast_tokenizer",
        action="store_true",
        help="Use fast tokenizer for HF transformers backend. Default is slow tokenizer for stability.",
    )
    parser.add_argument("--query_prefix", default="")
    parser.add_argument("--doc_prefix", default="")

    parser.add_argument("--ollama_url", default="http://localhost:11434/api/embeddings")
    parser.add_argument("--timeout_s", type=float, default=30.0)
    parser.add_argument("--doc_max_chars", type=int, default=1500)
    parser.add_argument("--query_max_chars", type=int, default=1500)
    parser.add_argument(
        "--aggregation",
        choices=["code_level", "protocol_level"],
        default="code_level",
        help="Score aggregation strategy: code_level (sum per ICD code) or protocol_level (rank protocols first).",
    )
    parser.add_argument(
        "--icd_hierarchy_path",
        default="",
        help="Optional CDC/CMS ICD-10-CM code-description file for hierarchy-aware metrics/scoring.",
    )
    parser.add_argument(
        "--hierarchy_mode",
        choices=["none", "boost", "metrics"],
        default="none",
        help="none=no hierarchy; metrics=report hierarchy metrics only; boost=smooth code scores across ICD neighbors.",
    )
    parser.add_argument(
        "--hierarchy_parent_weight",
        type=float,
        default=0.35,
        help="Partial credit/boost weight for codes sharing the same ICD category.",
    )
    parser.add_argument(
        "--hierarchy_chapter_weight",
        type=float,
        default=0.10,
        help="Partial credit/boost weight for codes sharing the same ICD chapter.",
    )
    parser.add_argument(
        "--dataset_format",
        choices=["local_single", "mimic4_multilabel", "mimic4_primary"],
        default="local_single",
        help="Evaluation target semantics. MIMIC multilabel treats any assigned ICD-10 code as relevant.",
    )

    # LLM reranking (Advanced RAG key differentiator)
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="After dense retrieval, rerank with a local LLM to select the best ICD code. "
             "Adds reranked_strict_accuracy_at_1_percent to the summary.",
    )
    parser.add_argument(
        "--rerank_model",
        default="llama3",
        help="Ollama model name to use for reranking (default: llama3).",
    )
    parser.add_argument(
        "--rerank_ollama_base_url",
        default="http://localhost:11434",
        help="Ollama base URL for the reranker LLM.",
    )
    parser.add_argument(
        "--rerank_max_chunks",
        type=int,
        default=5,
        help="How many retrieved chunks to show the LLM per query.",
    )
    parser.add_argument(
        "--rerank_max_chars",
        type=int,
        default=500,
        help="Max chars per chunk sent to the LLM.",
    )
    parser.add_argument(
        "--rerank_timeout",
        type=float,
        default=120.0,
        help="Timeout in seconds for each LLM rerank call.",
    )

    # Cross-encoder reranking (better than generative LLM reranking)
    parser.add_argument(
        "--cross_encoder",
        default="",
        help="Cross-encoder model for reranking FAISS results, e.g. BAAI/bge-reranker-v2-m3. "
             "Re-scores (query, chunk) pairs before code aggregation.",
    )

    # LLM generation step (the "G" in RAG)
    parser.add_argument(
        "--llm",
        default="",
        help="HuggingFace model for LLM generation step, e.g. google/gemma-3-12b-it. "
             "Loaded in 4-bit after retrieval+reranking. Picks final ICD code from candidates.",
    )
    parser.add_argument(
        "--llm_max_chunks",
        type=int,
        default=10,
        help="Number of top retrieved chunks to show the LLM.",
    )
    parser.add_argument(
        "--llm_max_chars",
        type=int,
        default=800,
        help="Max chars per chunk sent to the LLM.",
    )
    return parser.parse_args()


def llm_generate_predictions(
    results: list[dict],
    llm_model_name: str,
    device: str,
    max_chunks: int = 10,
    max_chars: int = 800,
) -> list[dict]:
    """LLM generation step: the 'G' in RAG.

    For each case, sends the patient query + top retrieved chunks to an LLM
    and asks it to pick the most appropriate ICD code via differential diagnosis.
    Returns updated results with LLM predictions.
    """
    import torch

    print(f"\n--- LLM Generation Step ---")
    print(f"Loading {llm_model_name} in 4-bit quantization...")

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    hf_token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        token=hf_token,
    )
    print("LLM loaded.")

    scored = [r for r in results if not r.get("query_was_empty")]
    llm_strict_hits = 0
    llm_lenient_hits = 0

    for r in tqdm(scored, desc="LLM generation"):
        query = r.get("_query", "")
        chunks = r.get("_retrieved_chunks", [])
        gt = r.get("gt", "")
        valid_codes = set(r.get("valid_icd_codes", []))
        candidate_codes = r.get("predictions", [])

        if not query or not chunks or not candidate_codes:
            r["llm_prediction"] = ""
            continue

        # Build evidence per candidate code from retrieved chunks
        code_evidence: dict[str, list[str]] = {}
        for ch in chunks[:max_chunks]:
            text = ch.get("text", "")[:max_chars]
            for c in ch.get("icd_codes", []):
                if c in candidate_codes:
                    code_evidence.setdefault(c, [])
                    if len(code_evidence[c]) < 2:
                        code_evidence[c].append(text[:400])

        # Build differential diagnosis prompt
        candidates_text = []
        for i, code in enumerate(candidate_codes[:15]):
            snippets = code_evidence.get(code, [])
            if snippets:
                evidence = " | ".join(s for s in snippets)
            else:
                evidence = "(нет прямых упоминаний в тексте)"
            candidates_text.append(f"{i+1}. {code}: {evidence}")

        prompt = (
            f"Вы — медицинский эксперт по кодированию МКБ-10. "
            f"Проведите дифференциальную диагностику и выберите наиболее подходящий код.\n\n"
            f"Симптомы пациента:\n{query}\n\n"
            f"Кандидаты для диагноза с доказательствами из клинических протоколов:\n"
            + "\n".join(candidates_text) +
            f"\n\nКакой ОДИН код МКБ-10 наиболее соответствует описанным симптомам? "
            f"Ответьте ТОЛЬКО кодом МКБ-10, без объяснений."
        )

        messages = [{"role": "user", "content": prompt}]
        encoded = tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True
        )
        # apply_chat_template returns a raw tensor or a BatchEncoding depending on model
        if hasattr(encoded, 'input_ids'):
            input_ids = encoded.input_ids.to(model.device)
        else:
            input_ids = encoded.to(model.device)

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=32,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        response = tokenizer.decode(output[0][input_ids.shape[1]:], skip_special_tokens=True).strip()

        # Extract ICD code from response
        llm_code = ""
        # Try exact match first
        first_token = response.split()[0].strip(".,;:!?()[]\"'") if response.strip() else ""
        if first_token in candidate_codes:
            llm_code = first_token
        else:
            # Search for any candidate code in the response
            for c in candidate_codes:
                if c in response:
                    llm_code = c
                    break

        r["llm_prediction"] = llm_code
        r["llm_raw_response"] = response

        if llm_code == gt:
            llm_strict_hits += 1
        if llm_code in valid_codes:
            llm_lenient_hits += 1

    n_scored = len(scored) if scored else 1
    llm_strict_pct = round(100.0 * llm_strict_hits / n_scored, 2)
    llm_lenient_pct = round(100.0 * llm_lenient_hits / n_scored, 2)

    print(f"\nLLM generation results:")
    print(f"  Strict Acc@1:  {llm_strict_pct}%")
    print(f"  Lenient Acc@1: {llm_lenient_pct}%")

    # Clean up LLM from VRAM
    del model, tokenizer
    torch.cuda.empty_cache()
    gc.collect()

    return results, llm_strict_pct, llm_lenient_pct


def main() -> None:
    args = parse_args()
    chunks_path = Path(args.chunks_path)
    test_dir = Path(args.test_dir)
    output_root = Path(args.output_root)

    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing chunks file: {chunks_path}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Missing test directory: {test_dir}")

    chunk_texts, chunk_metadata = load_chunks(chunks_path, max_chunks=args.max_chunks)
    test_files = load_test_cases(test_dir, limit_test=args.limit_test)
    hierarchy = None
    if args.hierarchy_mode != "none":
        if args.icd_hierarchy_path:
            hierarchy = ICDHierarchy.from_codes_file(args.icd_hierarchy_path)
            print(f"Loaded ICD hierarchy codes: {len(hierarchy.nodes)}")
        else:
            corpus_codes = {
                normalize_icd_code(code)
                for item in chunk_metadata
                for code in normalize_icd_list(item.get("icd_codes"))
            }
            case_codes: set[str] = set()
            for path in test_files:
                with path.open("r", encoding="utf-8") as handle:
                    case = json.load(handle)
                case_codes.update(normalize_icd_targets(case.get("icd_codes")))
                gt = normalize_icd_code(case.get("gt"))
                if gt:
                    case_codes.add(gt)
            hierarchy = ICDHierarchy.from_codes(corpus_codes | case_codes)
            print(f"Built lightweight ICD hierarchy from local codes: {len(hierarchy.nodes)}")

    # Load cross-encoder if requested
    ce_model = None
    if args.cross_encoder:
        from sentence_transformers import CrossEncoder
        print(f"Loading cross-encoder: {args.cross_encoder}")
        ce_model = CrossEncoder(args.cross_encoder, device=args.device)
        print("Cross-encoder loaded.")

    leaderboard: list[dict] = []
    for raw_spec in args.models:
        spec = parse_model_spec(raw_spec)
        model_slug = slugify(spec.raw)
        model_dir = output_root / model_slug
        model_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 72)
        print(f"Model: {spec.raw}")
        print(f"Output dir: {model_dir}")

        config_path = model_dir / "run_config.json"
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "model_spec": spec.raw,
                    "kind": spec.kind,
                    "device": args.device,
                    "batch_size": args.batch_size,
                    "max_length": args.max_length,
                    "hf_backend": args.hf_backend,
                    "hf_pooling": args.hf_pooling,
                    "use_fast_tokenizer": args.use_fast_tokenizer,
                    "retrieve_k": args.retrieve_k,
                    "predict_k": args.predict_k,
                    "recall_k": args.recall_k,
                    "limit_test": args.limit_test,
                    "max_chunks": args.max_chunks,
                    "aggregation": args.aggregation,
                    "icd_hierarchy_path": args.icd_hierarchy_path,
                    "hierarchy_mode": args.hierarchy_mode,
                    "hierarchy_parent_weight": args.hierarchy_parent_weight,
                    "hierarchy_chapter_weight": args.hierarchy_chapter_weight,
                    "dataset_format": args.dataset_format,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
            handle.write("\n")

        encoder = build_encoder(spec, args)
        try:
            index, metadata = build_or_load_index(
                model_dir=model_dir,
                encoder=encoder,
                chunk_texts=chunk_texts,
                chunk_metadata=chunk_metadata,
                rebuild=args.rebuild,
            )
            if index.ntotal != len(metadata):
                raise RuntimeError(
                    f"Index size ({index.ntotal}) and metadata size ({len(metadata)}) mismatch."
                )

            results, summary, errors = evaluate_model(
                encoder=encoder,
                index=index,
                metadata=metadata,
                test_files=test_files,
                retrieve_k=args.retrieve_k,
                predict_k=args.predict_k,
                recall_k=args.recall_k,
                aggregation=args.aggregation,
                chunk_texts=chunk_texts if (args.rerank or ce_model or args.llm) else None,
                store_chunks_for_rerank=args.rerank or bool(args.llm),
                cross_encoder=ce_model,
                hierarchy=hierarchy,
                hierarchy_mode=args.hierarchy_mode,
                hierarchy_parent_weight=args.hierarchy_parent_weight,
                hierarchy_chapter_weight=args.hierarchy_chapter_weight,
                dataset_format=args.dataset_format,
            )

            if args.rerank:
                print(f"\nReranking with {args.rerank_model}...")
                results, reranked_strict, reranked_lenient = rerank_results(
                    results=results,
                    ollama_model=args.rerank_model,
                    ollama_base_url=args.rerank_ollama_base_url,
                    max_chunks=args.rerank_max_chunks,
                    max_chars_per_chunk=args.rerank_max_chars,
                    timeout_s=args.rerank_timeout,
                )
                summary["reranked_strict_accuracy_at_1_percent"] = reranked_strict
                summary["reranked_lenient_accuracy_at_1_percent"] = reranked_lenient
                summary["rerank_model"] = args.rerank_model
                print(f"Reranked strict accuracy: {reranked_strict}%  (was {summary['strict_accuracy_at_1_percent']}%)")

            if ce_model:
                summary["cross_encoder"] = args.cross_encoder

            if args.llm:
                # Free encoder and cross-encoder from VRAM before loading LLM
                print("\nFreeing encoder + cross-encoder VRAM for LLM...")
                encoder.close()
                if ce_model is not None:
                    try:
                        ce_model.model.cpu()
                    except Exception:
                        pass
                    del ce_model
                    ce_model = None
                del index
                import torch as _torch
                _torch.cuda.synchronize()
                _torch.cuda.empty_cache()
                gc.collect()

                results, llm_strict, llm_lenient = llm_generate_predictions(
                    results=results,
                    llm_model_name=args.llm,
                    device=args.device,
                    max_chunks=args.llm_max_chunks,
                    max_chars=args.llm_max_chars,
                )
                summary["llm_model"] = args.llm
                summary["llm_strict_accuracy_at_1_percent"] = llm_strict
                summary["llm_lenient_accuracy_at_1_percent"] = llm_lenient

            summary["model_spec"] = spec.raw
            summary["model_slug"] = model_slug
            summary["index_path"] = str(model_dir / "index.faiss")
            summary["meta_path"] = str(model_dir / "index_meta.jsonl")

            results_path = model_dir / "eval_results.jsonl"
            summary_path = model_dir / "eval_summary.json"
            errors_path = model_dir / "eval_results.errors.jsonl"

            # Strip internal rerank fields before writing to disk.
            clean_results = [
                {k: v for k, v in r.items() if not k.startswith("_")}
                for r in results
            ]
            write_jsonl(results_path, clean_results)
            with summary_path.open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, ensure_ascii=False, indent=2)
                handle.write("\n")

            if errors:
                write_jsonl(errors_path, errors)
                summary["errors_file"] = str(errors_path)
            elif errors_path.exists():
                errors_path.unlink()

            print(json.dumps(summary, ensure_ascii=False, indent=2))
            leaderboard.append(summary)
        finally:
            if hasattr(encoder, 'model'):
                encoder.close()
            gc.collect()

    # Sort by strict_accuracy_at_1 (matches official grader), then recall, then MRR.
    leaderboard = sorted(
        leaderboard,
        key=lambda x: (
            -float(x.get("strict_accuracy_at_1_percent", 0.0)),
            -float(x.get(f"recall_at_{args.recall_k}_percent", 0.0)),
            -float(x.get("mrr", 0.0)),
        ),
    )

    output_root.mkdir(parents=True, exist_ok=True)
    leaderboard_json = output_root / "leaderboard.json"
    leaderboard_csv = output_root / "leaderboard.csv"

    with leaderboard_json.open("w", encoding="utf-8") as handle:
        json.dump(leaderboard, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    fieldnames = [
        "model_spec",
        "strict_accuracy_at_1_percent",
        "lenient_accuracy_at_1_percent",
        f"recall_at_{args.recall_k}_percent",
        "mrr",
        f"ndcg_at_{args.predict_k}",
        "hierarchical_accuracy_at_1_percent",
        "hierarchical_mrr",
        "avg_icd_distance_at_1",
        "latency_avg_s",
        "cases_scored",
        "cases_failed",
        "cases_with_empty_query",
        "model_slug",
    ]
    if args.rerank:
        fieldnames.insert(3, "reranked_strict_accuracy_at_1_percent")
        fieldnames.insert(4, "rerank_model")
    with leaderboard_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in leaderboard:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    print("\nGlobal leaderboard saved:")
    print(f"- {leaderboard_json}")
    print(f"- {leaderboard_csv}")


if __name__ == "__main__":
    main()
