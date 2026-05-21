# Medical RAG for ICD-10 Code Assignment

Advanced Retrieval-Augmented Generation (RAG) pipeline for assigning ICD-10 codes from Russian-language Kazakhstani clinical protocols. The project was built for CSCI 447 and focuses on dense retrieval, domain fine-tuning, code-level chunking, and reranking for medical diagnosis/code selection.

## Overview

The system receives a synthetic patient query containing symptoms, anamnesis, and objective findings, retrieves relevant clinical-protocol passages, and predicts the most likely ICD-10 code.

The core challenge is not only retrieving the correct protocol, but selecting the exact ICD-10 sub-code from protocols that often contain many candidate codes. The best pipeline uses:

- sentence-aware and section-aware preprocessing of clinical protocols;
- optional ICD-specific anchor chunks;
- dense retrieval with FAISS;
- multilingual embedding models such as `BAAI/bge-m3`, `intfloat/multilingual-e5-large`, and Ollama `embeddinggemma`;
- held-out fine-tuning with `MultipleNegativesRankingLoss`;
- cross-encoder reranking with `BAAI/bge-reranker-v2-m3`;
- optional ICD hierarchy-aware scoring and near-miss evaluation;
- an English MIMIC-IV-Note preparation path for transfer evaluation;
- optional generative LLM selection for comparison.

## Repository Structure

```text
.
├── advancedRAG/
│   ├── preprocess.py                 # Cleans protocol text and creates retrieval chunks
│   ├── icd_hierarchy.py              # ICD-10-CM hierarchy utilities and near-miss scoring
│   ├── prepare_mimic4_dataset.py     # Converts MIMIC-IV-Note + diagnoses into eval JSON
│   ├── sweep_embeddings.py           # Builds FAISS indexes, evaluates retrievers, rerankers, and LLM generation
│   ├── finetune_sbert.py             # Fine-tunes SentenceTransformer models with a held-out split
│   ├── colab_01_sweep_finetune.ipynb # Colab workflow for chunking, sweeps, and fine-tuning
│   ├── colab_02_rerank.ipynb         # Colab workflow for cross-encoder reranking
│   └── colab_03_llm_generate (1).ipynb # Colab workflow for retrieval + reranking + LLM generation
├── data/                             # Local data directory, ignored by git
├── report.tex                        # Project report source
├── README.md
├── requirements.txt
└── .gitignore
```

The `data/` directory is intentionally ignored because it contains large corpora, generated chunks, FAISS indexes, model outputs, and evaluation artifacts.

## Data Format

The preprocessing script expects a JSONL corpus at:

```text
data/corpus/protocols_corpus.jsonl
```

Each line should contain fields similar to:

```json
{
  "protocol_id": "p_be66a7da90",
  "source_file": "protocol.pdf",
  "title": "Одобрен",
  "icd_codes": ["E78.0", "E78.1"],
  "text": "Full extracted clinical protocol text..."
}
```

Evaluation cases are expected as JSON files under:

```text
data/test_set/
```

Each test case should include a patient `query`, ground-truth `gt`, `protocol_id`, and a list of valid `icd_codes`.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU runs, install the PyTorch build that matches your CUDA environment before installing the rest of the requirements.

## Preprocessing

Create sentence-aware chunks from the protocol corpus:

```bash
python advancedRAG/preprocess.py \
  --input data/corpus/protocols_corpus.jsonl \
  --output data/chunks.jsonl \
  --max_words 300 \
  --overlap_sents 2
```

Create section-aware chunks plus ICD anchor chunks:

```bash
python advancedRAG/preprocess.py \
  --input data/corpus/protocols_corpus.jsonl \
  --output data/chunks_anchored.jsonl \
  --section_aware \
  --anchor_chunks
```

Anchor chunks are synthetic code-specific passages, one per ICD code per protocol, designed to make retrieval more code-aware.

## Embedding Sweep and Evaluation

Evaluate one or more embedding models:

```bash
python advancedRAG/sweep_embeddings.py \
  --models hf:BAAI/bge-m3 hf:intfloat/multilingual-e5-large \
  --chunks_path data/chunks_anchored.jsonl \
  --test_dir data/test_set \
  --output_root data/model_sweep \
  --retrieve_k 100 \
  --predict_k 10 \
  --recall_k 3 \
  --aggregation protocol_level \
  --device cuda \
  --batch_size 8 \
  --rebuild
```

Use Ollama embeddings:

```bash
ollama pull embeddinggemma

python advancedRAG/sweep_embeddings.py \
  --models ollama:embeddinggemma \
  --chunks_path data/chunks.jsonl \
  --test_dir data/test_set \
  --output_root data/model_sweep \
  --aggregation protocol_level
```

## Fine-Tuning

Fine-tune `BAAI/bge-m3` while reserving a held-out evaluation split:

```bash
python advancedRAG/finetune_sbert.py \
  --base_model BAAI/bge-m3 \
  --chunks_path data/chunks_anchored.jsonl \
  --test_dir data/test_set \
  --output_dir data/finetuned/bge-m3-medical-v2 \
  --holdout_ratio 0.2 \
  --epochs 3 \
  --batch_size 8 \
  --device cuda
```

The script writes `finetune_split.json`, including the held-out files that should be used for clean evaluation.

## Cross-Encoder Reranking

Run dense retrieval followed by cross-encoder reranking:

```bash
python advancedRAG/sweep_embeddings.py \
  --models hf:data/finetuned/bge-m3-medical-v2 \
  --chunks_path data/chunks_anchored.jsonl \
  --test_dir data/held_out_test \
  --output_root data/model_sweep_reranked \
  --retrieve_k 100 \
  --predict_k 10 \
  --recall_k 3 \
  --aggregation protocol_level \
  --device cuda \
  --batch_size 8 \
  --cross_encoder BAAI/bge-reranker-v2-m3 \
  --rebuild
```

## ICD Hierarchy-Aware Evaluation

The evaluator can use the ICD-10-CM tree structure to identify clinically close errors. Exact Strict Acc@1 remains the primary metric, but hierarchy mode also reports partial-credit and distance metrics:

- `hierarchical_accuracy_at_1_percent`: top prediction is exact, same category, or same chapter;
- `hierarchical_mrr`: reciprocal rank weighted by hierarchical relevance;
- `avg_icd_distance_at_1`: `0` exact, `1` same category, `2` same chapter, `3` unrelated;
- `near_miss_same_parent_percent` and `near_miss_same_chapter_percent`.

Run metrics-only mode:

```bash
python advancedRAG/sweep_embeddings.py \
  --models hf:data/finetuned/bge-m3-medical-v2 \
  --chunks_path data/chunks_anchored.jsonl \
  --test_dir data/held_out_test \
  --output_root data/model_sweep_hierarchy_metrics \
  --retrieve_k 100 \
  --predict_k 10 \
  --aggregation protocol_level \
  --hierarchy_mode metrics
```

Run hierarchy-aware score smoothing:

```bash
python advancedRAG/sweep_embeddings.py \
  --models hf:data/finetuned/bge-m3-medical-v2 \
  --chunks_path data/chunks_anchored.jsonl \
  --test_dir data/held_out_test \
  --output_root data/model_sweep_hierarchy_boost \
  --retrieve_k 100 \
  --predict_k 10 \
  --aggregation protocol_level \
  --hierarchy_mode boost \
  --hierarchy_parent_weight 0.35 \
  --hierarchy_chapter_weight 0.10
```

If `--icd_hierarchy_path` points to a CDC/CMS ICD-10-CM code-description file, the evaluator loads descriptions from it. Otherwise it builds a lightweight hierarchy from the codes present in the corpus and test set.

## English MIMIC-IV Evaluation Path

Official MIMIC-IV data cannot be redistributed. After completing PhysioNet credentialing, place the source files under `data/` and generate compatible evaluation JSON:

```bash
python advancedRAG/prepare_mimic4_dataset.py \
  --discharge_path data/mimic-iv-note/discharge.csv.gz \
  --diagnoses_path data/mimiciv/hosp/diagnoses_icd.csv.gz \
  --descriptions_path data/mimiciv/hosp/d_icd_diagnoses.csv.gz \
  --output_dir data/mimic4_eval_primary \
  --mode primary \
  --limit 50
```

For multi-label evaluation:

```bash
python advancedRAG/prepare_mimic4_dataset.py \
  --discharge_path data/mimic-iv-note/discharge.csv.gz \
  --diagnoses_path data/mimiciv/hosp/diagnoses_icd.csv.gz \
  --descriptions_path data/mimiciv/hosp/d_icd_diagnoses.csv.gz \
  --output_dir data/mimic4_eval_multilabel \
  --mode multilabel
```

Then evaluate with:

```bash
python advancedRAG/sweep_embeddings.py \
  --models hf:BAAI/bge-m3 \
  --chunks_path data/chunks_anchored.jsonl \
  --test_dir data/mimic4_eval_primary \
  --dataset_format mimic4_primary \
  --hierarchy_mode metrics
```

## Metrics

The evaluation script reports:

- `strict_accuracy_at_1_percent`: top prediction exactly matches the ground-truth ICD-10 code;
- `lenient_accuracy_at_1_percent`: top prediction is any valid code for the protocol;
- `recall_at_k_percent`: a valid code appears in the top-k predictions;
- `mrr`: mean reciprocal rank of the ground-truth code;
- `ndcg_at_k`: NDCG with the ground-truth code as the relevant item.

Strict Acc@1 is the primary metric because it matches exact ICD-10 code assignment.

For MIMIC-IV multi-label mode, any assigned ICD-10 diagnosis code is treated as relevant for top-1 and rank metrics. For primary mode, only the `seq_num == 1` ICD-10 diagnosis is treated as the exact target.

## Novelty and SoTA Positioning

This project should not claim absolute state of the art against dedicated supervised automated coding models such as PLM-ICD, XR-LAT, or ICDXML unless evaluated on the same benchmark split. The defensible novelty is narrower:

- hierarchy-aware, multilingual RAG for ICD-10 code disambiguation;
- Russian/Kazakhstani clinical protocol retrieval combined with English MIMIC-IV transfer evaluation;
- ICD anchor chunks plus code-aware and hierarchy-aware reranking;
- interpretable near-miss analysis showing whether wrong predictions stay within the same ICD family.

Useful references: [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/), [MIMIC-IV](https://physionet.org/content/mimiciv/), [MIMIC-IV-ICD](https://arxiv.org/abs/2304.13998), [ICDXML](https://www.nature.com/articles/s41598-024-69214-9), and [CDC ICD-10-CM files](https://www.cdc.gov/nchs/icd/icd-10-cm/files.html).

## Reported Results

From the project report and local evaluation artifacts:

| Configuration | Cases | Strict Acc@1 | Lenient Acc@1 | Recall@3 | MRR | NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `embeddinggemma` + code-level aggregation | 221 | 1.81% | 17.65% | 27.15% | - | - |
| `embeddinggemma` + protocol-level aggregation | 221 | 3.17% | 30.32% | 39.37% | - | - |
| BGE-M3 fine-tuned v2 | 44 | 4.55% | 47.73% | 52.27% | 0.1113 | 0.1559 |
| BGE-M3 fine-tuned v2 + cross-encoder | 43 | 9.30% | 46.51% | 51.16% | 0.1862 | 0.2331 |
| BGE-M3 fine-tuned v2 + cross-encoder + Qwen2.5-7B | 43 | 7.14% | 38.10% | - | - | - |

The strongest result came from fine-tuned BGE-M3 plus `BAAI/bge-reranker-v2-m3`. Generative LLM selection was evaluated but reduced accuracy in this setup.

## Key Findings

- Code disambiguation is the main bottleneck: protocols are often retrieved, but the exact ICD-10 sub-code is hard to select.
- Section-aware chunking and ICD anchor chunks help make dense retrieval more code-specific.
- Cross-encoder reranking is the largest single improvement over dense retrieval alone.
- Hierarchy-aware metrics separate clinically close misses from unrelated errors.
- Fine-tuning must be evaluated on a held-out split; earlier leakage-prone setups can substantially overstate performance.
- A small/medium generative LLM with limited retrieved context can underperform a discriminative cross-encoder for this task.

## Notes

This repository does not include the full dataset, generated FAISS indexes, or model checkpoints. Place local data under `data/` and regenerate outputs using the commands above.

The system is an academic research prototype and is not intended for clinical use.
