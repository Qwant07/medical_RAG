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
- optional generative LLM selection for comparison.

## Repository Structure

```text
.
├── advancedRAG/
│   ├── preprocess.py                 # Cleans protocol text and creates retrieval chunks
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

## Metrics

The evaluation script reports:

- `strict_accuracy_at_1_percent`: top prediction exactly matches the ground-truth ICD-10 code;
- `lenient_accuracy_at_1_percent`: top prediction is any valid code for the protocol;
- `recall_at_k_percent`: a valid code appears in the top-k predictions;
- `mrr`: mean reciprocal rank of the ground-truth code;
- `ndcg_at_k`: NDCG with the ground-truth code as the relevant item.

Strict Acc@1 is the primary metric because it matches exact ICD-10 code assignment.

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
- Fine-tuning must be evaluated on a held-out split; earlier leakage-prone setups can substantially overstate performance.
- A small/medium generative LLM with limited retrieved context can underperform a discriminative cross-encoder for this task.

## Notes

This repository does not include the full dataset, generated FAISS indexes, or model checkpoints. Place local data under `data/` and regenerate outputs using the commands above.

The system is an academic research prototype and is not intended for clinical use.
