# MARCH (Multi-hop Ambiguity Reasoning CHain)

**Evaluating the Intersection of Ambiguity Interpretation and Multi-hop Inference**

> Jeonghyun Park\*, Ingeol Baek\*, Seunghyun Yoon, Haeun Jang, Aparna Garimella, Akriti Jain, Nedim Lipka, Hwanhee Lee  
> Chung-Ang University &nbsp;·&nbsp; ![Adobe](https://img.shields.io/badge/Adobe-Research-FF0000?logo=adobe&logoColor=white)  
> (\*Equal contribution)

[![arXiv](https://img.shields.io/badge/arXiv-2509.22750-b31b1b.svg)](https://arxiv.org/abs/2509.22750)

> 🤝 This work is a collaboration between **Chung-Ang University** and **Adobe Research**.

---

## Overview

**MARCH** is a benchmark for evaluating the intersection of **ambiguity interpretation** and **multi-hop inference**. Real-world multi-hop questions are naturally linked with ambiguity — a single query can trigger multiple reasoning paths that require independent resolution. Since ambiguity can emerge at any hop, models must navigate layered uncertainty throughout the entire reasoning chain. Current LLMs tend to commit prematurely to a single interpretation, pruning alternative reasoning branches and producing incomplete answers.

MARCH contains **2,209 ambiguous multi-hop questions** derived from [MuSiQue](https://github.com/StonyBrookNLP/musique), curated via multi-LLM verification and validated by human annotation (Fleiss' κ up to 0.95). It covers three ambiguity types:

| Type | Definition | LLM Action | Typical Cues |
|---|---|---|---|
| **Semantic** | Homonyms/aliases or entity-name collisions | Interpret | Polysemy, acronyms, entity-name clashes |
| **Syntactic** | Multiple valid syntactic parses of the same query | Resolve | Pronouns, PP attachment, coordination, quantifier scope |
| **Constraint** | Over-specific query where a broader formulation better matches intent | Generalize | Comparatives/superlatives, vague heads, over-specified dates/versions |

Each example provides: ambiguity type, clarified questions per interpretation, supporting evidence passages, short answers per interpretation, and a synthesized long-form answer integrating all valid interpretations.

## Dataset Construction Pipeline Overview

![MARCH Pipeline](./figures/figure_march_pipeline.png)

*Figure: Four-stage MARCH construction pipeline. (1) Multi-LLM ambiguity detection and clarifying question generation; (2) Sub-question decomposition, Wikipedia retrieval, and re-ranking; (3) Short and long answer generation; (4) Multi-LLM + human filtering to produce the final high-quality benchmark.*

To establish a strong baseline, we also propose **CLARION** (CLarifying Ambiguity with a Reasoning and InstructiON), a two-stage agentic framework that explicitly decouples ambiguity planning from evidence-driven reasoning.

---

## Dataset Statistics

| Stage | Semantic | Syntactic | Constraint | Total |
|---|---|---|---|---|
| MuSiQue (Original) | 24,834 | 24,834 | 24,834 | — |
| After Detection & Clarification | 9,544 | 8,642 | 11,703 | 29,889 |
| After Answer Generation | 7,034 | 6,675 | 8,433 | 22,142 |
| Before Filtering | 1,651 | 1,239 | 1,440 | 4,330 |
| **After Filtering (Final)** | **734** | **739** | **736** | **2,209** |
| Avg. Hops | 2.44 | 2.95 | 2.11 | — |
| Avg. Question Length | 14.92 | 18.17 | 16.18 | — |

**Human Validation** (5 annotators, 60 sampled instances):

| Evaluation Protocol | Semantic | Syntactic | Constraint | Fleiss' κ |
|---|---|---|---|---|
| Question is type-ambiguous? | 94.0% | 94.0% | 92.0% | 0.92 |
| Clarifications resolve ambiguity? | 95.0% | 91.0% | 96.0% | 0.89 |
| Long answer matches short answers? | 97.0% | 97.0% | 98.0% | 0.95 |

---

## Repository Structure

```
multi_hop_ambiguity/
├── dataset/
│   └── MARCH.jsonl                       # MARCH benchmark dataset (2,209 examples)
├── download/
│   └── download.sh                       # Download raw MuSiQue data
├── figures/
│   └── figure_march_pipeline.png         # Pipeline overview figure
├── utils/
│   ├── config.py                         # API keys and global hyperparameters
│   ├── prompt.py                         # All LLM prompt templates
│   └── utils.py                          # JSON parsing, stopword filtering, entropy utils
├── general_ambiguity_detection.py        # Stage 1: Constraint ambiguity detection & clarification
├── semantic_ambiguity_detection.py       # Stage 1: Semantic ambiguity detection & clarification
├── syntactic_ambiguity_detection.py      # Stage 1: Syntactic ambiguity detection & clarification
├── dataset_generation.py                 # Stages 2–3: Document retrieval + answer generation
├── clarion.py                            # CLARION: two-stage agentic ambiguity resolution + RAG
├── run_rag.py                            # Baseline RAG: FAISS index build & retrieval
├── dataset_construction.sh               # End-to-end dataset construction pipeline
└── clarion.sh                            # Run CLARION on MARCH
```

---

## Requirements

```bash
pip install torch transformers sentence-transformers faiss-gpu requests tqdm aiohttp scikit-learn
```

For local model inference (CLARION with `--tr_or_api tr`):
```bash
pip install vllm
```

Set your OpenRouter API key in `utils/config.py`:
```python
CONFIG = {
    "OPENROUTER_KEY": "your_openrouter_api_key",
    ...
}
```

> OpenRouter is used to access GPT-4.1, Llama-4-Maverick, Qwen3-235B, and Claude Sonnet 4 via a unified API. Get a key at [openrouter.ai](https://openrouter.ai).

---

## Quick Start: Using the Provided Dataset

The MARCH benchmark is already provided at `dataset/MARCH.jsonl`. Each record has the following structure:

```json
{
  "qid": "3hop1__662283_507729_351187",
  "original_query": "What county is Make Him Look Good's author's birthplace located in?",
  "models": {
    "openai/gpt-4.1":              {"is_ambiguous": "Y", "categories": [7]},
    "qwen/qwen3-235b-a22b":        {"is_ambiguous": "Y", "categories": [5, 7]},
    "anthropic/claude-sonnet-4":    {"is_ambiguous": "Y", "categories": [7]},
    "meta-llama/llama-4-maverick":  {"is_ambiguous": "Y", "categories": [1, 7]}
  },
  "categories_union": [1, 5, 7],
  "clarified_queries": ["CQ1 ...", "CQ2 ..."],
  "supporting_docs": {
    "clarified_query_1": {
      "query": "...",
      "sub_queries": ["...", "..."],
      "documents": {"page_id": "passage text"}
    },
    "clarified_query_2": { "..." : "..." }
  }
}
```

Skip to [Running CLARION](#running-clarion) if you only want to evaluate on the existing benchmark.

---

## Dataset Construction Pipeline

> ⚠️ Reproducing the full pipeline requires access to OpenRouter (GPT-4.1, Llama-4-Maverick, Qwen3-235B, Claude Sonnet 4) and significant API budget. The final dataset is already provided at `dataset/MARCH.jsonl`.

### Step 0 — Download MuSiQue

```bash
bash download/download.sh
# Downloads musique_full_v1.0.zip and extracts to download/raw_data/musique/
```

### Step 1 — Ambiguity Detection & Clarification

Three scripts run independently for each ambiguity type. Each uses **4 LLMs in full-agreement**: a question is labeled ambiguous only if all four detectors agree.

```bash
python general_ambiguity_detection.py     # Constraint ambiguity
# Input:  download/raw_data/musique/musique_full_v1.0_train.jsonl
# Output: dataset/train_musique_general_clarified.jsonl

python semantic_ambiguity_detection.py    # Semantic ambiguity
# Output: dataset/train_musique_semantic_clarified.jsonl

python syntactic_ambiguity_detection.py   # Syntactic ambiguity
# Output: dataset/train_musique_syntactic_clarified.jsonl
```

Detection models (defined in each script):
```python
DETECT_MODELS = [
    "openai/gpt-4.1",
    "meta-llama/llama-4-maverick",
    "qwen/qwen3-235b-a22b",
    "anthropic/claude-sonnet-4",
]
CLARIFY_MODEL = "openai/gpt-4.1"
```

**Constraint ambiguity** uses three additional retrieval signals to detect over-specification:
- `total_hits`: result count for the literal query (low → over-specified)
- `KL_divergence`: top-k snippet distribution vs. background corpus (high → special tokens dominate)
- `relax_delta_ratio`: hit count fold-increase after dropping one numeric/date constraint (high → over-specification)

### Step 2–3 — Document Retrieval & Answer Generation

For each clarified question, sub-questions are decomposed with GPT-4.1 and used to retrieve supporting passages from English Wikipedia (up to 10 docs per sub-query). Documents are re-ranked with `Qwen3-Embedding-8B`, then short and long answers are generated with GPT-4.1.

```bash
python dataset_generation.py \
  --in dataset/train_musique_semantic_clarified.jsonl \
  --out dataset/train_semantic.jsonl

python dataset_generation.py \
  --in dataset/train_musique_syntactic_clarified.jsonl \
  --out dataset/train_syntactic.jsonl

python dataset_generation.py \
  --in dataset/train_general_ambiguity_clarified.jsonl \
  --out dataset/train_constraint.jsonl
```

Key hyperparameters in `utils/config.py`:

| Parameter | Default | Description |
|---|---|---|
| `TOP_K` | 50 | Top-k Wikipedia snippets per sub-query |
| `RELEVANCE_THRESHOLD` | 0.45 | Cosine similarity threshold for passage filtering |
| `PASSAGE_LENGTH` | 5 | Number of sentences per passage window |
| `SUBQUERY_MAX` | 6 | Max sub-questions per clarified question |

### Step 4 — Multi-LLM + Human Filtering

Instances are checked for full alignment (question ↔ clarified questions ↔ passages ↔ short answers ↔ long answer). GPT-4.1 is excluded from filtering to avoid self-confirmation bias; three models must unanimously approve:
- `llama-4-maverick`, `qwen3-235b-a22b`, `claude-sonnet-4`

Cases where two short answers collapse to the same string after shortening are also removed. This is integrated in the `dataset_generation.py` pipeline.

### Run the Full Pipeline at Once

```bash
bash dataset_construction.sh
```

---

## Building the FAISS Index (for RAG baselines)

Before running CLARION in FAISS mode or the NaiveRAG baseline, build the dense index:

```bash
python run_rag.py build-index \
  --data dataset/MARCH.jsonl \
  --index faiss/faiss.index \
  --meta faiss/faiss_meta.json \
  --embed_model Qwen/Qwen3-Embedding-8B
```

---

## Running CLARION

CLARION is a **two-stage agentic framework** that decouples planning from acting:

1. **Planning Agent** — detects ambiguity, classifies type (Semantic / Syntactic / Constraint), and generates clarified queries per interpretation
2. **Acting Agent** — executes a ReAct-style loop (Thought → Action → Observation) per interpretation: retrieves evidence, reasons, and synthesizes a final long-form answer covering all branches

### Using FAISS (recommended)

```bash
bash clarion.sh
```

Which runs:

```bash
python clarion.py \
  --web_or_faiss faiss \
  --sentence_transformer Qwen/Qwen3-Embedding-8B \
  --tr_or_api api \
  --model_id qwen/qwen3-235b-a22b-2507 \
  --n_search 5 \
  --faiss_index_path faiss/faiss.index \
  --faiss_documents_path faiss/faiss_meta.json
```

### Using Live Wikipedia Search

```bash
python clarion.py \
  --web_or_faiss web \
  --tr_or_api api \
  --model_id openai/gpt-4.1 \
  --n_search 5
```

### Key Arguments

| Argument | Options | Description |
|---|---|---|
| `--web_or_faiss` | `faiss` / `web` | Retrieval source: local FAISS index or live Wikipedia |
| `--tr_or_api` | `api` / `tr` | Inference: OpenRouter API or local vLLM |
| `--model_id` | e.g. `qwen/qwen3-235b-a22b-2507` | LLM for planning and answer generation |
| `--sentence_transformer` | e.g. `Qwen/Qwen3-Embedding-8B` | Embedding model for retrieval |
| `--n_search` | int (default: 5) | Documents to retrieve per sub-query |
| `--faiss_index_path` | path | Path to FAISS index (required for `--web_or_faiss faiss`) |
| `--faiss_documents_path` | path | Path to FAISS metadata JSON |

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| **STR-EM** | Strict Exact Match — % of gold short answers appearing in the generated long answer |
| **Disambig-F1** | Token-level F1 between extracted spans (per clarified question) and gold short answers |
| **LLM-as-a-Judge** | GPT-4.1 judge scoring 0–5 on Relevance, Faithfulness, Informativeness, Correctness |

---

## Main Results

| Model | Method | STR-EM | Disambig-F1 | Avg | LLM-Judge |
|---|---|---|---|---|---|
| Qwen3-235b | CLARION (Ours) | **38.73** | **28.38** | **33.56** | **3.474** |
| Qwen3-235b | NaiveRAG | 25.10 | 26.20 | 25.65 | 2.752 |
| Qwen3-235b | ReAct | 20.98 | 21.00 | 20.99 | 2.832 |
| Gemini-2.5 | CLARION (Ours) | **29.12** | **26.30** | **27.71** | **2.752** |
| DeepSeek-v3.1 | CLARION (Ours) | **31.47** | **27.03** | **29.25** | **3.042** |

---

## Configuration

Edit `utils/config.py` to adjust global settings:

```python
CONFIG = {
    "OPENROUTER_KEY":       "",       # Your OpenRouter API key
    "OPENROUTER_URL":       "https://openrouter.ai/api/v1/chat/completions",
    "WIKI_ENDPOINT":        "https://en.wikipedia.org/w/api.php",
    "TOP_K":                50,       # Top-k Wikipedia snippets
    "MAX_RELAX_CAND":       4,        # Max constraints to relax during retrieval
    "REQUEST_SLEEP":        0.3,      # Sleep between Wikipedia API calls (sec)
    "MAX_SRLIMIT":          20,       # Wikipedia anonymous search limit
    "MAX_RETRY":            4,        # Retry attempts on 429/timeout
    "RELEVANCE_THRESHOLD":  0.45,     # Cosine similarity threshold for passages
    "PASSAGE_LENGTH":       5,        # Sentences per passage window
    "SUBQUERY_MAX":         6,        # Max sub-queries per clarified question
}
```

---

## Notes

- GPU is strongly recommended for embedding (Qwen3-Embedding-8B). All scripts auto-detect CUDA.
- Wikipedia retrieval is rate-limited. `REQUEST_SLEEP` and `MAX_RETRY` control backoff behavior.
- For local inference with vLLM (`--tr_or_api tr`), ensure you have sufficient VRAM for the chosen model.
- The Acting Agent's ReAct loop is capped at **5 iterations** to prevent unbounded tool calls.
- The dataset file `dataset/MARCH.jsonl` (~16MB) is included in the repo. Consider [Git LFS](https://git-lfs.com/) for larger additions.

---

## Citation

```bibtex
@article{park2025march,
  title={MARCH: Evaluating the Intersection of Ambiguity Interpretation and Multi-hop Inference},
  author={Park, Jeonghyun and Baek, Ingeol and Yoon, Seunghyun and Jang, Haeun and
          Garimella, Aparna and Jain, Akriti and Lipka, Nedim and Lee, Hwanhee},
  journal={arXiv preprint arXiv:2509.22750},
  year={2025}
}
```
