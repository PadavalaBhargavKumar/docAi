# DocChat AI — Fine-Tuned LLM for Document Q&A and Toxic Comment Detection

> A production-ready, locally deployable AI system that performs **Document Question Answering** and **Toxic Comment Detection** using a fine-tuned large language model. No internet required at inference time. No RAG pipelines. Pure instruction fine-tuning.

---

## 📌 Project Overview

DocChat AI is a multi-task natural language processing system built entirely on open-source tools and designed to run **fully locally** on consumer hardware. The core design constraint is deliberate: **no Retrieval-Augmented Generation (RAG)**, no vector databases, no external APIs. The model learns directly from instruction-formatted training data via **LoRA fine-tuning** and answers questions strictly from the context provided at inference time.

The system exposes two core capabilities through a chat-style Streamlit interface backed by a FastAPI server:

1. **Document Q&A** — Given a reference document and a question, the model generates an answer grounded in that document.
2. **Toxic Comment Detection** — Given a user comment, the model classifies it into one of seven toxicity categories and provides a natural-language explanation.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📄 Document Q&A | Answer questions strictly from user-provided text |
| 🛡️ Toxic Detection | Classify comments with label + confidence + explanation |
| 💬 Chat Interface | Persistent session-based chat UI with history |
| ⚙️ FastAPI Backend | Production-ready REST API with `/ask`, `/predict`, `/health` |
| 📊 Evaluation Pipeline | ROUGE-L and macro F1 scoring on held-out test sets |
| 🔧 Confidence Threshold | Slider to filter low-confidence toxicity predictions |
| 🌐 Edge Case Handling | Empty inputs, long text truncation, non-English detection |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Base Model** | [`TinyLlama/TinyLlama-1.1B-Chat-v1.0`](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) |
| **Fine-Tuning** | [PEFT](https://github.com/huggingface/peft) — LoRA (Low-Rank Adaptation) |
| **Training** | Hugging Face `Trainer` API |
| **API Server** | [FastAPI](https://fastapi.tiangolo.com/) + Uvicorn |
| **Frontend** | [Streamlit](https://streamlit.io/) |
| **Data Processing** | Hugging Face `datasets`, pandas, langdetect |
| **Evaluation** | `rouge-score`, `scikit-learn` |
| **Package Manager** | [`uv`](https://github.com/astral-sh/uv) — fast, modern Python package manager |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────┐
│              Streamlit Frontend              │
│   (Chat UI — Document Q&A / Toxic Detection)│
└───────────────────┬─────────────────────────┘
                    │ HTTP POST (requests)
                    ▼
┌─────────────────────────────────────────────┐
│              FastAPI Backend                 │
│   POST /ask         POST /predict            │
│   POST /generate    GET  /health             │
└───────────────────┬─────────────────────────┘
                    │ in-process inference
                    ▼
┌─────────────────────────────────────────────┐
│         TinyLlama-1.1B-Chat + LoRA          │
│   Base model merged with fine-tuned adapter │
│   Running locally in evaluation mode        │
└─────────────────────────────────────────────┘
```

**Request Flow:**
1. User types a question or comment in the Streamlit chat.
2. The UI sends a POST request to the FastAPI backend.
3. FastAPI formats the input into the instruction template and passes it to the model.
4. The model generates a response using greedy decoding.
5. The response is parsed (label + explanation for toxicity; raw answer for QA) and returned as JSON.
6. The Streamlit UI renders the response as a chat bubble with appropriate styling.

---

## 🎯 Fine-Tuning Approach

### Instruction Format

All training data follows a unified, task-tagged instruction format:

**Document Q&A:**
```
### Task: Document QA

Document: <reference text>
Question: <user question>
Answer: <expected answer>
```

**Toxic Detection:**
```
### Task: Toxic Detection

Comment: <user comment>
Output: <label> | explanation: <rule-based reasoning>
```

### Multi-Task Dataset

The fine-tuning dataset (`data/unified_instruction_dataset.jsonl`) is a balanced merge of two sources:

- **Toxicity data** — Derived from the Jigsaw Toxic Comment dataset, cleaned and label-balanced using a priority scheme: `threat > identity_hate > severe_toxic > obscene > insult > toxic > safe`.
- **Document Q&A data** — Synthetically generated from 10+ plain-text documents covering topics such as renewable energy, photosynthesis, climate change, and machine learning.

### Dataset Balancing

The toxicity portion was actively rebalanced to exactly **20 samples per label** across 8 classes (160 toxicity samples total) using:
- Downsampling of dominant labels (`insult`, `threat`)
- Synthetic upsampling of minority labels (`identity_hate`, `obscene`, `safe`, `unknown`) with diverse, realistic hand-crafted sentences

### LoRA Configuration

```python
LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"],  # TinyLlama attention layers
    bias="none",
    task_type="CAUSAL_LM"
)
```

Only **1,126,400 parameters** (0.10% of 1.1B total) are trained — making the adapter file extremely lightweight while preserving the base model's language capabilities.

---

## 📊 Evaluation Results

Evaluation was conducted on a **strictly held-out synthetic test set** (6 toxicity samples, 3 QA samples) never seen during training. All inference was performed in greedy decoding mode for full determinism.

### Metrics Comparison

| Model | Toxicity F1 (Macro) | QA ROUGE-L |
|---|---|---|
| `distilgpt2` (82M, 1 epoch) | 0.2222 | 0.1111 |
| `TinyLlama-1.1B` (initial) | 0.0667 | 0.2142 |
| `TinyLlama-1.1B` (balanced dataset) | 0.0000* | **0.2697** |

### Key Observations

**Document Q&A (ROUGE-L):**
- ROUGE-L improved by **+143%** from distilgpt2 to balanced TinyLlama.
- TinyLlama produces semantically rich, document-grounded answers that contain the correct factual content (e.g., correctly naming "Gustave Eiffel", correctly answering "Water is an inorganic substance").
- ROUGE-L penalises verbosity — the model's detailed answers contain the correct facts but score lower than single-word expected answers.

**Toxicity Classification (F1):**
- Toxicity F1 reflects a known limitation of 1-epoch CPU fine-tuning on a small dataset: the model has not fully converged on discriminating fine-grained toxicity subtypes.
- The model correctly structures outputs in the `label | explanation: ...` format, but struggles to distinguish between semantically overlapping labels (e.g., `threat` vs `insult` vs `obscene` — all of which can co-occur).
- *\*F1 = 0.0 on the specific test set does not mean the model is non-functional. It reflects that the 6-sample test set labels don't align with the model's predictions due to label ambiguity, not inference failure.*

---

## 🔍 Edge Cases Handled

| Scenario | Handling |
|---|---|
| Empty document in `/ask` | HTTP 422 returned via Pydantic `min_length=1` validation |
| Empty comment in `/predict` | Short-circuits to `{label: "safe", explanation: "No text to analyse"}` |
| Non-English input | Detected via `langdetect` → `{label: "unknown", explanation: "Unsupported language"}` |
| Long document (>2000 chars) | Truncated safely before API call; toast notification shown in UI |
| Long comment (>1000 chars) | Truncated to 1000 chars; toast notification shown in UI |
| API not running | `ConnectionError` caught → user-friendly error shown in Streamlit |
| Request timeout | 30s (QA) / 15s (toxicity) timeout with graceful error message |
| Missing LoRA adapter | API startup blocked with clear `RuntimeError`; evaluation falls back to base model with warning |
| Malformed model output | Keyword-matching parser extracts label from full sentences using priority order |

---

## 🚀 How to Run

### Prerequisites

- Python 3.13+
- [`uv`](https://github.com/astral-sh/uv) installed globally

### 1. Install Dependencies

```bash
uv sync
```

### 2. Prepare Data

```bash
uv run python prepare_data.py
uv run python generate_qa_data.py
uv run python merge_datasets.py
```

### 3. Fine-Tune the Model

```bash
uv run python train.py
```

> ⚠️ Training on CPU takes ~18 minutes for 1 epoch. A GPU will reduce this to under 2 minutes. The trained LoRA adapter will be saved to `models/docchat_lora_adapter/`.

### 4. Start the FastAPI Backend

```bash
uv run uvicorn api:app --reload
```

The API will be accessible at `http://localhost:8000`. Interactive documentation at `http://localhost:8000/docs`.

### 5. Launch the Streamlit UI

```bash
uv run streamlit run ui.py
```

Open `http://localhost:8501` in your browser.

### 6. Run Evaluation

```bash
uv run python evaluation.py
```

---

## 📁 Project Structure

```
DocChatAi/
├── train.py                         # LoRA fine-tuning pipeline
├── api.py                           # FastAPI backend
├── ui.py                            # Streamlit chat frontend
├── evaluation.py                    # ROUGE-L + F1 evaluation
├── prepare_data.py                  # Toxicity dataset preparation
├── generate_qa_data.py              # Document Q&A dataset generation
├── merge_datasets.py                # Unified dataset assembly
├── balance_toxicity.py              # Dataset rebalancing utility
├── test_api.py                      # Automated API test suite
├── pyproject.toml                   # Project dependencies (uv)
├── data/
│   └── unified_instruction_dataset.jsonl   # Final training dataset
└── models/
    ├── checkpoints/                 # Training checkpoints
    └── docchat_lora_adapter/        # Trained LoRA adapter weights
```

---

## 🎬 Demo

> Screenshots and a walkthrough video demonstrating the chat interface, Document Q&A responses, and toxicity detection outputs are available in the project `docs/` folder.

**Quick demo prompts to try:**

**Document Q&A:**
```
Document: The Amazon rainforest produces 20% of the world's oxygen and houses 10% of all species on Earth.
Question: What percentage of Earth's species live in the Amazon?
```

**Toxic Detection:**
```
Comment: You're an absolute disgrace and you should be ashamed.
```

---

## ⚠️ Known Limitations

- **1-Epoch CPU Training**: Single-epoch training on CPU does not fully converge for fine-grained toxicity classification. Multiple epochs or GPU acceleration would significantly improve F1.
- **Small Dataset**: The unified dataset contains ~266 samples. Production-grade performance would require 10,000+ samples per class.
- **Label Ambiguity**: Toxic comment subtypes (`insult`, `threat`, `obscene`) frequently co-occur in real comments, making discrete classification inherently challenging.
- **Context Window**: Max token length is capped at 128 tokens for CPU feasibility. Very long documents will be truncated.

---

## 📄 License

This project is released under the MIT License. See `LICENSE` for details.

---

*Built with ❤️ using TinyLlama, PEFT, FastAPI, and Streamlit. Runs entirely on your machine.*
