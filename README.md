# Gemma Scope 2 - Physics Reasoning & SAE Interpretability

Research project using **GemmaScope2 Sparse Autoencoders (SAEs)** to analyze how **LoRA fine-tuning** changes internal representations in Gemma 3 1B models for physics reasoning tasks on **Apple Silicon (MPS)**.

## Features

- **GemmaScope2 SAEs** - JumpReLU SAEs for mechanistic interpretability
- **LoRA Fine-tuning** - Physics reasoning training on instruction-tuned model
- **Token Scope Analysis** - Compare `last_token` vs `user_span_mean` extraction methods
- **Multi-Metric Divergence** - Cosine similarity, L2 distance, KL/JS divergence, top-K overlap
- **SAE Feature Interpretation** - Logit lens, decoder weights, differential activation analysis
- **Radar Plot Visualizations** - Multi-dimensional comparison views
- **Comprehensive Reports** - Markdown + PDF reports with embedded plots
- **MPS Optimized** - Full pipeline runs on Apple Silicon

## Project Structure

```
gemma-scope-2/
├── notebooks/                              # Jupyter notebooks
│   ├── Model_Comparison_Analysis_v2.ipynb  # ★ Main comprehensive analysis
│   ├── Model_Comparison_Analysis.ipynb     # Original comparison notebook
│   ├── Tutorial_Gemma_Scope.ipynb          # GemmaScope2 SAE tutorial
│   ├── SAE_Evaluation.ipynb                # SAE comparison: IT Base vs IT Tuned
│   ├── Feature_Explorer.ipynb              # Interactive feature exploration
│   ├── Feature_Explorer_quantum.ipynb      # Quantum domain feature analysis
│   └── sae_feature_interpretation.py       # Feature interpretation utilities
│
├── reports/                                # Analysis reports
│   ├── Model_Comparison_Analysis_v2_Report.md   # Main findings report
│   └── SAE_Deep_Interpretation.md          # Human-readable SAE interpretation
│
├── scripts/                                # Python scripts
│   └── finetune_it_physics.py              # LoRA fine-tuning script
│
├── datasets/
│   ├── fine-tuning/                        # Training datasets
│   │   ├── physics_reasoning_100.csv       # 100 physics Q&A examples
│   │   └── physics_reasoning_200.csv       # Extended 200 examples
│   ├── evaluation/
│   │   └── quantum_evaluation_50.csv       # Quantum physics evaluation prompts
│   ├── DATASET_SCHEMA.md                   # Dataset format documentation
│   └── DATASET_GENERATION_PROMPT.md        # Prompt for generating more data
│
├── models/                                 # Fine-tuned LoRA adapters (gitignored)
│   └── gemma-it-physics-lora-200/          # 200-example trained adapter
│
├── artifacts/                              # Generated outputs (gitignored)
│   └── model_comparison_v2/run_*/          # Versioned analysis runs
│
├── pyproject.toml                          # Python dependencies (uv)
└── README.md
```

## Quick Start

### 1. Setup Environment

```bash
uv sync
```

### 2. Run Tutorial (Learn GemmaScope2)

```bash
jupyter lab notebooks/Tutorial_Gemma_Scope.ipynb
```

### 3. Fine-tune on Physics Reasoning

```bash
cd scripts
uv run python finetune_it_physics.py \
  --dataset ../datasets/fine-tuning/physics_reasoning_100.csv \
  --output ../models/gemma-it-physics-lora
```

### 4. Run Comprehensive Analysis (v2)

```bash
uv run jupyter nbconvert --execute --to notebook --inplace notebooks/Model_Comparison_Analysis_v2.ipynb
```

Generates:
- Perplexity analysis (full chat + user-only)
- Hidden state divergence across all layers
- Output distribution comparison (KL, JS, top-K overlap)
- SAE feature extraction and classification
- Subconcept analysis
- Radar plot visualizations
- Versioned artifacts in `artifacts/model_comparison_v2/run_*/`

### 5. Generate PDF Reports

```bash
pandoc reports/Model_Comparison_Analysis_v2_Report.md -o reports/Model_Comparison_Analysis_v2_Report.pdf --pdf-engine=xelatex
pandoc reports/SAE_Deep_Interpretation.md -o reports/SAE_Deep_Interpretation.pdf --pdf-engine=xelatex
```

### 6. Explore Features Interactively

```bash
jupyter lab notebooks/Feature_Explorer_quantum.ipynb
```

## Key Results (v2 Analysis)

### Perplexity Improvement

| Dataset | Mode | Base Model | Tuned Model | Improvement |
|---------|------|------------|-------------|-------------|
| Quantum | Full Chat | 152,072 | 23,574 | **6.4× better** |
| Quantum | User-Only | 2,443 | 1,147 | **2.1× better** |
| Baseline | User-Only | 381 | 204 | 1.9× better |

### Token Scope Impact

| Metric | Last Token | User Span Mean | Interpretation |
|--------|------------|----------------|----------------|
| Cosine Similarity | 0.69 | 0.998 | User span preserves understanding |
| Classification Accuracy | 97-100% | 55-86% | Last token is highly discriminative |
| JS Divergence | 0.42 | 0.02 | Generation position diverges most |

**Key Finding**: Token scope fundamentally changes what you measure:
- **User span**: How models *understand* input (high similarity)
- **Last token**: How models *prepare to generate* (high divergence)

### SAE Feature Changes (Layer 22)

| Feature Type | Change | Examples |
|--------------|--------|----------|
| **Physics vocabulary ↑** | +244 | particle, wavelength, atoms, equations |
| **Casual language ↓** | -268 | you, amazing, basically, incredible |
| **Formatting ↑** | +187 | mathematical notation, indentation |
| **L0 sparsity ↑** | +20% | More features active at generation |

## Fine-tuned Adapters

| Adapter | Training Data | Config |
|---------|---------------|--------|
| `models/gemma-it-physics-lora/` | 100 examples | r=16, alpha=32 |
| `models/gemma-it-physics-lora-200/` | 200 examples | r=16, alpha=32 |

### Load Fine-tuned Model

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM
import torch

DEVICE = "mps"  # or "cuda" or "cpu"
base = AutoModelForCausalLM.from_pretrained(
    "google/gemma-3-1b-it", 
    torch_dtype=torch.float32
)
model = PeftModel.from_pretrained(
    base, 
    "models/gemma-it-physics-lora-200"
).to(DEVICE)
```

## Analysis Methods

### Token Scope Extraction

| Scope | Description | Use Case |
|-------|-------------|----------|
| `last_token` | Final token position | Traditional, includes chat template effects |
| `last_user_token` | Last token of user content | Avoids assistant prefix |
| `user_span_mean` | Mean over user tokens | Stable representation of input understanding |
| `user_span_max` | Max over user tokens | Captures strongest activations |

### Divergence Metrics

- **Hidden States**: Cosine similarity, L2 distance, relative L2
- **Output Distribution**: KL divergence, JS divergence, top-K token overlap
- **Perplexity**: Full chat and user-only variants

### SAE Feature Interpretation

1. **Logit Lens** - Project decoder directions through unembedding to find associated tokens
2. **Differential Activation** - Compare mean activations between base and tuned models
3. **Classification** - Train logistic regression to distinguish model representations
4. **Subconcept Analysis** - Group prompts by physics topic and compare patterns

```python
# Example: Quick feature interpretation
quick_interpret(890)  # Shows decoder direction, logit lens, max activations
```

## Dataset Format

| Column | Description |
|--------|-------------|
| `id` | Unique identifier |
| `concept` | Physics concept (newton_motion, quantum_mechanics, etc.) |
| `subconcept` | Specific topic |
| `difficulty` | easy, medium, hard |
| `prompt` | Physics question |
| `response` | Detailed explanation (50-70 words) |

## Key Concepts

### Sparse Autoencoders (SAEs)
Decompose dense neural activations into sparse, interpretable features using JumpReLU activation with learned thresholds.

### Feature Shift (Δμ)
Difference in mean SAE feature activations between base and fine-tuned models. Large |Δμ| indicates features that changed due to training.

### Cosine Similarity
Per-example similarity between base and tuned feature vectors. High similarity (>0.95) suggests subtle changes; low (<0.8) suggests substantial representation changes.

## Reports

| Report | Description |
|--------|-------------|
| [Model_Comparison_Analysis_v2_Report.md](reports/Model_Comparison_Analysis_v2_Report.md) | Comprehensive analysis with radar plots |
| [SAE_Deep_Interpretation.md](reports/SAE_Deep_Interpretation.md) | Human-readable SAE feature interpretation |

## Dependencies

- Python 3.12+
- PyTorch 2.10+ (MPS support)
- Transformers 4.57+
- PEFT 0.18+
- Plotly + Kaleido (visualizations)
- Pandas, NumPy, Scikit-learn

Install all dependencies:
```bash
uv sync
```

## References

- [Gemma Scope 2 Blog](https://deepmind.google/blog/gemma-scope-2/)
- [Gemma Scope 2 IT SAEs](https://huggingface.co/google/gemma-scope-2-1b-it)
- [Gemma Scope 2 PT SAEs](https://huggingface.co/google/gemma-scope-2-1b-pt)
- [Neuronpedia Demo](https://neuronpedia.org/gemma-scope-2)
