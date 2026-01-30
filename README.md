# Gemma Scope 2 - Physics Reasoning & SAE Interpretability

Research project using **GemmaScope2 Sparse Autoencoders (SAEs)** to analyze how **LoRA fine-tuning** changes internal representations in Gemma 3 1B models for physics reasoning tasks on **Apple Silicon (MPS)**.

## Features

- **GemmaScope2 SAEs** - JumpReLU SAEs for mechanistic interpretability
- **LoRA Fine-tuning** - Physics reasoning training on instruction-tuned model
- **SAE Feature Comparison** - Measure representation changes (Δμ) from fine-tuning
- **Feature Interpretation** - Decoder weight analysis, logit lens, max-activating tokens
- **Quantum Domain Analysis** - Evaluate domain shift on quantum physics prompts
- **MPS Optimized** - Full pipeline runs on Apple Silicon

## Project Structure

```
gemma-scope-2/
├── notebooks/                          # Jupyter notebooks
│   ├── Tutorial_Gemma_Scope.ipynb      # GemmaScope2 SAE tutorial
│   ├── SAE_Evaluation.ipynb            # SAE comparison: IT Base vs IT Tuned
│   ├── Feature_Explorer.ipynb          # Interactive feature exploration
│   └── Feature_Explorer_quantum.ipynb  # Quantum domain feature analysis
│
├── scripts/                            # Python scripts
│   └── finetune_it_physics.py          # LoRA fine-tuning script
│
├── datasets/
│   ├── fine-tuning/                    # Training datasets
│   │   ├── physics_reasoning_100.csv   # 100 physics Q&A examples
│   │   └── physics_reasoning_200.csv   # Extended 200 examples
│   ├── evaluation/
│   │   └── quantum_evaluation_50.csv   # Quantum physics evaluation prompts
│   ├── DATASET_SCHEMA.md               # Dataset format documentation
│   └── DATASET_GENERATION_PROMPT.md    # Prompt for generating more data
│
├── models/                             # Fine-tuned LoRA adapters (gitignored)
│   ├── gemma-it-physics-lora/          # 100-example trained adapter
│   └── gemma-it-physics-lora-200/      # 200-example trained adapter
│
├── artifacts/                          # Generated outputs (gitignored)
│   └── sae_evaluation/                 # Evaluation reports & plots
│
├── pyproject.toml                      # Python dependencies (uv)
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

### 4. Evaluate SAE Features

```bash
jupyter lab notebooks/SAE_Evaluation.ipynb
```

Compares IT Base vs IT Tuned across layers [7, 13, 17, 22].

### 5. Explore Features Interactively

```bash
jupyter lab notebooks/Feature_Explorer_quantum.ipynb
```

## Key Results

### In-Domain (Physics Prompts)

| Layer | Mean |Δμ| | Features Changed | Cosine Similarity |
|-------|---------|------------------|-------------------|
| 7     | 0.006   | 89               | 0.994             |
| 13    | 0.046   | 241              | 0.985             |
| 17    | 0.195   | 408              | 0.985             |
| 22    | 0.107   | 127              | 0.984             |

### Domain Shift (Quantum Prompts)

| Layer | Mean |Δμ| | Cosine Similarity | Interpretation |
|-------|---------|-------------------|----------------|
| 17    | 0.28    | 0.912             | Moderate shift |
| **22**| **0.35**| **0.836**         | **Largest divergence** |

**Key Finding**: Layer 22 shows 0.836 cosine similarity on quantum prompts — significant representation change in later layers for out-of-domain concepts.

### Top Changed Features (Layer 22, Quantum)

| Feature | Δμ | Interpretation |
|---------|-----|----------------|
| 890     | +244 | Question patterns, scientific inquiry |
| 2303    | -362 | Generic patterns (suppressed) |
| 193     | +232 | Physics terminology |
| 223     | -319 | General language patterns |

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

## Feature Interpretation Methods

The notebooks include several methods for interpreting SAE features without Neuronpedia:

1. **Decoder Weight Analysis** - Find tokens most similar to feature's decoder direction
2. **Logit Lens** - See what tokens a feature promotes in output
3. **Max-Activating Tokens** - Find tokens that trigger the feature most strongly
4. **Delta Heatmaps** - Visualize activation differences between models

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

## Dependencies

- Python 3.12+
- PyTorch 2.10+ (MPS support)
- Transformers 4.57+
- PEFT 0.18+
- Plotly (visualizations)
- Pandas, NumPy

## References

- [Gemma Scope 2 Blog](https://deepmind.google/blog/gemma-scope-2/)
- [Gemma Scope 2 IT SAEs](https://huggingface.co/google/gemma-scope-2-1b-it)
- [Gemma Scope 2 PT SAEs](https://huggingface.co/google/gemma-scope-2-1b-pt)
- [Neuronpedia Demo](https://neuronpedia.org/gemma-scope-2)
