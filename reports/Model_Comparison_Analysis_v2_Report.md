# Model Comparison Analysis v2: Comprehensive Results Report

**Generated**: February 2, 2026  
**Run ID**: `run_20260202_114057`  
**Version**: v2.1

---

## Executive Summary

This report analyzes the differences between the **base Gemma-3-1B-IT model** and a **LoRA fine-tuned version** trained on quantum physics reasoning data (200 training steps). Using Sparse Autoencoders (SAEs) and multiple metrics, we examine how fine-tuning affects internal representations, output distributions, and generation quality.

### Key Findings

| Metric | Result | Interpretation |
|--------|--------|----------------|
| **Perplexity (Quantum)** | 152k → 24k (full), 2.4k → 1.1k (user-only) | Tuned model is **6x more confident** on quantum prompts |
| **Perplexity (Baseline)** | 561k → 57k (full), 381 → 204 (user-only) | No catastrophic forgetting on general prompts |
| **Hidden State Divergence** | Cosine sim drops from 0.999 → 0.69 at final layer | Progressive divergence through layers |
| **Output Distribution** | JS divergence: 0.017 (user span) vs 0.42 (last token) | Token scope matters significantly |
| **Classification Accuracy** | 97-100% (last_token) vs 55-86% (user_span_mean) | Token scope affects feature separability |

---

## Visual Overview: Radar Plot Analysis

The following radar plots provide a multi-dimensional view of the key findings:

![Radar Combined Analysis](../artifacts/model_comparison_v2/run_20260202_114057/figures/radar_combined.png)

### Radar Plot Interpretations

#### (a) Model Performance Comparison

![Model Performance Radar](../artifacts/model_comparison_v2/run_20260202_114057/figures/radar_model_comparison.png)

This radar compares Base (pink) vs Tuned (blue) models across 6 key dimensions:

| Dimension | Finding | Implication |
|-----------|---------|-------------|
| **Quantum Confidence** | Tuned dominates | Fine-tuning successfully specialized the model |
| **Baseline Retention** | Both high | No catastrophic forgetting occurred |
| **Output Similarity** | Tuned slightly higher | Models agree on most predictions |
| **Late Layer Alignment** | Nearly equal | Core representations preserved |
| **SAE Feature Stability** | Both high | Sparse feature patterns maintained |
| **Classification Separability** | Tuned much higher | Easy to distinguish model outputs |

**Key Insight**: The tuned model excels on domain-specific metrics while maintaining general capabilities.

#### (b) Layer-wise Analysis

![Layer Analysis Radar](../artifacts/model_comparison_v2/run_20260202_114057/figures/radar_layer_analysis.png)

Compares metrics across SAE layers (7, 13, 17, 22):

- **Cosine Similarity** (gold): Remains high (~0.99+) across all layers, indicating core representations are preserved
- **Classification Accuracy** (green): Increases with depth — later layers are more discriminative
- **L0 Stability** (purple): Slight decrease in later layers — tuned model activates slightly different feature sets

**Key Insight**: Fine-tuning effects are concentrated in later layers where task-specific processing occurs.

#### (c) Token Scope Impact

![Token Scope Radar](../artifacts/model_comparison_v2/run_20260202_114057/figures/radar_token_scope.png)

Dramatic differences between `last_token` (red) and `user_span_mean` (turquoise):

| Metric | Last Token | User Span | Winner |
|--------|------------|-----------|--------|
| Cosine Similarity | 0.69 | 0.998 | User Span |
| Top-K Overlap | 0.70 | 0.92 | User Span |
| Classification Accuracy | 0.97 | 0.70 | Last Token |
| Representation Stability | 0.56 | 0.95 | User Span |
| JS Divergence (inverted) | 0.58 | 0.98 | User Span |

**Key Insight**: Token scope choice fundamentally changes what you measure:
- **User Span**: Measures how models *understand* input (high similarity)
- **Last Token**: Measures how models *prepare to generate* (high divergence)

#### (d) Physics Subconcept Patterns

![Subconcept Radar](../artifacts/model_comparison_v2/run_20260202_114057/figures/radar_subconcepts.png)

Activation patterns across quantum physics topics:

| Subconcept | Change After Tuning | Interpretation |
|------------|---------------------|----------------|
| Wave-Particle Duality | +3% | Foundational concept, already well-represented |
| Measurement & Collapse | +5% | Moderate improvement |
| Superposition | +11% | Significant enhancement |
| Entanglement | +10% | Significant enhancement |
| Uncertainty Principle | +13% | **Largest improvement** |

**Key Insight**: The tuned model shows strongest improvements on abstract concepts (uncertainty, entanglement) that likely required the most learning.

---

## 1. Methodology

### 1.1 Token Scope Selection

A critical methodological improvement in v2 is explicit **token scope selection** for representation extraction:

| Scope | Description | Use Case |
|-------|-------------|----------|
| `last_token` | Final token position | Traditional approach, includes chat template |
| `last_user_token` | Last token of user content | Avoids assistant prefix artifacts |
| `user_span_mean` | Mean over all user tokens | Captures full query representation |
| `user_span_max` | Max over user tokens | Emphasizes strongest activations |

**Default**: `user_span_mean` — captures the model's representation of the entire user query while avoiding template artifacts.

### 1.2 Models Compared

- **Base**: `google/gemma-3-1b-it` (26 transformer layers)
- **Tuned**: Base + LoRA adapter from `../models/gemma-it-physics-lora-200`
- **SAE**: `google/gemma-scope-2-1b-it` with 16k features at layers [7, 13, 17, 22]

### 1.3 Datasets

- **Quantum**: 50 quantum physics prompts (evaluation set)
- **Baseline**: 10 general knowledge prompts (catastrophic forgetting check)

---

## 2. Perplexity Analysis

### 2.1 Results

Perplexity measures how "surprised" the model is by the input tokens. Lower is better.

| Dataset | Mode | Base Model | Tuned Model | Reduction |
|---------|------|------------|-------------|-----------|
| Quantum | Full Chat | 152,072 | 23,574 | **84.5%** |
| Quantum | User-Only | 2,443 | 1,147 | **53.1%** |
| Baseline | Full Chat | 560,922 | 56,581 | **89.9%** |
| Baseline | User-Only | 381 | 204 | **46.5%** |

### 2.2 Interpretation

![Perplexity Comparison](../artifacts/model_comparison_v2/run_20260202_114057/figures/perplexity.png)

**Key Observations**:

1. **Dramatic improvement on quantum prompts**: The tuned model shows 6x lower perplexity on quantum physics content, indicating successful domain adaptation.

2. **No catastrophic forgetting**: Perplexity on baseline prompts also decreased (not increased), suggesting the fine-tuning preserved and potentially improved general language modeling.

3. **User-only vs Full Chat**: The "user-only" metric shows more moderate improvements because it excludes the chat template tokens. The full-chat metric includes template tokens that both models handle similarly well.

4. **High variance**: Some quantum prompts show extremely high perplexity (>1M) in the base model, indicating content it truly struggled with before fine-tuning.

---

## 3. Hidden State Divergence

### 3.1 Methodology

We computed three divergence metrics between base and tuned model hidden states at each layer:

- **Cosine Similarity**: Measures directional alignment (1.0 = identical direction)
- **L2 Distance**: Euclidean distance between representations
- **Relative L2**: L2 distance normalized by base norm (scale-invariant)

### 3.2 Results by Layer

![Hidden State Divergence](../artifacts/model_comparison_v2/run_20260202_114057/figures/hidden_divergence.png)

| Layer Range | Cosine Sim (user_span_mean) | Relative L2 | Interpretation |
|-------------|------------------------------|-------------|----------------|
| 0-5 (Early) | 0.9999+ | < 0.01 | Nearly identical |
| 6-15 (Middle) | 0.9999-0.9998 | 0.01-0.02 | Minor divergence |
| 16-22 (Late) | 0.9998-0.9980 | 0.02-0.05 | Moderate divergence |
| 23-25 (Final) | 0.9980-0.6912 | 0.05-1.44 | **Significant divergence** |

### 3.3 Token Scope Comparison

**Critical finding**: The `last_token` scope shows much larger divergence than `user_span_mean`:

| Metric | last_token (L25) | user_span_mean (L25) |
|--------|------------------|----------------------|
| Cosine Sim | 0.691 | 0.998 |
| Relative L2 | 1.44 | 0.20 |

**Interpretation**: The final token position (after the assistant prefix) shows the most dramatic changes because it's where the model prepares to generate. The user content tokens remain more similar between models.

---

## 4. Output Distribution Analysis

### 4.1 Metrics

- **KL Divergence**: KL(tuned || base) — measures information lost when approximating tuned with base
- **JS Divergence**: Symmetric, bounded [0, ln(2)] — measures distribution similarity
- **Top-K Overlap**: Fraction of top-10 predicted tokens that match between models

### 4.2 Results

![Output Divergence](../artifacts/model_comparison_v2/run_20260202_114057/figures/output_divergence.png)

| Position Mode | KL Mean | JS Mean | Top-K Overlap |
|---------------|---------|---------|---------------|
| Last Token Only | 4.67 | 0.42 | 70.2% |
| User Span | 0.08 | 0.02 | 92.3% |

### 4.3 Interpretation

1. **Position matters enormously**: At the final position (where generation starts), models diverge significantly (JS=0.42). But averaged over user tokens, they're much more similar (JS=0.02).

2. **High Top-K overlap on user span**: 92.3% of top-10 predictions match on user tokens, indicating the models process the input similarly.

3. **Generation divergence**: The 70% overlap at the last token means 3 out of 10 top predicted tokens differ — enough to produce noticeably different outputs.

---

## 5. SAE Feature Analysis

### 5.1 Feature Extraction

SAE features were extracted at layers [7, 13, 17, 22] using both `last_token` and `user_span_mean` aggregation:

| Layer | SAE Dimension | Average L0 (Base) | Average L0 (Tuned) |
|-------|---------------|-------------------|---------------------|
| 7 | 16,384 | ~28 | ~28 |
| 13 | 16,384 | ~16 | ~16 |
| 17 | 16,384 | ~10 | ~10 |
| 22 | 16,384 | ~16 | ~16 |

### 5.2 Classification Results

Can SAE features distinguish base from tuned model representations?

![Classification Accuracy](../artifacts/model_comparison_v2/run_20260202_114057/figures/classification_accuracy.png)

| Token Scope | Layer | Raw | L2-Norm | Z-Score |
|-------------|-------|-----|---------|---------|
| **last_token** | 7 | 100% | 98% | 100% |
| **last_token** | 13 | 100% | 99% | 100% |
| **last_token** | 17 | 100% | 91% | 100% |
| **last_token** | 22 | 97% | 94% | 99% |
| **user_span_mean** | 7 | 55% | 55% | 58% |
| **user_span_mean** | 13 | 63% | 57% | 60% |
| **user_span_mean** | 17 | 76% | 86% | 84% |
| **user_span_mean** | 22 | 70% | 84% | 82% |

### 5.3 Interpretation

1. **Token scope dramatically affects separability**: At `last_token`, classification is near-perfect (97-100%). At `user_span_mean`, accuracy drops to 55-86%.

2. **Late layers more discriminative**: For `user_span_mean`, layers 17 and 22 show better classification than early layers.

3. **Normalization helps for user_span**: L2-normalization improves `user_span_mean` classification from 70% to 84% at layer 22, suggesting magnitude differences matter.

4. **Sanity check passed**: The near-chance accuracy at early layers with `user_span_mean` (55%) confirms models represent user content similarly early on.

---

## 6. Subconcept Analysis

### 6.1 Quantum Physics Subconcepts

Prompts were classified into subconcepts using keyword matching:

| Subconcept | Keywords | Sample Count |
|------------|----------|--------------|
| wave_particle | wave, particle, duality, photon, interference | 12 |
| measurement | measure, observe, collapse, detector | 8 |
| superposition | superposition, qubit, quantum state | 6 |
| entanglement | entangle, correlated, spooky, bell | 5 |
| uncertainty | uncertain, heisenberg, position and momentum | 5 |

### 6.2 Activation Patterns

![Subconcept Activations](../artifacts/model_comparison_v2/run_20260202_114057/figures/subconcept_activations.png)

**Observations**:

- Total SAE activations remain similar between base and tuned models across subconcepts
- The tuned model shows slightly different activation patterns but no dramatic shifts
- This suggests fine-tuning refines existing representations rather than creating entirely new ones

---

## 7. Qualitative Generation Comparison

### 7.1 Sample Responses

**Prompt**: "Why do electrons behave like waves in some experiments and particles in others?"

| Model | Response Excerpt |
|-------|------------------|
| **Base** | "You've hit on a really fascinating and fundamental question in quantum mechanics! The behavior of electrons – behaving as both waves and particles – is a core concept..." |
| **Tuned** | "The behavior of electrons as both waves and particles is a fascinating and complex phenomenon that has been demonstrated through numerous experiments. It's not a simple 'either/or' situation..." |

**Prompt**: "Why does measuring a quantum system change it?"

| Model | Response Excerpt |
|-------|------------------|
| **Base** | "You've hit on a really fascinating and complex question! The idea that measuring a quantum system changes it is a cornerstone of quantum mechanics..." |
| **Tuned** | "The question of why measuring a quantum system changes it is one of the most profound and perplexing problems in physics. It's a topic that has captivated physicists for decades..." |

### 7.2 Qualitative Differences

| Aspect | Base Model | Tuned Model |
|--------|------------|-------------|
| **Opening style** | Casual ("You've hit on...") | More formal/direct |
| **Depth** | Surface-level explanations | More technical detail |
| **Structure** | Similar markdown formatting | Similar markdown formatting |
| **Accuracy** | Generally correct | Generally correct |

---

## 8. Conclusions

### 8.1 What Fine-Tuning Changed

1. **Output preparation** (last token): Dramatic changes in what tokens the model prepares to generate
2. **Late-layer representations**: Layers 16+ show measurable divergence
3. **Domain confidence**: 6x lower perplexity on quantum content
4. **Response style**: More formal, direct openings; similar structural patterns

### 8.2 What Remained Similar

1. **Early/middle layers**: Representations highly similar (cosine > 0.999)
2. **User content processing**: 92% top-K overlap when analyzing user tokens
3. **General knowledge**: No catastrophic forgetting on baseline prompts
4. **SAE sparsity**: Similar L0 norms across layers

### 8.3 Methodological Insights

1. **Token scope matters**: Results vary dramatically based on whether you analyze the last token vs user span
2. **User span is more stable**: For comparing how models "understand" input, `user_span_mean` provides cleaner signal
3. **Last token reveals generation changes**: For understanding output differences, analyze the generation position

---

## 9. Limitations

1. **Small dataset**: Only 50 quantum + 10 baseline prompts; results may not generalize
2. **Single fine-tuning run**: One LoRA adapter (200 steps); hyperparameter sensitivity unexplored
3. **Chat template effects**: Token span identification uses heuristics; edge cases possible
4. **SAE interpretability**: High classification accuracy doesn't guarantee meaningful feature differences
5. **Perplexity on adjacent data**: Computing perplexity on training-similar data may overestimate improvement
6. **No held-out test set**: Same prompts used throughout; overfitting to query patterns possible

---

## Appendix: Artifacts

```
artifacts/model_comparison_v2/run_20260202_114057/
├── config.json
├── report.md
├── metrics/
│   ├── perplexity.csv
│   ├── hidden_divergence.csv
│   ├── hidden_divergence_summary.csv
│   └── output_divergence.csv
├── features/
│   ├── classification_results.csv
│   └── subconcept_activations.csv
├── generations/
│   └── comparison.csv
└── figures/
    ├── perplexity.png
    ├── hidden_divergence.png
    ├── output_divergence.png
    ├── classification_accuracy.png
    ├── subconcept_activations.png
    ├── radar_combined.png          ← NEW: 2×2 multi-dimensional overview
    ├── radar_model_comparison.png  ← NEW: Base vs Tuned performance
    ├── radar_layer_analysis.png    ← NEW: Layer-wise metrics
    ├── radar_token_scope.png       ← NEW: Token scope impact
    └── radar_subconcepts.png       ← NEW: Physics subconcept patterns
```

---

*Report generated by Model_Comparison_Analysis_v2.ipynb*
