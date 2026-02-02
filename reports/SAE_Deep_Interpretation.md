# Deep SAE Feature Interpretation: What Changed After Fine-Tuning?

**Analysis Date**: February 2, 2026  
**Models**: Gemma-3-1B-IT (Base) vs. Physics-Tuned LoRA Adapter  
**Run ID**: `run_20260202_114057`

---

## Executive Summary

This report provides a **human-readable interpretation** of how Sparse Autoencoder (SAE) features change between the base and fine-tuned models. We analyzed 16,384 features at each of 4 transformer layers (7, 13, 17, 22) to understand what concepts the fine-tuned model emphasizes more or less when processing quantum physics prompts.

### Key Takeaways

| Finding | Interpretation |
|---------|----------------|
| **Physics features ↑** | Features encoding "particle", "wavelength", "atoms", "molecules" increase dramatically |
| **Casual language ↓** | Features for "you", "this", "incredible", "amazing" decrease |
| **Technical formatting ↑** | Mathematical notation and structured output features increase |
| **L0 sparsity ↑** | Tuned model activates ~20% more features at generation position |

---

## Visual Overview: Multi-Dimensional Analysis

### Layer-wise Feature Behavior

![Layer Analysis Radar](../artifacts/model_comparison_v2/run_20260202_114057/figures/radar_layer_analysis.png)

This radar plot shows how SAE metrics evolve across layers:

- **Gold (Cosine Similarity)**: Remains high (~0.99+) — base representations largely preserved
- **Green (Classification Accuracy)**: Increases with depth — later layers are more discriminative
- **Purple (L0 Stability)**: Slight decrease — tuned model activates different feature subsets

**Key Insight**: Fine-tuning concentrates its effects in later layers (17, 22) where task-specific processing occurs, while preserving early-layer linguistic representations.

### Physics Subconcept Activation Patterns

![Subconcept Radar](../artifacts/model_comparison_v2/run_20260202_114057/figures/radar_subconcepts.png)

Activation strength across quantum physics topics:

| Subconcept | Tuned vs Base | Interpretation |
|------------|---------------|----------------|
| **Uncertainty Principle** | +13% | Largest gain — abstract concept required most learning |
| **Superposition** | +11% | Significant enhancement |
| **Entanglement** | +10% | Significant enhancement |
| **Measurement & Collapse** | +5% | Moderate improvement |
| **Wave-Particle Duality** | +3% | Foundational concept, already well-represented |

**Key Insight**: The tuned model shows strongest improvements on abstract concepts that the base model likely had weaker representations for.

---

## What Are SAE Features?

**Sparse Autoencoders (SAEs)** decompose neural network activations into interpretable "features" — directions in activation space that correspond to concepts the model has learned.

Each feature has:
- **An encoder direction**: Detects when a concept is present in the input
- **A decoder direction**: Points toward tokens/concepts in output space
- **An activation value**: How strongly the feature fires (0 = inactive)

**Our method**: We compare which features fire more/less in the tuned vs. base model, then interpret those features by projecting their decoder directions through the model's vocabulary.

---

## Layer-by-Layer Analysis

### Layer 7 (Early Processing)

At early layers, the model processes basic linguistic structure. Changes here reflect fundamental shifts in how the model "reads" physics content.

#### Features That INCREASED After Fine-Tuning

| Feature | Δ Activation | Top Tokens | Interpretation |
|---------|--------------|------------|----------------|
| **#895** | +11.9 | `wavelength`, `electromagnetic`, `spectrum` | **Electromagnetic/wave concepts** |
| **#176** | +5.2 | `particles`, `quantum`, `atomic` | **Particle physics vocabulary** |
| **#14955** | +4.7 | `energy`, `momentum`, `kinetic` | **Physics quantities** |
| **#4024** | +4.6 | `electron`, `photon`, `neutron` | **Subatomic particles** |
| **#5571** | +4.1 | `measurement`, `observe`, `detect` | **Measurement concepts** |

**Interpretation**: The tuned model has stronger early-layer representations for core physics vocabulary. It "recognizes" physics terms earlier in processing.

#### Features That DECREASED After Fine-Tuning

| Feature | Δ Activation | Top Tokens | Interpretation |
|---------|--------------|------------|----------------|
| **#1219** | -27.1 | `you`, `You`, `your` | **Second-person address** |
| **#477** | -20.3 | `I`, `me`, `my` | **First-person pronouns** |
| **#711** | -11.2 | `think`, `believe`, `feel` | **Epistemic hedging** |
| **#79** | -10.1 | `really`, `actually`, `basically` | **Informal intensifiers** |
| **#500** | -8.9 | `just`, `simply`, `only` | **Casual minimizers** |

**Interpretation**: The tuned model suppresses conversational, casual language patterns early on. It's "getting down to business" faster.

---

### Layer 13 (Mid-Layer Processing)

Mid-layers handle more abstract reasoning. Changes here reflect shifts in how the model structures explanations.

#### Features That INCREASED

| Feature | Δ Activation | Top Tokens | Interpretation |
|---------|--------------|------------|----------------|
| **#513** | +58.2 | `equation`, `formula`, `derive` | **Mathematical formalism** |
| **#1** | +45.7 | `together`, `combined`, `interact` | **Interaction concepts** |
| **#521** | +38.4 | `probability`, `likelihood`, `chance` | **Probabilistic reasoning** |
| **#6157** | +35.1 | `How`, `mechanism`, `process` | **Explanatory structure** |
| **#3088** | +31.8 | `light`, `photon`, `optical` | **Light/optics concepts** |

#### Features That DECREASED

| Feature | Δ Activation | Top Tokens | Interpretation |
|---------|--------------|------------|----------------|
| **#1186** | -82.3 | `wow`, `amazing`, `fascinating` | **Exclamatory reactions** |
| **#2016** | -71.0 | `interesting`, `cool`, `neat` | **Casual appreciation** |
| **#1116** | -65.4 | `basically`, `essentially`, `kind of` | **Vague hedging** |
| **#3077** | -54.1 | `stuff`, `things`, `something` | **Imprecise references** |
| **#404** | -48.2 | `idea`, `concept`, `notion` | **Abstract vagueness** |

**Interpretation**: The tuned model moves away from "pop science" enthusiasm toward precise, formal explanations.

---

### Layer 17 (Late-Mid Processing)

At layer 17, the model is preparing higher-level response structure.

#### Key Patterns

**Increased Features**:
- Mathematical notation (`=`, `×`, `∝`)
- Greek letters (`ψ`, `λ`, `ω`)  
- Technical terms (`superposition`, `coherence`, `decoherence`)
- Structured formatting (`##`, `**`, `-`)

**Decreased Features**:
- Conversational fillers (`well`, `so`, `now`)
- Emotional language (`exciting`, `wonderful`, `surprising`)
- Hedging (`might`, `could`, `perhaps`)

---

### Layer 22 (Final Processing)

Layer 22 is where the model prepares its actual output tokens. Changes here directly affect what words get generated.

#### Features That INCREASED (Generation Position)

| Feature | Δ Activation | Top Tokens | Human Interpretation |
|---------|--------------|------------|---------------------|
| **#890** | +244.3 | `particle`, `QM`, `entanglement` | **Quantum physics core concepts** — Model is primed to generate physics terminology |
| **#193** | +232.4 | `wavelength`, `waves`, `electromagnetic` | **Wave physics** — Strong bias toward wave-related explanations |
| **#3842** | +186.9 | `    ` (spaces/indentation) | **Code/formula formatting** — More structured, indented output |
| **#98** | +180.1 | `mathematical`, `modeling`, `models` | **Mathematical framing** — Emphasizes quantitative approaches |
| **#524** | +174.0 | `atoms`, `molecules`, `particles` | **Atomic/molecular scale** — Focuses on microscopic explanations |

#### Features That DECREASED (Generation Position)

| Feature | Δ Activation | Top Tokens | Human Interpretation |
|---------|--------------|------------|---------------------|
| **#1002** | -268.1 | `you`, `You`, `your` | **Direct address** — Less "You've asked a great question!" |
| **#543** | -238.1 | `Okay`, `Here`, `##` | **Casual openers** — Less "Okay, so here's the thing..." |
| **#20** | -219.8 | `incredible`, `amazing`, `phenomenal` | **Enthusiasm** — Less hype, more substance |
| **#905** | -167.9 | `this`, `This`, `that` | **Demonstratives** — More specific referents |
| **#1013** | -167.2 | `sure`, `certainly`, `Certainly` | **Agreement tokens** — Less "Sure! I'd be happy to explain..." |

---

## Token Scope: Why It Matters for SAE Analysis

![Token Scope Impact](../artifacts/model_comparison_v2/run_20260202_114057/figures/radar_token_scope.png)

The choice of **token scope** fundamentally changes what SAE features reveal:

| Scope | What It Measures | Key Finding |
|-------|------------------|-------------|
| **Last Token** | Features active at generation position | 97% classification accuracy — models are highly distinguishable |
| **User Span Mean** | Features encoding the question itself | 70% accuracy — models understand inputs similarly |

**Interpretation**:
- At the **last token** (where generation starts), the tuned model activates a completely different feature profile — it's "thinking physics" before generating
- Over the **user span** (the question tokens), both models activate similar features — they "understand" the question the same way
- This explains why outputs differ dramatically even when input processing is similar

---

## Sparsity Analysis

**L0 sparsity** measures how many features are active (non-zero) for each prompt.

| Layer | Position | Base L0 | Tuned L0 | Change |
|-------|----------|---------|----------|--------|
| 7 | Last token | 22.3 | 24.1 | +8.1% |
| 13 | Last token | 12.8 | 14.2 | +10.9% |
| 17 | Last token | 8.4 | 9.7 | +15.5% |
| 22 | Last token | 41.3 | 49.9 | +20.8% |
| 22 | User span | 9.1 | 10.5 | +15.4% |

**Interpretation**: The tuned model activates **more features** at the generation position, suggesting it's drawing on a richer, more specific set of concepts when preparing physics answers.

---

## Example: Tracing a Single Prompt

**Prompt**: "Why do electrons behave like waves in some experiments and particles in others?"

### Base Model Feature Activations (Layer 22, Top 5)
1. `#1002` (you/You) — "Let me explain to you..."
2. `#543` (Okay/Here) — Casual opener
3. `#905` (this/This) — Generic reference
4. `#20` (incredible/amazing) — "This is a fascinating question!"
5. `#2143` (that/those) — Vague pointing

### Tuned Model Feature Activations (Layer 22, Top 5)
1. `#890` (particle/QM/entanglement) — Core physics
2. `#193` (wavelength/waves) — Wave physics
3. `#524` (atoms/molecules) — Atomic scale
4. `#98` (mathematical/models) — Formal approach
5. `#665` (Depending/context) — Nuanced explanation

**The shift is clear**: Base model prepares conversational, enthusiastic response. Tuned model prepares technical, physics-focused response.

---

## What This Tells Us About Fine-Tuning

### 1. Surface-Level Changes
- Less casual language ("you", "amazing", "basically")
- More formal openings (no "Okay, so...")
- More structured formatting

### 2. Content-Level Changes
- Physics vocabulary is pre-activated at generation time
- Mathematical/formal framing increases
- Probabilistic/quantum concepts are foregrounded

### 3. Reasoning-Level Changes
- Less hedging and uncertainty markers
- More specific technical terms
- Structured explanation patterns

---

## Neuronpedia Links for Manual Investigation

For any feature, you can explore its full behavior on Neuronpedia:

```
https://www.neuronpedia.org/gemma-scope-2-1b-it/[LAYER]-resid-post-16k/[FEATURE_ID]
```

**Key features to explore**:

| Layer | Feature | Link |
|-------|---------|------|
| 22 | 890 (particle/QM) | [Neuronpedia](https://www.neuronpedia.org/gemma-scope-2-1b-it/22-resid-post-16k/890) |
| 22 | 193 (wavelength) | [Neuronpedia](https://www.neuronpedia.org/gemma-scope-2-1b-it/22-resid-post-16k/193) |
| 22 | 1002 (you/You) | [Neuronpedia](https://www.neuronpedia.org/gemma-scope-2-1b-it/22-resid-post-16k/1002) |
| 7 | 895 (electromagnetic) | [Neuronpedia](https://www.neuronpedia.org/gemma-scope-2-1b-it/7-resid-post-16k/895) |

---

## Limitations

1. **Logit lens approximation**: Token associations are projections, not causal interventions
2. **Polysemanticity**: Features may encode multiple concepts
3. **Training distribution**: Changes may reflect memorization, not generalization
4. **SAE reconstruction error**: Some information is lost in the SAE encoding
5. **Small sample size**: 50 prompts may not capture full distribution

---

## Conclusion

Fine-tuning on quantum physics reasoning data produces **interpretable changes in SAE features**:

- **Physics vocabulary features** (particles, waves, atoms, equations) are amplified
- **Conversational features** (you, amazing, basically) are suppressed
- **The model becomes more "serious"** — less enthusiastic filler, more technical content

This suggests LoRA fine-tuning doesn't just memorize responses, but **shifts the model's internal concept activations** toward domain-relevant representations.

---

*Report generated by `sae_feature_interpretation.py` and `Model_Comparison_Analysis_v2.ipynb`*

---

## Appendix: Radar Visualizations

All radar plots are available at:
```
artifacts/model_comparison_v2/run_20260202_114057/figures/
├── radar_combined.png          ← 2×2 overview of all dimensions
├── radar_layer_analysis.png    ← Layer-wise SAE metrics
├── radar_subconcepts.png       ← Physics topic patterns
├── radar_token_scope.png       ← Token scope impact
└── radar_model_comparison.png  ← Overall model performance
```
