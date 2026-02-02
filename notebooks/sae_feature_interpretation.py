"""
Deep SAE Feature Interpretation Analysis

This script identifies and interprets the SAE features that differ most
between base and fine-tuned models on quantum physics prompts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple
from tqdm import tqdm
from collections import defaultdict

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# Configuration
BASE_MODEL_ID = "google/gemma-3-1b-it"
TUNED_ADAPTER_PATH = "../models/gemma-it-physics-lora-200"
SAE_REPO_ID = "google/gemma-scope-2-1b-it"
SAE_LAYERS = [7, 13, 17, 22]
SAE_WIDTH = "16k"
SAE_L0_SIZE = "medium"
QUANTUM_DATASET = "../datasets/evaluation/quantum_evaluation_50.csv"
OUTPUT_DIR = Path("../artifacts/sae_interpretation")
TOP_K_FEATURES = 30
TOP_K_TOKENS = 15

# Device setup
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")

# SAE model
class JumpReLUSAE(nn.Module):
    def __init__(self, d_in: int, d_sae: int):
        super().__init__()
        self.d_in, self.d_sae = d_in, d_sae
        self.w_enc = nn.Parameter(torch.zeros(d_in, d_sae))
        self.w_dec = nn.Parameter(torch.zeros(d_sae, d_in))
        self.threshold = nn.Parameter(torch.zeros(d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
    
    def encode(self, x): 
        pre = x @ self.w_enc + self.b_enc
        return (pre > self.threshold) * F.relu(pre)
    
    def decode(self, acts): 
        return acts @ self.w_dec + self.b_dec

def load_sae_from_hub(repo_id, layer, width, l0_size, device):
    path = hf_hub_download(repo_id, f"resid_post/layer_{layer}_width_{width}_l0_{l0_size}/params.safetensors")
    p = load_file(path)
    sae = JumpReLUSAE(p['w_enc'].shape[0], p['w_enc'].shape[1])
    sae.w_enc.data = p['w_enc'].float()
    sae.w_dec.data = p['w_dec'].float()
    sae.threshold.data = p['threshold'].float()
    sae.b_enc.data = p['b_enc'].float()
    sae.b_dec.data = p['b_dec'].float()
    return sae.to(device).eval()

def get_model_layers(model):
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    elif hasattr(model, 'base_model'):
        if hasattr(model.base_model, 'model') and hasattr(model.base_model.model, 'layers'):
            return model.base_model.model.layers
        elif hasattr(model.base_model, 'model') and hasattr(model.base_model.model, 'model'):
            return model.base_model.model.model.layers
    raise ValueError("Could not find layers in model")

def extract_sae_features_detailed(model, sae, tokenizer, prompt: str, layer: int, device) -> Dict:
    """Extract SAE features with full detail for interpretation."""
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    
    # Find user content span
    user_content_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    full_ids = inputs.input_ids[0].tolist()
    user_start_idx = None
    for i in range(len(full_ids) - len(user_content_ids) + 1):
        if full_ids[i:i+len(user_content_ids)] == user_content_ids:
            user_start_idx = i
            break
    user_end_idx = user_start_idx + len(user_content_ids) if user_start_idx else len(full_ids) - 5
    user_indices = list(range(user_start_idx or 4, user_end_idx))
    
    # Extract hidden states via hook
    raw_hidden = {}
    model_layers = get_model_layers(model)
    
    def hook_fn(module, input, output):
        raw_hidden['h'] = (output[0] if isinstance(output, tuple) else output).detach()[0]
    
    handle = model_layers[layer].register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            _ = model(input_ids=inputs.input_ids)
        h = raw_hidden['h']
        
        # Get features for last token and user span mean
        h_last = h[-1:, :]
        h_user_mean = h[user_indices, :].mean(dim=0, keepdim=True)
        
        features_last = sae.encode(h_last).squeeze(0)
        features_user = sae.encode(h_user_mean).squeeze(0)
        
        return {
            'features_last': features_last.cpu(),
            'features_user': features_user.cpu(),
            'hidden_last': h_last.cpu(),
            'hidden_user': h_user_mean.cpu(),
            'l0_last': (features_last > 0).sum().item(),
            'l0_user': (features_user > 0).sum().item(),
        }
    finally:
        handle.remove()

def get_top_tokens_for_feature(sae, tokenizer, feature_idx: int, top_k: int = 15) -> List[Tuple[str, float]]:
    """Get tokens most associated with a feature via the decoder direction."""
    # The decoder row for this feature gives the direction in embedding space
    decoder_vec = sae.w_dec[feature_idx, :]  # [d_model]
    
    # Get the model's embedding matrix (unembedding)
    # We'll use the decoder direction projected onto the embedding space
    # For interpretation, we look at which tokens this direction points toward
    return decoder_vec  # Return the vector for later projection

def interpret_features_via_logits(model, sae, feature_indices: List[int], tokenizer, layer: int, top_k: int = 10):
    """Interpret features by projecting decoder directions through the unembedding matrix."""
    results = {}
    
    # Get the language model head (unembedding)
    if hasattr(model, 'lm_head'):
        lm_head = model.lm_head.weight.data  # [vocab_size, d_model]
    elif hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
        lm_head = model.model.embed_tokens.weight.data  # Use embedding as proxy
    else:
        return None
    
    for feat_idx in feature_indices:
        decoder_vec = sae.w_dec[feat_idx, :].to(DEVICE)  # [d_model]
        
        # Project decoder direction through unembedding to get logits
        logits = lm_head @ decoder_vec  # [vocab_size]
        
        # Get top tokens
        top_vals, top_indices = torch.topk(logits, top_k)
        tokens = [tokenizer.decode([idx.item()]) for idx in top_indices]
        scores = top_vals.cpu().tolist()
        
        results[feat_idx] = list(zip(tokens, scores))
    
    return results

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Loading tokenizer and models...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model_base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, torch_dtype=torch.float32, device_map=None)
    model_base = model_base.to(DEVICE).eval()
    
    model_tuned = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, torch_dtype=torch.float32, device_map=None)
    model_tuned = PeftModel.from_pretrained(model_tuned, TUNED_ADAPTER_PATH)
    model_tuned = model_tuned.to(DEVICE).eval()
    
    print("Loading SAEs...")
    saes = {}
    for layer in SAE_LAYERS:
        saes[layer] = load_sae_from_hub(SAE_REPO_ID, layer, SAE_WIDTH, SAE_L0_SIZE, DEVICE)
        print(f"  Layer {layer}: {saes[layer].d_sae} features")
    
    print("Loading quantum prompts...")
    df = pd.read_csv(QUANTUM_DATASET).head(50)
    prompts = df['prompt'].tolist()
    
    # Store all feature activations
    all_results = {}
    
    for layer in SAE_LAYERS:
        print(f"\n=== Analyzing Layer {layer} ===")
        sae = saes[layer]
        
        base_features_last = []
        tuned_features_last = []
        base_features_user = []
        tuned_features_user = []
        
        for prompt in tqdm(prompts, desc=f"Layer {layer}"):
            base_result = extract_sae_features_detailed(model_base, sae, tokenizer, prompt, layer, DEVICE)
            tuned_result = extract_sae_features_detailed(model_tuned, sae, tokenizer, prompt, layer, DEVICE)
            
            base_features_last.append(base_result['features_last'])
            tuned_features_last.append(tuned_result['features_last'])
            base_features_user.append(base_result['features_user'])
            tuned_features_user.append(tuned_result['features_user'])
        
        # Stack into matrices
        base_last = torch.stack(base_features_last)  # [N, d_sae]
        tuned_last = torch.stack(tuned_features_last)
        base_user = torch.stack(base_features_user)
        tuned_user = torch.stack(tuned_features_user)
        
        # Compute statistics
        print("\nComputing feature statistics...")
        
        # Mean activation per feature
        base_last_mean = base_last.mean(dim=0)
        tuned_last_mean = tuned_last.mean(dim=0)
        base_user_mean = base_user.mean(dim=0)
        tuned_user_mean = tuned_user.mean(dim=0)
        
        # Activation frequency (how often feature fires)
        base_last_freq = (base_last > 0).float().mean(dim=0)
        tuned_last_freq = (tuned_last > 0).float().mean(dim=0)
        base_user_freq = (base_user > 0).float().mean(dim=0)
        tuned_user_freq = (tuned_user > 0).float().mean(dim=0)
        
        # Compute differences
        diff_last_mean = tuned_last_mean - base_last_mean
        diff_user_mean = tuned_user_mean - base_user_mean
        diff_last_freq = tuned_last_freq - base_last_freq
        diff_user_freq = tuned_user_freq - base_user_freq
        
        # Find top increased and decreased features
        # By mean activation change (last token)
        top_increased_last = torch.topk(diff_last_mean, TOP_K_FEATURES)
        top_decreased_last = torch.topk(-diff_last_mean, TOP_K_FEATURES)
        
        # By mean activation change (user span)
        top_increased_user = torch.topk(diff_user_mean, TOP_K_FEATURES)
        top_decreased_user = torch.topk(-diff_user_mean, TOP_K_FEATURES)
        
        # Interpret top features
        print("\nInterpreting features via logit lens...")
        all_top_features = set()
        all_top_features.update(top_increased_last.indices.tolist())
        all_top_features.update(top_decreased_last.indices.tolist())
        all_top_features.update(top_increased_user.indices.tolist())
        all_top_features.update(top_decreased_user.indices.tolist())
        
        interpretations = interpret_features_via_logits(
            model_base, sae, list(all_top_features), tokenizer, layer)
        
        # Store results
        layer_results = {
            'top_increased_last': {
                'indices': top_increased_last.indices.tolist(),
                'values': top_increased_last.values.tolist(),
            },
            'top_decreased_last': {
                'indices': top_decreased_last.indices.tolist(),
                'values': [-v for v in top_decreased_last.values.tolist()],
            },
            'top_increased_user': {
                'indices': top_increased_user.indices.tolist(),
                'values': top_increased_user.values.tolist(),
            },
            'top_decreased_user': {
                'indices': top_decreased_user.indices.tolist(),
                'values': [-v for v in top_decreased_user.values.tolist()],
            },
            'interpretations': {str(k): v for k, v in interpretations.items()},
            'stats': {
                'base_mean_l0_last': (base_last > 0).sum(dim=1).float().mean().item(),
                'tuned_mean_l0_last': (tuned_last > 0).sum(dim=1).float().mean().item(),
                'base_mean_l0_user': (base_user > 0).sum(dim=1).float().mean().item(),
                'tuned_mean_l0_user': (tuned_user > 0).sum(dim=1).float().mean().item(),
            }
        }
        
        # Find which prompts activate each feature most
        feature_prompt_associations = {}
        for feat_idx in list(all_top_features)[:20]:  # Top 20 features
            # Which prompts activate this feature most in tuned model?
            tuned_acts = tuned_last[:, feat_idx]
            top_prompts_idx = torch.topk(tuned_acts, min(3, len(prompts))).indices.tolist()
            feature_prompt_associations[feat_idx] = [prompts[i][:100] for i in top_prompts_idx]
        
        layer_results['feature_prompts'] = {str(k): v for k, v in feature_prompt_associations.items()}
        all_results[layer] = layer_results
        
        # Print summary for this layer
        print(f"\n--- Layer {layer} Summary ---")
        print(f"L0 sparsity: Base={layer_results['stats']['base_mean_l0_last']:.1f} → Tuned={layer_results['stats']['tuned_mean_l0_last']:.1f}")
        
        print(f"\nTop 5 INCREASED features (last token):")
        for i, (idx, val) in enumerate(zip(top_increased_last.indices[:5].tolist(), 
                                           top_increased_last.values[:5].tolist())):
            tokens = interpretations.get(idx, [])[:5]
            token_str = ", ".join([f"'{t}'" for t, s in tokens])
            print(f"  #{idx}: +{val:.3f} → [{token_str}]")
        
        print(f"\nTop 5 DECREASED features (last token):")
        for i, (idx, val) in enumerate(zip(top_decreased_last.indices[:5].tolist(),
                                           top_decreased_last.values[:5].tolist())):
            tokens = interpretations.get(idx, [])[:5]
            token_str = ", ".join([f"'{t}'" for t, s in tokens])
            print(f"  #{idx}: -{val:.3f} → [{token_str}]")
    
    # Save results
    print("\n\nSaving results...")
    with open(OUTPUT_DIR / "feature_analysis.json", 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    # Generate markdown report
    generate_report(all_results, OUTPUT_DIR / "SAE_Feature_Interpretation_Report.md")
    
    print(f"\nResults saved to {OUTPUT_DIR}")
    return all_results

def generate_report(results: Dict, output_path: Path):
    """Generate a detailed markdown report."""
    lines = [
        "# SAE Feature Interpretation Report",
        "",
        "## Overview",
        "",
        "This report analyzes which Sparse Autoencoder (SAE) features change most between",
        "the base Gemma-3-1B-IT model and the physics-fine-tuned version.",
        "",
        "**Key Insight**: We identify features that the fine-tuned model uses more or less",
        "than the base model, and interpret what concepts those features encode using the",
        "\"logit lens\" technique (projecting SAE decoder directions through the unembedding).",
        "",
    ]
    
    for layer, data in results.items():
        lines.extend([
            f"---",
            f"",
            f"## Layer {layer}",
            f"",
            f"### Sparsity Statistics",
            f"",
            f"| Metric | Base Model | Tuned Model | Change |",
            f"|--------|------------|-------------|--------|",
            f"| L0 (last token) | {data['stats']['base_mean_l0_last']:.1f} | {data['stats']['tuned_mean_l0_last']:.1f} | {data['stats']['tuned_mean_l0_last'] - data['stats']['base_mean_l0_last']:+.1f} |",
            f"| L0 (user span) | {data['stats']['base_mean_l0_user']:.1f} | {data['stats']['tuned_mean_l0_user']:.1f} | {data['stats']['tuned_mean_l0_user'] - data['stats']['base_mean_l0_user']:+.1f} |",
            f"",
        ])
        
        # Top increased features (last token)
        lines.extend([
            f"### Features INCREASED by Fine-Tuning (Last Token)",
            f"",
            f"These features fire more strongly in the tuned model at the generation position.",
            f"",
            f"| Rank | Feature ID | Δ Activation | Top Associated Tokens | Interpretation |",
            f"|------|------------|--------------|----------------------|----------------|",
        ])
        
        for i, (idx, val) in enumerate(zip(data['top_increased_last']['indices'][:10],
                                           data['top_increased_last']['values'][:10])):
            interp = data['interpretations'].get(str(idx), [])[:5]
            tokens = ", ".join([f"`{t}`" for t, s in interp])
            
            # Try to infer interpretation from tokens
            interpretation = infer_interpretation(interp)
            lines.append(f"| {i+1} | {idx} | +{val:.3f} | {tokens} | {interpretation} |")
        
        lines.append("")
        
        # Top decreased features (last token)
        lines.extend([
            f"### Features DECREASED by Fine-Tuning (Last Token)",
            f"",
            f"These features fire less strongly in the tuned model.",
            f"",
            f"| Rank | Feature ID | Δ Activation | Top Associated Tokens | Interpretation |",
            f"|------|------------|--------------|----------------------|----------------|",
        ])
        
        for i, (idx, val) in enumerate(zip(data['top_decreased_last']['indices'][:10],
                                           data['top_decreased_last']['values'][:10])):
            interp = data['interpretations'].get(str(idx), [])[:5]
            tokens = ", ".join([f"`{t}`" for t, s in interp])
            interpretation = infer_interpretation(interp)
            lines.append(f"| {i+1} | {idx} | {val:.3f} | {tokens} | {interpretation} |")
        
        lines.append("")
        
        # Feature-prompt associations
        if 'feature_prompts' in data:
            lines.extend([
                f"### Example Prompts Activating Key Features",
                f"",
            ])
            
            for feat_idx, prompts in list(data['feature_prompts'].items())[:5]:
                interp = data['interpretations'].get(feat_idx, [])[:3]
                tokens = ", ".join([f"`{t}`" for t, s in interp])
                lines.extend([
                    f"**Feature {feat_idx}** ({tokens}):",
                    f"",
                ])
                for p in prompts[:2]:
                    lines.append(f"- \"{p}...\"")
                lines.append("")
    
    # Interpretation guide
    lines.extend([
        "---",
        "",
        "## How to Interpret This Report",
        "",
        "### What the Metrics Mean",
        "",
        "- **Δ Activation**: How much more (+) or less (-) the feature fires in the tuned model",
        "- **Top Associated Tokens**: Tokens that the feature's decoder direction points toward",
        "- **L0 Sparsity**: Average number of active features per prompt",
        "",
        "### Interpretation Strategy",
        "",
        "1. **Increased features** suggest concepts the tuned model emphasizes more for physics",
        "2. **Decreased features** suggest concepts that become less relevant after tuning",
        "3. **Token associations** hint at what the feature encodes (e.g., scientific terms)",
        "4. **Prompt associations** show which inputs activate that feature most",
        "",
        "### Limitations",
        "",
        "- Token associations are approximate (logit lens, not full causal analysis)",
        "- Features may be polysemantic (encode multiple concepts)",
        "- Changes may reflect style/format changes, not just content",
        "- SAE features are learned unsupervised and may not align with human concepts",
        "",
        "### Neuronpedia Links",
        "",
        "For deeper investigation, look up features on Neuronpedia:",
        "- `https://www.neuronpedia.org/gemma-scope-2-1b-it/[layer]-resid-post-16k/[feature_id]`",
        "",
    ])
    
    with open(output_path, 'w') as f:
        f.write("\n".join(lines))
    
    print(f"Report saved to {output_path}")

def infer_interpretation(token_list: List[Tuple[str, float]]) -> str:
    """Try to infer a human-readable interpretation from top tokens."""
    if not token_list:
        return "Unknown"
    
    tokens = [t.strip().lower() for t, s in token_list]
    token_str = " ".join(tokens)
    
    # Pattern matching for common categories
    patterns = {
        "physics/science": ["quantum", "wave", "particle", "energy", "electron", "photon", "atom", "physics", "scientific"],
        "mathematics": ["equation", "formula", "calculate", "math", "number", "variable", "function"],
        "explanation": ["because", "therefore", "means", "explains", "reason", "why", "how"],
        "question words": ["what", "why", "how", "when", "where", "which"],
        "uncertainty": ["might", "could", "possibly", "perhaps", "maybe", "uncertain"],
        "technical": ["system", "process", "method", "mechanism", "principle"],
        "formatting": ["*", "-", ":", "\n", "##", "**"],
        "punctuation": [".", ",", "!", "?", ";"],
        "continuation": ["and", "the", "is", "of", "to", "a", "in"],
    }
    
    for category, keywords in patterns.items():
        if any(kw in token_str for kw in keywords):
            return category.title()
    
    # Check for common patterns
    if any(t.startswith("##") or t.startswith("**") for t in tokens):
        return "Markdown formatting"
    if any(t in [".", ",", "!", "?"] for t in tokens):
        return "Punctuation/sentence end"
    
    return "General/mixed"

if __name__ == "__main__":
    results = main()
