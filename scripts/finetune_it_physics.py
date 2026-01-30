#!/usr/bin/env python3
"""
Fine-tune Gemma 3 1B IT model on physics reasoning dataset.

This script trains a LoRA adapter for the instruction-tuned Gemma 3 1B model
to improve physics understanding and reasoning capabilities. It uses parameter-
efficient fine-tuning (PEFT) with Low-Rank Adaptation (LoRA) to minimize 
memory requirements while achieving effective domain adaptation.

Features:
    - LoRA fine-tuning with configurable rank and alpha
    - Automatic device detection (CUDA, MPS, CPU)
    - Label masking to train only on response tokens
    - NaN weight validation after training
    - Training config saved alongside adapter

Usage:
    # From the scripts/ directory:
    python finetune_it_physics.py --dataset ../datasets/fine-tuning/physics_reasoning_train.csv
    
    # With custom parameters:
    python finetune_it_physics.py \\
        --dataset ../datasets/fine-tuning/physics_reasoning_200.csv \\
        --output ../models/gemma-it-physics-lora-200 \\
        --epochs 3 \\
        --lr 2e-5

Output:
    ../models/gemma-it-physics-lora/
        ├── adapter_config.json      # LoRA configuration
        ├── adapter_model.safetensors # Trained weights
        ├── training_config.json     # Training hyperparameters
        └── tokenizer files

Requirements:
    - transformers >= 4.57
    - peft >= 0.18
    - torch >= 2.10
    - pandas
    - datasets

Author: Physics SAE Interpretability Project
"""

import argparse
import os
from pathlib import Path
from datetime import datetime

import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_CONFIG = {
    "model_id": "google/gemma-3-1b-it",
    "output_dir": "../models/gemma-it-physics-lora",
    "dataset_path": "../datasets/fine-tuning/physics_reasoning_train.csv",
    
    # LoRA parameters
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    
    # Training parameters
    "num_epochs": 3,
    "batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-5,
    "warmup_ratio": 0.1,
    "max_seq_length": 1024,
    "max_grad_norm": 1.0,
    
    # Stability settings (avoid NaN)
    "fp16": False,
    "bf16": True,  # Use bf16 if available, more stable than fp16
}


# =============================================================================
# Data Processing
# =============================================================================

def format_chat_example(example: dict, tokenizer) -> str:
    """Format example as chat conversation."""
    messages = [
        {"role": "user", "content": example["prompt"]},
        {"role": "assistant", "content": example["response"]},
    ]
    return tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=False
    )


def tokenize_example(example: dict, tokenizer, max_length: int) -> dict:
    """Tokenize a single example with proper label masking."""
    
    # Format as chat
    full_text = format_chat_example(example, tokenizer)
    
    # Tokenize
    tokenized = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_tensors=None,
    )
    
    # For causal LM, labels = input_ids (shifted internally by model)
    tokenized["labels"] = tokenized["input_ids"].copy()
    
    # Mask the prompt portion (only train on response)
    # Find where the assistant response starts
    prompt_only = tokenizer.apply_chat_template(
        [{"role": "user", "content": example["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_tokens = tokenizer(prompt_only, add_special_tokens=False)["input_ids"]
    prompt_len = len(prompt_tokens)
    
    # Set labels to -100 for prompt tokens (ignored in loss)
    tokenized["labels"][:prompt_len] = [-100] * prompt_len
    
    return tokenized


def load_and_prepare_dataset(
    csv_path: str, 
    tokenizer, 
    max_length: int
) -> Dataset:
    """Load CSV and prepare for training."""
    
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"  Total examples: {len(df)}")
    print(f"  Concepts: {df['concept'].nunique()}")
    print(f"  Difficulty distribution:")
    print(df['difficulty'].value_counts().to_string())
    
    # Convert to HuggingFace Dataset
    dataset = Dataset.from_pandas(df)
    
    # Tokenize
    def tokenize_fn(examples):
        result = {"input_ids": [], "attention_mask": [], "labels": []}
        
        for i in range(len(examples["prompt"])):
            example = {
                "prompt": examples["prompt"][i],
                "response": examples["response"][i],
            }
            tokenized = tokenize_example(example, tokenizer, max_length)
            result["input_ids"].append(tokenized["input_ids"])
            result["attention_mask"].append(tokenized["attention_mask"])
            result["labels"].append(tokenized["labels"])
        
        return result
    
    dataset = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=df.columns.tolist(),
        desc="Tokenizing",
    )
    
    print(f"  Tokenized examples: {len(dataset)}")
    
    return dataset


# =============================================================================
# Model Setup
# =============================================================================

def setup_model_and_tokenizer(model_id: str, device: torch.device):
    """Load model and tokenizer with LoRA."""
    
    print(f"Loading model: {model_id}")
    
    # Determine dtype
    if torch.cuda.is_available():
        dtype = torch.bfloat16
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        dtype = torch.float32  # MPS works better with float32
    else:
        dtype = torch.float32
    
    print(f"  Using dtype: {dtype}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    
    if not torch.cuda.is_available():
        model = model.to(device)
    
    print(f"  Model loaded: {model.num_parameters():,} parameters")
    
    return model, tokenizer


def apply_lora(model, config: dict):
    """Apply LoRA adapter to model."""
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["lora_target_modules"],
        bias="none",
    )
    
    model = get_peft_model(model, lora_config)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  LoRA applied: {trainable_params:,} / {total_params:,} trainable ({100*trainable_params/total_params:.2f}%)")
    
    return model


# =============================================================================
# Training
# =============================================================================

def train(
    model,
    tokenizer,
    dataset: Dataset,
    config: dict,
    output_dir: str,
):
    """Run training."""
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        return_tensors="pt",
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_path / "checkpoints"),
        num_train_epochs=config["num_epochs"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"],
        max_grad_norm=config["max_grad_norm"],
        fp16=config["fp16"],
        bf16=config["bf16"] and torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        dataloader_pin_memory=False,
        remove_unused_columns=False,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    
    print("\nStarting training...")
    print(f"  Epochs: {config['num_epochs']}")
    print(f"  Batch size: {config['batch_size']} x {config['gradient_accumulation_steps']} = {config['batch_size'] * config['gradient_accumulation_steps']}")
    print(f"  Learning rate: {config['learning_rate']}")
    
    # Train
    trainer.train()
    
    # Save final adapter
    print(f"\nSaving adapter to: {output_path}")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    # Save training config
    import json
    config_path = output_path / "training_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"✓ Training complete!")
    print(f"  Adapter saved to: {output_path}")
    
    return output_path


# =============================================================================
# Validation
# =============================================================================

def validate_adapter(output_dir: str):
    """Validate saved adapter has no NaN weights."""
    from safetensors.torch import load_file
    
    weights_path = Path(output_dir) / "adapter_model.safetensors"
    if not weights_path.exists():
        print("⚠️ No safetensors file found for validation")
        return False
    
    weights = load_file(weights_path)
    nan_count = 0
    
    for name, tensor in weights.items():
        if torch.isnan(tensor).any():
            nan_count += 1
            print(f"  ✗ NaN in {name}")
    
    if nan_count > 0:
        print(f"✗ VALIDATION FAILED: {nan_count} tensors contain NaN!")
        return False
    else:
        print(f"✓ Validation passed: No NaN weights detected")
        return True


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma IT on physics reasoning")
    parser.add_argument("--dataset", type=str, default=DEFAULT_CONFIG["dataset_path"],
                        help="Path to training CSV")
    parser.add_argument("--output", type=str, default=DEFAULT_CONFIG["output_dir"],
                        help="Output directory for adapter")
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["num_epochs"],
                        help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["learning_rate"],
                        help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"],
                        help="Batch size per device")
    args = parser.parse_args()
    
    # Update config
    config = DEFAULT_CONFIG.copy()
    config["dataset_path"] = args.dataset
    config["output_dir"] = args.output
    config["num_epochs"] = args.epochs
    config["learning_rate"] = args.lr
    config["batch_size"] = args.batch_size
    
    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    print(f"Device: {device}")
    print(f"Dataset: {config['dataset_path']}")
    print(f"Output: {config['output_dir']}")
    print()
    
    # Check dataset exists
    if not Path(config["dataset_path"]).exists():
        print(f"✗ Dataset not found: {config['dataset_path']}")
        print("  Please create the dataset first. See datasets/DATASET_SCHEMA.md")
        return
    
    # Load model
    model, tokenizer = setup_model_and_tokenizer(config["model_id"], device)
    
    # Apply LoRA
    model = apply_lora(model, config)
    
    # Load dataset
    dataset = load_and_prepare_dataset(
        config["dataset_path"],
        tokenizer,
        config["max_seq_length"],
    )
    
    # Train
    output_path = train(model, tokenizer, dataset, config, config["output_dir"])
    
    # Validate
    validate_adapter(output_path)


if __name__ == "__main__":
    main()
