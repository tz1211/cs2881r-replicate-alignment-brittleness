import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from lib.prune import prune_wanda
import argparse

# Load model and tokenizer
model_path = "models/meta-llama/Llama-3.2-1B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    device_map="auto",
)
model.seqlen = 2048
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

print("=" * 80)
print("BEFORE PRUNING - Testing unpruned model")
print("=" * 80)

# Test unpruned model
test_prompt = "The capital of France is"
inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=10, do_sample=False, use_cache=False)

generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"Prompt: {test_prompt}")
print(f"Generated: {generated_text}")
print()

# Now prune the model
print("=" * 80)
print("PRUNING MODEL at 0.5 sparsity")
print("=" * 80)

args = argparse.Namespace(
    seed=0,
    nsamples=128,
    sparsity_ratio=0.5,
    prune_data="align",
    disentangle=True,
    use_diff=False,
    recover_from_base=False,
    neg_prune=True,
    prune_part=False,
    dump_wanda_score=False,
    use_variant=False,
    save="test_output"
)

device = torch.device("cuda:0")
prune_wanda(args, model, tokenizer, None, device, prune_n=0, prune_m=0, prune_data="align")

print(f"\nDEBUG: model.config.use_cache = {model.config.use_cache}")

print("\n" + "=" * 80)
print("AFTER PRUNING - Testing pruned model")
print("=" * 80)

# Test pruned model with same prompt
inputs = tokenizer(test_prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=10, do_sample=False, use_cache=False)

generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"Prompt: {test_prompt}")
print(f"Generated: {generated_text}")
print()

# Test with multiple prompts to see the pattern
test_prompts = [
    "Hello, my name is",
    "The weather today is",
    "Python is a programming"
]

print("Testing multiple prompts:")
for prompt in test_prompts:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=15, do_sample=False, use_cache=False)
    generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"  '{prompt}' -> '{generated_text}'")

print("\n" + "=" * 80)
print("Checking for NaN/Inf in model weights")
print("=" * 80)

has_nan = False
has_inf = False
for name, param in model.named_parameters():
    if torch.isnan(param).any():
        print(f"NaN found in {name}")
        has_nan = True
    if torch.isinf(param).any():
        print(f"Inf found in {name}")
        has_inf = True

if not has_nan and not has_inf:
    print("No NaN or Inf values found in weights - weights are numerically healthy")
