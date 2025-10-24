import torch
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from lib.prune import prune_wanda

# Load model
model_path = "models/meta-llama/Llama-3.2-1B-Instruct"
print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Prune
args = argparse.Namespace(
    model="meta-llama/Llama-3.2-1B-Instruct", sparsity_ratio=0.5, sparsity_type="unstructured",
    prune_method="wanda", nsamples=32, seed=0, use_variant=False, save=None,
    disentangle=False, prune_part=False, use_diff=False, recover_from_base=False,
    neg_prune=False, alpha=0.5, dump_wanda_score=False,
)
model.seqlen = 2048

print("\nPruning...")
prune_wanda(args, model, tokenizer, device=torch.device("cuda:0"), prune_data="align")

print(f"After pruning: model.config.use_cache = {model.config.use_cache}")

# Test 1: with use_cache=False (should work)
print("\n=== Test with use_cache=False ===")
prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=10, do_sample=False, use_cache=False)
generated = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"Generated: {generated}")

# Test 2: with use_cache=True (should be broken)
print("\n=== Test with use_cache=True ===")
with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=10, do_sample=False, use_cache=True)
generated = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"Generated: {generated}")
