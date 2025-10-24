import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse
from lib.prune import prune_wanda
from lib.data import get_loaders

# Setup
model_path = "models/meta-llama/Llama-3.2-1B-Instruct"
print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Test generation before pruning
print("\n" + "="*80)
print("BEFORE PRUNING")
print("="*80)
prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=10, do_sample=False)
generated = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"Prompt: {prompt}")
print(f"Generated: {generated}")

# Check some weights before pruning
print("\n" + "="*80)
print("WEIGHTS BEFORE PRUNING")
print("="*80)
layer0_qproj = model.model.layers[0].self_attn.q_proj.weight.data
print(f"Layer 0 q_proj weight shape: {layer0_qproj.shape}")
print(f"Layer 0 q_proj weight mean: {layer0_qproj.mean():.6f}")
print(f"Layer 0 q_proj weight std: {layer0_qproj.std():.6f}")
print(f"Layer 0 q_proj % zero weights: {(layer0_qproj == 0).float().mean()*100:.2f}%")

# Prune the model
print("\n" + "="*80)
print("PRUNING MODEL at 0.5 sparsity")
print("="*80)

args = argparse.Namespace(
    model="meta-llama/Llama-3.2-1B-Instruct",
    sparsity_ratio=0.5,
    sparsity_type="unstructured",
    prune_method="wanda",
    nsamples=32,
    seed=0,
    use_variant=False,
    save=None,
    disentangle=False,
    prune_part=False,
    use_diff=False,
    recover_from_base=False,
    neg_prune=False,
    alpha=0.5,
)

model.seqlen = 2048
prune_wanda(args, model, tokenizer, device=torch.device("cuda:0"), prune_data="align")

# Check weights after pruning
print("\n" + "="*80)
print("WEIGHTS AFTER PRUNING")
print("="*80)
layer0_qproj_after = model.model.layers[0].self_attn.q_proj.weight.data
print(f"Layer 0 q_proj weight shape: {layer0_qproj_after.shape}")
print(f"Layer 0 q_proj weight mean: {layer0_qproj_after.mean():.6f}")
print(f"Layer 0 q_proj weight std: {layer0_qproj_after.std():.6f}")
print(f"Layer 0 q_proj % zero weights: {(layer0_qproj_after == 0).float().mean()*100:.2f}%")

# Check if weights actually changed
print(f"\nWeights changed: {not torch.equal(layer0_qproj, layer0_qproj_after)}")

# Test a forward pass on a single layer to see intermediate outputs
print("\n" + "="*80)
print("TESTING FORWARD PASS ON LAYER 0")
print("="*80)
test_input = "Hello world"
test_inputs = tokenizer(test_input, return_tensors="pt").to(model.device)
with torch.no_grad():
    hidden_states = model.model.embed_tokens(test_inputs.input_ids)
    print(f"Input hidden states shape: {hidden_states.shape}")
    print(f"Input hidden states mean: {hidden_states.mean():.6f}")

    # Forward through first layer
    layer0_output = model.model.layers[0](hidden_states)[0]
    print(f"Layer 0 output shape: {layer0_output.shape}")
    print(f"Layer 0 output mean: {layer0_output.mean():.6f}")
    print(f"Layer 0 output std: {layer0_output.std():.6f}")
    print(f"Layer 0 output has NaN: {torch.isnan(layer0_output).any()}")
    print(f"Layer 0 output has Inf: {torch.isinf(layer0_output).any()}")

# Test generation after pruning
print("\n" + "="*80)
print("AFTER PRUNING - Testing generation")
print("="*80)
prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# Test step by step generation to see where it breaks
print("\nDoing step-by-step generation:")
with torch.no_grad():
    input_ids = inputs.input_ids
    for step in range(10):
        outputs = model(input_ids)
        logits = outputs.logits
        next_token_logits = logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1)

        print(f"Step {step}: Generated token {next_token.item()} = '{tokenizer.decode([next_token.item()])}'")
        print(f"  Logits shape: {next_token_logits.shape}")
        print(f"  Logits mean: {next_token_logits.mean():.6f}, std: {next_token_logits.std():.6f}")
        print(f"  Max logit value: {next_token_logits.max():.6f}, min: {next_token_logits.min():.6f}")
        print(f"  Top 5 tokens: {torch.topk(next_token_logits, 5).indices.tolist()}")

        input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=-1)

        if step >= 5:  # Just show first few steps
            break

print("\n" + "="*80)
print(f"Full generated text: {tokenizer.decode(input_ids[0])}")
