import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
import argparse

# Load model
model_path = "models/meta-llama/Llama-3.2-1B-Instruct"
print(f"Loading model from {model_path}...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Prepare test input
text = "Hello world this is a test"
inputs = tokenizer(text, return_tensors="pt").to(model.device)
print(f"Input shape: {inputs.input_ids.shape}")

# Get embeddings
with torch.no_grad():
    hidden_states = model.model.embed_tokens(inputs.input_ids)
    print(f"Hidden states shape: {hidden_states.shape}")

    batch_size, seq_len = inputs.input_ids.shape

    # Prepare position_ids and cache_position as the model would
    position_ids = torch.arange(0, seq_len, dtype=torch.long, device=model.device)
    position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

    cache_position = torch.arange(0, seq_len, device=model.device)

    print(f"\nposition_ids shape: {position_ids.shape}")
    print(f"position_ids: {position_ids}")
    print(f"cache_position shape: {cache_position.shape}")
    print(f"cache_position: {cache_position}")

    # Test layer 0 with cache_position
    print("\n=== Testing layer[0] WITH cache_position ===")
    layer = model.model.layers[0]
    try:
        output_with = layer(
            hidden_states,
            position_ids=position_ids,
            cache_position=cache_position,
        )[0]
        print(f"Success! Output shape: {output_with.shape}")
        print(f"Output mean: {output_with.mean():.6f}, std: {output_with.std():.6f}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    # Test layer 0 WITHOUT cache_position (old broken way)
    print("\n=== Testing layer[0] WITHOUT cache_position ===")
    try:
        output_without = layer(
            hidden_states,
            position_ids=position_ids,
        )[0]
        print(f"Success! Output shape: {output_without.shape}")
        print(f"Output mean: {output_without.mean():.6f}, std: {output_without.std():.6f}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    # Compare outputs
    print("\n=== Comparison ===")
    if 'output_with' in locals() and 'output_without' in locals():
        diff = (output_with - output_without).abs()
        print(f"Max difference: {diff.max():.6f}")
        print(f"Mean difference: {diff.mean():.6f}")
        print(f"Are outputs identical: {torch.allclose(output_with, output_without, atol=1e-5)}")
