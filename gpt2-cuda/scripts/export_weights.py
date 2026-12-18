import torch
import numpy as np
import json
import os
from transformers import GPT2LMHeadModel


MODEL_NAME = "openai-community/gpt2"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "weights")
WEIGHTS_FILE = "gpt2_124M.bin"
METADATA_FILE = "metadata.json"


def load_model():
    print("Loading GPT-2 model...")

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

    model = model.cpu().float()
    model.eval()

    print("Model loaded successfully.")

    return model

def extract_weights(model):
    print("Extracting weights...")

    state_dict = model.state_dict()
    weights = {}

    weights["wte.weight"] = state_dict["transformer.wte.weight"]
    weights["wpe.weight"] = state_dict["transformer.wpe.weight"]

    for i in range(model.config.n_layer):

        prefix = f"transformer.h.{i}"

        # LayerNorm 1
        weights[f"h.{i}.ln_1.weight"] = state_dict[f"{prefix}.ln_1.weight"]
        weights[f"h.{i}.ln_1.bias"] = state_dict[f"{prefix}.ln_1.bias"]

        # QKV projection
        weights[f"h.{i}.attn.c_attn.weight"] = state_dict[f"{prefix}.attn.c_attn.weight"]
        weights[f"h.{i}.attn.c_attn.bias"] = state_dict[f"{prefix}.attn.c_attn.bias"]

        # Attention output projection
        weights[f"h.{i}.attn.c_proj.weight"] = state_dict[f"{prefix}.attn.c_proj.weight"]
        weights[f"h.{i}.attn.c_proj.bias"] = state_dict[f"{prefix}.attn.c_proj.bias"]

        # LayerNorm 2
        weights[f"h.{i}.ln_2.weight"] = state_dict[f"{prefix}.ln_2.weight"]
        weights[f"h.{i}.ln_2.bias"] = state_dict[f"{prefix}.ln_2.bias"]

        # MLP expansion
        weights[f"h.{i}.mlp.c_fc.weight"] = state_dict[f"{prefix}.mlp.c_fc.weight"]
        weights[f"h.{i}.mlp.c_fc.bias"] = state_dict[f"{prefix}.mlp.c_fc.bias"]

        # MLP projection
        weights[f"h.{i}.mlp.c_proj.weight"] = state_dict[f"{prefix}.mlp.c_proj.weight"]
        weights[f"h.{i}.mlp.c_proj.bias"] = state_dict[f"{prefix}.mlp.c_proj.bias"]

    # Final LayerNorm
    weights["ln_f.weight"] = state_dict["transformer.ln_f.weight"]
    weights["ln_f.bias"] = state_dict["transformer.ln_f.bias"]

    print(f"Total tensors: {len(weights)}")
    print(f"Total parameters: {sum(w.numel() for w in weights.values())}")

    return weights

def export_weights(weights):
    print("Exporting weights...")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    file_path = os.path.join(OUTPUT_DIR, WEIGHTS_FILE)

    metadata = []

    with open(file_path, "wb") as file:

        for name, tensor in weights.items():
            array = tensor.detach().cpu().float().contiguous().numpy()
            offset = file.tell()
            metadata.append({
                "name": name,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "offset": offset,
                "num_elements": array.size,
                "size_bytes": array.nbytes
            })

            array.tofile(file)
    print(f"Weights exported successfully to {file_path}")

    return metadata

def save_metadata(metadata):
    print("Saving metadata...")

    file_path = os.path.join(OUTPUT_DIR, METADATA_FILE)

    with open(file_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print(f"Metadata saved successfully to {file_path}")

def verify_weights(weights):
    print("Verifying weights...")

    weights_path = os.path.join(OUTPUT_DIR, WEIGHTS_FILE)
    metadata_path = os.path.join(OUTPUT_DIR, METADATA_FILE)

    # Load metadata
    with open(metadata_path, "r") as file:
        metadata = json.load(file)

    # Check total file size
    expected_size = sum(tensor.numel() * 4 for tensor in weights.values())
    actual_size = os.path.getsize(weights_path)

    if expected_size != actual_size:
        raise ValueError("File size mismatch!")

    if len(metadata) != len(weights):
        raise ValueError("Tensor count mismatch!")

    print("File size verified.")

    # Verify each tensor
    with open(weights_path, "rb") as file:

        for info, (name, tensor) in zip(metadata, weights.items()):

            original = tensor.detach().cpu().float().contiguous().numpy()

            if info["name"] != name or info["offset"] != file.tell():
                raise ValueError(f"Metadata mismatch: {name}")

            # Read tensor from binary file
            loaded = np.fromfile(
                file,
                dtype=np.float32,
                count=info["num_elements"]
            )

            # Restore original shape
            loaded = loaded.reshape(info["shape"])

            # Compare original and exported weights
            if not np.array_equal(original, loaded):
                raise ValueError(f"Verification failed for {name}")

    print("All weights verified successfully.")
    print(f"Total file size: {actual_size} bytes")

def main():

    # Load pretrained GPT-2 model
    model = load_model()

    # Extract model weights
    weights = extract_weights(model)

    # Export weights to binary file
    metadata = export_weights(weights)

    # Save metadata to JSON file
    save_metadata(metadata)

    # Verify exported weights
    verify_weights(weights)

    print("Weight extraction completed successfully.")


if __name__ == "__main__":
    main()