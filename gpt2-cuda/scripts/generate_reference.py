import argparse
import json
import os
import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


MODEL_NAME = "openai-community/gpt2"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "reference")
DEFAULT_PROMPT = "The future of artificial intelligence is"
DEFAULT_MAX_NEW_TOKENS = 20


def save_tensor(tensor: torch.Tensor, path: str, dtype: np.dtype) -> dict:
    arr = tensor.detach().cpu().numpy().astype(dtype, copy=False)
    arr = np.ascontiguousarray(arr)
    arr.tofile(path)
    return {
        "file": os.path.basename(path),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "num_elements": int(arr.size),
        "size_bytes": int(arr.nbytes),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate GPT-2 Golden Reference activations and greedy tokens."
    )
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading tokenizer and model: {MODEL_NAME}")
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model = model.cpu().float()
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt, return_tensors="pt")  # [1, S]
    prompt_len = prompt_ids.shape[1]
    print(f"Prompt: {args.prompt!r}")
    print(f"Prompt token IDs ({prompt_len}): {prompt_ids[0].tolist()}")

    files_meta = {}
    files_meta["prompt_tokens"] = save_tensor(
        prompt_ids[0], os.path.join(args.output_dir, "prompt_tokens.bin"), np.int32
    )

    
    # 1. Prefill pass (B=1, S=prompt_len, start_pos=0) with hooks
    
    activations = {}
    handles = []

    def make_hook(name):
        def hook(_module, _inp, output):
            tensor = output[0] if isinstance(output, tuple) else output
            activations[name] = tensor.detach().clone()
        return hook

    # In eval() mode, transformer.drop is identity on (wte + wpe)
    handles.append(model.transformer.drop.register_forward_hook(make_hook("emb")))
    for i, block in enumerate(model.transformer.h):
        handles.append(block.ln_1.register_forward_hook(make_hook(f"h{i}_ln1")))
        handles.append(block.attn.register_forward_hook(make_hook(f"h{i}_attn")))
        handles.append(block.ln_2.register_forward_hook(make_hook(f"h{i}_ln2")))
        handles.append(block.mlp.register_forward_hook(make_hook(f"h{i}_mlp")))
        handles.append(block.register_forward_hook(make_hook(f"h{i}_out")))
    handles.append(model.transformer.ln_f.register_forward_hook(make_hook("ln_f")))

    with torch.no_grad():
        prefill_out = model(input_ids=prompt_ids, use_cache=True)

    for name, tensor in activations.items():
        fname = f"prefill_{name}.bin"
        files_meta[f"prefill_{name}"] = save_tensor(
            tensor, os.path.join(args.output_dir, fname), np.float32
        )

    prefill_last_logits = prefill_out.logits[0, -1, :]  # [V]
    files_meta["prefill_last_logits"] = save_tensor(
        prefill_last_logits,
        os.path.join(args.output_dir, "prefill_last_logits.bin"),
        np.float32,
    )

    # 2. Decode step 0 (B=1, S=1, start_pos=prompt_len) using KV cache

    next_token = torch.argmax(prefill_last_logits, dim=-1).view(1, 1)  # [1, 1]
    files_meta["decode0_token"] = save_tensor(
        next_token[0], os.path.join(args.output_dir, "decode0_token.bin"), np.int32
    )

    activations.clear()
    with torch.no_grad():
        decode0_out = model(
            input_ids=next_token,
            past_key_values=prefill_out.past_key_values,
            use_cache=True,
        )

    for key in ["emb", "h0_ln1", "h0_attn", "h0_ln2", "h0_mlp", "h0_out", "ln_f"]:
        fname = f"decode0_{key}.bin"
        files_meta[f"decode0_{key}"] = save_tensor(
            activations[key], os.path.join(args.output_dir, fname), np.float32
        )

    decode0_logits = decode0_out.logits[0, -1, :]  # [V]
    files_meta["decode0_logits"] = save_tensor(
        decode0_logits,
        os.path.join(args.output_dir, "decode0_logits.bin"),
        np.float32,
    )

    for h in handles:
        h.remove()

    # 3. Full greedy generation (do_sample=False)

    with torch.no_grad():
        generated_ids = model.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    files_meta["generated_tokens"] = save_tensor(
        generated_ids[0],
        os.path.join(args.output_dir, "generated_tokens.bin"),
        np.int32,
    )

    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=False)
    new_token_ids = generated_ids[0, prompt_len:].tolist()

    metadata = {
        "model_name": MODEL_NAME,
        "prompt": args.prompt,
        "generated_text": generated_text,
        "prompt_token_ids": prompt_ids[0].tolist(),
        "new_token_ids": new_token_ids,
        "generated_token_ids": generated_ids[0].tolist(),
        "config": {
            "vocab_size": model.config.vocab_size,
            "n_positions": model.config.n_positions,
            "n_embd": model.config.n_embd,
            "n_layer": model.config.n_layer,
            "n_head": model.config.n_head,
            "layer_norm_epsilon": model.config.layer_norm_epsilon,
        },
        "prefill": {
            "B": 1,
            "S": int(prompt_len),
            "start_pos": 0,
        },
        "decode0": {
            "B": 1,
            "S": 1,
            "start_pos": int(prompt_len),
            "token_id": int(next_token.item()),
        },
        "files": files_meta,
    }

    meta_path = os.path.join(args.output_dir, "reference_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"\nGenerated text:\n{generated_text}")
    print(f"\nSaved Golden Reference and metadata to: {args.output_dir}")


if __name__ == "__main__":
    main()
