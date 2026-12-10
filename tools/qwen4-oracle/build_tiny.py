"""Build the tiny qwen4exp oracle model.

Steps:
  1. a tiny random Qwen4MoeForCausalLM from the published Qwen/Qwen4-35B-A3B
     config (rev c93e56b), with every Qwen4 piece switched on: MoE, shared
     expert, hyper-connections, QSA indexer on the full-attention layers and
     the PLE table on layer 1;
  2. conversion with llama.cpp b13141 convert_hf_to_gguf.py (F32);
  3. vocabulary truncation to the first N tokens, so the GGUF is small enough
     to check in. The PLE hash constants are unchanged; the PLE EOS id moves to
     N - 1 so tests can feed it.

Weights are redrawn at unit gain (std 1/sqrt(fan_in)), so every block moves
the residual and every piece has to be right for the logits to match.

Usage (venv with transformers 5.27, torch, safetensors):
  python build_tiny.py --llama-cpp DIR --work DIR --out qwen4-tiny.gguf
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

REPO, REVISION = "Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def tiny_config(text: dict) -> dict:
    tiny = dict(text)
    for key in ("mtp", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
        tiny.pop(key, None)
    tiny.update(
        model_type="qwen4_moe_text", architectures=["Qwen4MoeForCausalLM"],
        num_hidden_layers=8,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_experts=8, num_experts_per_tok=3,
        hc_count=4, hc_lowrank=8,
        indexer_n_heads=4, indexer_head_dim=16, indexer_budget=12, indexer_compress_ratio=4,
        ple_layer_ids=[2], ple_embed_dim=64, heads_per_ngram=2, ngram_size=3,
        ngram_vocab_size_base=509, make_ngram_vocab_size_divisible_by=64, split_ngram_parts=2,
        max_position_embeddings=4096, mtp_num_hidden_layers=0, tie_word_embeddings=False,
    )
    tiny["rope_parameters"] = dict(text["rope_parameters"], mrope_section=[2, 1, 1])
    return tiny


def redraw(model, seed: int) -> None:
    import torch

    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")):
                continue
            if p.ndim == 1:
                # norm gammas (zero-centred in HF) and other vectors: small spread
                p.add_(torch.randn(p.shape, generator=g) * 0.1)
            elif name.endswith(("embed_tokens.weight", "ngram_embedding.weight")):
                p.copy_(torch.randn(p.shape, generator=g))
            elif "conv1d" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.4)
            elif name.endswith("mlp.gate.weight"):
                # a sharp router, so top-k is never a near tie
                p.copy_(torch.randn(p.shape, generator=g) * (3.0 / math.sqrt(p.shape[-1])))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))


def build_hf(snapshot: Path, out: Path, seed: int) -> None:
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    text = json.loads((snapshot / "config.json").read_text())["text_config"]
    tiny = tiny_config(text)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(tiny, indent=2))
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(out), dtype=torch.float32)
    redraw(model, seed)
    for name, p in model.named_parameters():
        print(f"  {name} {tuple(p.shape)}")
    model.save_pretrained(out)
    weights = out / "model.safetensors"
    tensors = load_file(weights)
    # llama.cpp reads the PLE table as split_ngram_parts shards, as published
    for name in [n for n in tensors if n.endswith("ngram_embedding.weight")]:
        table = tensors.pop(name)
        for index, shard in enumerate(torch.chunk(table, tiny["split_ngram_parts"], dim=0)):
            tensors[name.replace("ngram_embedding.weight", f"ngram_embedding.shard_{index}.weight")] = shard.contiguous()
    save_file(tensors, weights, metadata={"format": "pt"})
    shutil.copytree(snapshot / "tokenizer-compat", out / "tokenizer-compat")
    (out / "generation_config.json").write_text(json.dumps({"eos_token_id": [248046, 248044], "pad_token_id": 248044}))


def truncate_vocab(src: Path, dst: Path, n_vocab: int) -> None:
    import numpy as np
    import gguf

    reader = gguf.GGUFReader(src)
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(dst, arch)
    tokens = reader.fields[gguf.Keys.Tokenizer.LIST].contents()[:n_vocab]
    kept = set(tokens)
    eos = n_vocab - 1
    special = {
        gguf.Keys.Tokenizer.EOS_ID: eos,
        gguf.Keys.Tokenizer.PAD_ID: eos,
        gguf.Keys.Tokenizer.BOS_ID: eos,
        f"{arch}.ple.eos_token_id": eos,
    }
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        if field.name == f"{arch}.ple.image_token_id" or field.name.startswith(gguf.Keys.Tokenizer.CHAT_TEMPLATE):
            continue
        if field.name.startswith("tokenizer.ggml.") and field.name.endswith("_token_id") and field.name not in special:
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if field.name in special:
            value = special[field.name]
        elif field.name == gguf.Keys.Tokenizer.LIST:
            value = tokens
        elif field.name == gguf.Keys.Tokenizer.TOKEN_TYPE:
            value = list(value[:n_vocab])
            value[eos] = int(gguf.TokenType.CONTROL)
        elif field.name == gguf.Keys.Tokenizer.MERGES:
            value = [m for m in value if all(p in kept for p in m.split(" ", 1)) and m.replace(" ", "") in kept]
        elif field.name == gguf.Keys.LLM.VOCAB_SIZE.format(arch=arch):
            value = n_vocab
        writer.add_key_value(field.name, value, val_type, sub_type=sub_type)
    data = {}
    for t in reader.tensors:
        array = np.array(t.data)
        if t.name in ("token_embd.weight", "output.weight"):
            array = array[:n_vocab]
        data[t.name] = (array, t.tensor_type)
    for name, (array, ttype) in data.items():
        writer.add_tensor_info(name, array.shape, array.dtype, array.nbytes, ttype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for name, (array, _) in data.items():
        writer.write_tensor_data(array)
    writer.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, help="HF snapshot dir (config.json + tokenizer-compat/)")
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()

    snapshot = args.snapshot
    if snapshot is None:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=["config.json", "tokenizer-compat/*"]))
    hf = args.work / "tiny-hf"
    build_hf(snapshot, hf, args.seed)
    full = args.work / "tiny-full-vocab.gguf"
    subprocess.run([sys.executable, str(args.llama_cpp / "convert_hf_to_gguf.py"), str(hf),
                    "--outtype", "f32", "--no-mtp", "--outfile", str(full)], check=True)
    sys.path.insert(0, str(args.llama_cpp / "gguf-py"))
    truncate_vocab(full, args.out, args.vocab)
    print("wrote", args.out, args.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
