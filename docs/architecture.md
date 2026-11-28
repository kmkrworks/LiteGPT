# LiteGPT V2 architecture

Source of truth: [`docs/spec/v2.yaml`](spec/v2.yaml) and [ADR-005](decisions/ADR-005-model-architecture.md).
Implementation: [`litegpt/model.py`](../litegpt/model.py) (single file, architecture only), configs in
[`litegpt/config.py`](../litegpt/config.py). Generated parameter / FLOP tables: [`runs/report-latest/REPORT.md`](../runs/report-latest/REPORT.md).

| Component | V2 |
|---|---|
| Layout | decoder-only, pre-norm residual blocks, tied input/output embeddings, no biases |
| Shape | 28 layers x d_model 768, 12 query heads / 4 KV heads (GQA 3:1), head_dim 64 |
| Positions | RoPE (rotate-half layout), theta 10,000, kept at 4,096 context |
| Norm | RMSNorm (eps 1e-6) + per-head QK-norm applied before RoPE |
| FFN | SwiGLU, hidden 2048 |
| Vocabulary / context | 32,768 (byte-level BPE, trained on our data with Hugging Face `tokenizers`) / 4,096 (2,048 until the last pretraining phase) |
| Init | N(0, 0.02); `o_proj` and `down_proj` scaled by 1/sqrt(2 * n_layer) |

## Why 28 layers

V1 was 12 layers × 768. V2 keeps the width at 768 (12 heads of 64) and spends its larger budget on depth.

**The budget.** Each layer holds 6,293,120 parameters:

| Part | Parameters |
|---|---:|
| Attention: query and output 768 × 768 each, key and value 768 × 256 each (4 KV heads) | 1,572,864 |
| SwiGLU: gate, up and down, 768 × 2,048 each | 4,718,592 |
| Two RMSNorms and the per-head QK-norms | 1,664 |
| **One layer** | **6,293,120** |

28 layers plus the final norm come to 176,208,128 parameters, and the tied 32,768 × 768 embedding adds 25,165,824, for 201,373,952 in all. At this width, 28 layers is the depth that lands the model at about 200M parameters.

**Why depth over width.** Work on sub-billion models found that deeper, thinner networks beat wider, shallower ones at the same size ([MobileLLM, Liu et al., 2024](https://arxiv.org/abs/2402.14905)). Grouped-query attention also frees parameters from the key and value projections, and these go into depth too.

**What the design ladder measured.** Step s6 of the ladder swapped a wide proxy (8 layers × 576) for a deep, thin one (18 layers × 384), with the same non-embedding budget (31.9M against 32.3M parameters) and the same 1.0B training tokens:

| Proxy | Validation bits per byte | Web | Code |
|---|---:|---:|---:|
| Wide, 8 × 576 (step s5) | 1.0569 | 1.0593 | 1.8463 |
| Deep and thin, 18 × 384 (step s6) | 1.0585 | 1.0599 | **1.7704** |

At the same size, depth was level on general text (within 0.2%) and 4.1% better on code, with a smaller embedding (51.6M parameters in all, against 60.8M). [Training](training.md#design-experiments-exp-m2-ladder) has the full ladder.

**What was not tested.** No other depth (for example 24 or 32 layers) was trained at full size, so 28 is the depth the budget gives, not a measured optimum. Depth also has a cost at inference: the layers run one after another for every token, which is part of why the shallower V1 and GPT-2 decode faster than V2 at batch 1 ([results](results.md#base-models)).

## Attention backends

PyTorch SDPA is mandatory and always available. flash-attn is optional and was adopted for `attention_backend: auto` after
passing the pre-registered parity and speed rule (+12% tokens/s): `auto`
uses flash only when it is installed, tensors are on CUDA in bf16/fp16 and no KV cache is used, otherwise SDPA.
`sdpa` / `flash` force a backend. Packed sequences (`cu_seqlens`) work on both: SDPA builds a
block-diagonal causal mask, flash uses its varlen kernel; RoPE positions restart per document either way.

## Hugging Face compatibility

Module and parameter names mirror `Qwen3ForCausalLM` (`model.embed_tokens`, `model.layers.N.self_attn.{q,k,v,o}_proj`,
`q_norm`, `k_norm`, `mlp.{gate,up,down}_proj`, `input_layernorm`, `post_attention_layernorm`, `model.norm`, `lm_head`) so export is
a tensor copy plus a config. The implementation is our own. The logit-parity test arrives with the export and is not built yet ([distribution](distribution.md)).

## KV cache

`KVCache` preallocates `[n_layer, B, n_kv_head, max_len, head_dim]`. `forward(idx, kv_cache=...)` handles prefill, chunked
continuation and single-token decode; tests assert incremental decoding equals a full forward pass.

## Size

![Parameters of V2 against other models](../runs/report-latest/figures/params.svg)
