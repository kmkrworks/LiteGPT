# Training

Configs: [`benchmarks/m3/`](../benchmarks/m3), [`benchmarks/m4/`](../benchmarks/m4). Scores: [`results.md`](results.md).

## Design experiments (EXP-M2-LADDER)

Before pretraining, each architecture change was tested one at a time on a small proxy model, 1B tokens each, on the laptop GPU. Bits per byte, lower is better:

| Step | Change | Web | Code |
|---|---|---:|---:|
| s1 | V1 baseline (mean of two stable seeds) | 1.1096 | 1.8147 |
| s2 | + RoPE | 1.0750 | 1.8433 |
| s3 | + RMSNorm and QK-norm | 1.0640 | 1.7490 |
| s4 | + SwiGLU | 1.0609 | 1.7652 |
| s5 | + grouped-query attention | 1.0593 | 1.8463 |
| s6 | + deeper and thinner | 1.0599 | 1.7704 |
| s7 | + 32k tokenizer | 1.0632 | 1.8957 |
| s8a | + full data mixture | 1.0958 | 0.7123 |

![Bits per byte at each ladder step](figures/ladder_steps.svg)

The tokenizer and the full mixture made web text slightly worse, and the mixture cut code bits per byte by more than half. Both were kept, because web text was not the only goal.

![The ladder's learning-rate sweep](figures/ladder_lr_sweep.svg)

![Three baseline seeds, one of which diverged](figures/ladder_seed_divergence.svg)

One baseline seed diverged late in its decay. A divergence rule and a third seed were added before any later result.

## Pretraining (EXP-G1-EXTENSION-GATE)

| Item | Value |
|---|---|
| Run | `20261101T142254Z-train-m3-673cd85`, one A100 PCIe 40 GB capped at 250 W |
| Length | 19,075 steps, 10.0B tokens, 37.2 h, 0 restarts, 0 skipped steps |
| Schedule | Warm-up and stable, then decay, with the last phase at 4,096 context |
| Gate | The registered gate at 9.0B decided to stop rather than extend (improvement 0.00698, below the 0.010 line) |
| Result | Validation 0.8197 bits per byte |

![Training loss across pretraining](figures/m3_loss.svg)

![Training and validation loss across pretraining, linear and log scale](figures/m3_train_val_loss.svg)

![Learning rate, gradient norm and speed across pretraining](figures/m3_signals.svg)

![Bits per byte by domain across pretraining](figures/m3_bits_per_byte.svg)

![The extension gate's two windows](figures/m3_gate.svg)

![Peak learning-rate sweep on the real V2](figures/m3_lr_sweep.svg)

![Speed by micro-batch and attention backend on the A100](figures/a100_tuning.svg)

## Chat fine-tuning (EXP-M4-SFT)

`litegpt/training/sft.py`, `scripts/train_sft.py`. Assistant-only loss from the chat template, whole conversations packed with `cu_seqlens`.

| Item | Value |
|---|---|
| Data | 385,677 conversations, 497M tokens (reserved SmolTalk subsets and smol-magpie-ultra). Held out: 3,846 |
| Learning rate | 6e-4 from {6e-5, 2e-4, 6e-4} on 3% of the data. It is the top of the grid |
| Length | 3 epochs, 14,000 steps. No skipped steps |
| Held-out loss | 1.1323, 1.0518, 1.0238 |
| Gate G2 | Passed: IFEval 0.1312 against V1-Instruct 0.0832, 2.56 standard errors |

![Loss, learning rate and speed across chat fine-tuning](figures/sft_training.svg)

![Held-out loss by epoch, and the learning-rate sweep](figures/sft_heldout.svg)

The held-out loss chooses the epoch and says nothing about quality against other models.

**Deviation:** real packed steps ran at 46.7k tokens per second, below the registered 55k stop. Training continued on flash attention at micro-batch 8 (50.1k mean).

Reasoning and preference tuning were deferred.

## Fine-tuning for text-to-data (EXP-M4-T2D)

`litegpt/t2d_run.py`, `scripts/run_t2d.py`, recipe in `benchmarks/m4/t2d.yaml`. Every model gets the same recipe: whole model, AdamW, loss on output tokens only, 3 epochs, 3 seeds, learning rate chosen from {1e-5, 3e-5, 1e-4} on dev. Each model's route is chosen on dev, and the test set is scored once.

![Fine-tuning loss for each model's chosen route](figures/t2d_finetune_loss.svg)

<!-- compute:begin -->
## Compute: time, throughput and memory

Everything here is read from the run records by `scripts/training_stats.py`.

**Wall-clock time.** Elapsed runs from a run's start to its last logged step. Active time leaves out gaps over 20 minutes, which occur only when a laptop run was stopped and resumed; evaluations and checkpoint saves during a run are counted.

| Stage | GPU | Runs | Tokens trained | Active hours | Elapsed hours |
|---|---|---:|---:|---:|---:|
| Design ladder and its learning-rate sweep (proxy models) | RTX 4090 Laptop | 14 | 11.75B | 40.2 | 462.3 |
| Learning-rate sweep and RoPE test at full V2 size | RTX 4090 Laptop | 6 | 0.87B | 9.0 | 9.0 |
| Pretraining, 10.0B tokens | A100 PCIe 40 GB | 1 | 10.00B | 37.2 | 37.2 |
| Chat fine-tuning, with its sweep and checks | A100 PCIe 40 GB | 6 | 1.90B | 10.6 | 10.6 |
| Text-to-data comparison fine-tunes, all four models | A100 PCIe 40 GB | 39 | 0.26B | 6.7 | 6.7 |

In total, 49.2 active hours on the laptop GPU and 54.5 on the A100. Evaluation runs are not included.

**Throughput and MFU.** Model FLOPs utilisation: training FLOPs per token (6 × parameters, plus the attention term) times the median measured throughput, divided by the bf16 matrix-multiply ceiling measured on the same GPU. "Full" counts the whole attention matrix (the PaLM convention); "causal" counts the half a causal model computes. The A100 PCIe card ran at its 250 W power limit throughout pretraining, at a mean SM clock of 1,085 MHz against its 1,410 MHz boost clock, which is why its measured ceiling sits below the 312 TFLOPS datasheet figure.

| Workload | GPU | Training GFLOP per token | Median tok/s | Achieved TFLOPS, full / causal | Measured ceiling, TFLOPS | MFU, full / causal | MFU against the datasheet |
|---|---|---:|---:|---:|---:|---:|---:|
| Pretraining, 2,048-token context | A100 | 1.74 | 78,633 | 136.6 / 115.8 | 220.8 | 62% / 52% | 44% / 37% |
| Pretraining, 4,096-token context | A100 | 2.27 | 66,809 | 151.3 / 116.0 | 220.8 | 69% / 53% | 49% / 37% |
| Chat fine-tuning, 2,048-token rows | A100 | 1.74 | 50,255 | 87.3 / 74.0 | 220.8 | 40% / 34% | 28% / 24% |
| Full-size learning-rate sweep, 2,048 | RTX 4090 Laptop | 1.74 | 28,404 | 49.3 / 41.8 | 78.8 | 63% / 53% | not given |

Chat fine-tuning packs several conversations into each 2,048-token row with block-diagonal attention, and its throughput counts padding, so its attention FLOPs are overstated; it also ran without `torch.compile`.

**Training memory by component.** Measured with PyTorch's allocator on the laptop GPU, in the pretraining setup: `torch.compile`, bf16 autocast over fp32 master weights, fused AdamW, gradient clipping. One training step was measured after two warm-up steps.

| Component | Size, GiB | What it is |
|---|---:|---|
| Weights | 0.75 | 201,373,952 parameters in float32 |
| AdamW state | 1.50 | Two float32 moments per parameter |
| Gradients | 0.75 | float32, one per parameter, alive from backward to the optimizer step |
| Saved activations | grows with the batch | Kept from the forward pass for backward, including logits and bf16 weight copies |

| Context | Micro-batch | Saved activations, GiB | Peak allocated in the step, GiB | Peak reserved, GiB |
|---:|---:|---:|---:|---:|
| 2,048 | 1 | 2.04 | 4.56 | 4.70 |
| 2,048 | 2 | 3.69 | 6.47 | 6.58 |
| 2,048 | 4 | 6.87 | 10.14 | 10.39 |
| 2,048 | 8 | 13.33 | 17.60 | 18.37 * |
| 4,096 | 1 | 3.69 | 6.47 | 6.59 |
| 4,096 | 2 | 6.87 | 10.14 | 10.37 |

\* More than the laptop GPU's 16 GB: this step only completed because Windows let the GPU spill into shared system memory.

Fixed cost: 3.00 GiB for weights, AdamW state and gradients. Saved activations grow by about 1.61 GiB per 2,048-token sequence. A straight-line fit over the measured micro-batches projects the pretraining setting (micro-batch 16 at 2,048) to 32.5 GiB of peak allocated memory; the A100's `nvidia-smi` peak during pretraining was 36.3 GiB, which also counts the CUDA context and the allocator's cache. The projection is an estimate.

At 4,096 tokens, micro-batch 8 projects to 32.2 GiB.

<!-- compute:end -->

## Running it unattended

`scripts/cloud/m4_queue.py` runs a job list that survives restarts. `scripts/cloud/m3_guard.py` watches spend, stops the server at a set limit, and proves backups by hash.

**Known gap:** `scripts/cloud/m4_backup.py` uploads `runs/*-train-m4-*` and the queue's folders. It does not upload evaluation runs, so the G2 record had to be recovered from the server's volume.
