# A 204M-parameter transformer, pretrained from scratch on one consumer GPU

A decoder-only GPT-style language model written from scratch in PyTorch,
including its multi-head causal self-attention, and pretrained from random
initialisation on 10 billion tokens of filtered educational web text.

All training ran on a **single AMD Radeon RX 7600 with 8GB of VRAM**, in
overnight sessions over roughly two months. The engineering constraint is the
point of the project: most of the work went into making a model of this size
train at all on a card this small, and then into making it train fast.

## Result

| | |
|---|---|
| Parameters | **203,631,616** (GPT-2 small is 124M) |
| Best validation loss | **2.9344** (perplexity ≈ 18.8) |
| Lowest training loss | 2.92 |
| Training tokens | **9.99B** (~49 tokens per parameter) |
| Iterations | 1,220,000 at 8,192 tokens each |
| Dataset | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), `sample-10BT` subset |
| Tokenizer | GPT-2 BPE, 50,257 tokens (`tiktoken`) |
| Context length | 1,024 tokens |
| Hardware | 1 × RX 7600, 8GB, ROCm |

Perplexity is measured on this model's own held-out split and is **not**
comparable to published GPT-2 numbers. The corpus and its distribution
differ, and FineWeb-Edu is cleaner and more uniform than WebText, so lower
numbers come more easily.

The token budget is about 1.1 passes over the 8.95B-token train split, and
deliberately past the Chinchilla-optimal ~20 tokens per parameter. When model
size is capped by hardware, training longer is the remaining lever.

**Weights.** The trained weights are 815MB in fp32
(`transformer_weights_v2.pth`). They are not committed here, because GitHub
rejects files over 100MB.

## Architecture

GPT-2's design at a larger width: pre-norm residual blocks, GELU, learned
positional embeddings, and an output projection that shares its weights with
the input embedding.

| Setting | Value |
|---|---|
| `n_embd` | 1024 |
| `num_blocks` | 12 |
| `n_head` × `head_size` | 16 × 64 |
| `mlp_hidden` | 4096 (4× `n_embd`) |
| Activation | GELU |
| Embeddings | tied (input embedding = output projection) |
| Initialisation | GPT-2: std 0.02, residual projections scaled by 1/√(2·`num_blocks`) |
| `block_size` | 1024 |
| Optimizer | AdamW, `betas=(0.9, 0.95)`, `weight_decay=0.01` |
| LR schedule | linear warmup over 16,000 iterations, then cosine decay 6e-4 → 6e-5 |
| Gradient clipping | 1.0, on unscaled gradients |
| Precision | fp16 autocast with `GradScaler` |
| Effective batch | 64 sequences (`micro_batch=8` × `grad_accum=8`) |

```mermaid
flowchart TB
    ids["token ids&nbsp;(B, 1024)"] --> temb["token embedding<br/>50257 × 1024"]
    pos["positions 0…T-1"] --> pemb["position embedding<br/>1024 × 1024"]
    temb --> sum(("+"))
    pemb --> sum
    sum --> blocks["12 × Block<br/><i>gradient checkpointed</i>"]
    blocks --> lnf["LayerNorm"]
    lnf --> proj["output projection<br/>1024 × 50257"]
    proj --> loss["chunked cross-entropy<br/>1024 rows at a time"]
    temb -.-|shared weights| proj
```

Each of the 12 blocks, pre-norm with residual connections:

```mermaid
flowchart LR
    x(("x")) --> ln1["LayerNorm"]
    ln1 --> sa["causal self-attention<br/>16 heads × 64"]
    sa --> r1(("+"))
    x --> r1
    r1 --> ln2["LayerNorm"]
    ln2 --> mlp["MLP, GELU<br/>1024 → 4096 → 1024"]
    mlp --> r2(("+"))
    r1 --> r2
    r2 --> out(("out"))
```

## Sample output

Unedited continuations, with the default sampling settings (temperature 0.8,
top-p 0.9, repetition penalty 1.15). The prompt is in bold.

> **Photosynthesis is the process by which** carbon and oxygen are exchanged in
> plants. The process of photosynthesis takes place in two ways:
> - Light – This occurs when carbon dioxide is released from the air into the
>   form of carbohydrates, and is carried to the interior of the plant.

> **The French Revolution began when** the Bourbons and the aristocracy in
> France proclaimed the National Assembly to have a new constitution. They
> decided that the only way to prevent revolution was by declaring the National
> Assembly dissolved.

Fluent, structured, on topic and in the voice of an explanatory article, with
the facts confidently scrambled. That is a fair summary of the model.

## What it can and cannot do

It writes **fluent, grammatical English**, keeps **topical coherence** across a
couple of paragraphs, and **matches register**: given the opening of an
explanatory article, it continues in that voice, because that is what
FineWeb-Edu contains.

What it cannot do is structural rather than a prompting problem:

| Limitation | Cause |
|---|---|
| Answer questions or follow instructions | No instruction tuning. It is a base model, so it continues text rather than responding to it |
| Produce reliable facts | 204M parameters. It invents names, dates and mechanisms freely |
| Arithmetic, logic, multi-step reasoning | Needs far more scale |
| Stop on its own | No `<\|endoftext\|>` token was inserted between documents during tokenization, so it has never seen one |
| Write code | FineWeb-Edu contains almost none |
| Hold a conversation | No dialogue format in training |

Sampled freely it falls into **verbatim repetition loops**, the
best-documented failure of small base models. Nucleus sampling (`top_p`) plus a
repetition penalty suppresses this, and both are exposed in the UI.

## Running it

```bash
# train / resume (resumes from the newest valid checkpoint automatically)
HSA_OVERRIDE_GFX_VERSION=11.0.0 python3 -u main.py | tee -a training_log.txt

# generate from the command line
HSA_OVERRIDE_GFX_VERSION=11.0.0 python3 generate.py "Photosynthesis is the process by which"

# browser UI with sampling controls
HSA_OVERRIDE_GFX_VERSION=11.0.0 python3 ui/server.py
```

Ctrl+C during training opens a menu to save a checkpoint and exit, or abort
without saving. See [ui/README.md](ui/README.md) for the interface.

## Files

| File | Purpose |
|---|---|
| `attention.py` | Batched multi-head causal self-attention |
| `network.py` | `Transformer`, GPT-2 initialisation, chunked loss, streaming sampler |
| `data.py` | FineWeb-Edu streaming download, tokenization, memory-mapped batching, prefetcher |
| `main.py` | Training loop, LR schedule, checkpoint/resume, Ctrl+C menu |
| `generate.py` | Command-line sampling |
| `ui/` | Browser UI, standard library only |

## Fitting it into 8GB

AdamW needs **16 bytes per parameter resident** before a single activation:
fp32 weights, fp32 gradients, and two fp32 moment buffers. At 204M parameters
that is 3.26GB of the card gone before any work happens. Measured peak at
`micro_batch=8`:

```mermaid
pie showData title VRAM at peak, micro_batch=8 (MB)
    "activations + workspace" : 3661
    "AdamW moments (m, v)" : 1629
    "weights (fp32)" : 815
    "gradients (fp32)" : 815
```

That is 6.92GB, about 87% of the card. Four things make it fit:

**Chunked cross-entropy.** The output projection produces a
`(batch × seq, 50257)` logits tensor, a large single allocation that scales
with batch size and that gradient checkpointing does not touch.
`network.py` computes the projection and the loss in 1024-row chunks and
accumulates the sum, so this step's peak memory no longer grows with the
batch.

**Gradient checkpointing.** Storing activations for all 12 blocks at once does
not fit. Each block's internals are discarded after its forward pass and
recomputed during backward, which costs roughly 20-30% extra compute.

**No stored attention masks.** Causal masking happens inside
`F.scaled_dot_product_attention(..., is_causal=True)`, which also dispatches to
a fused flash-attention kernel on this GPU. The fused path never materialises
the `(batch, heads, 1024, 1024)` attention matrix. Benchmarked at batch 16, 16
heads and 1,024 tokens, the fused kernel took 5.5ms and 68MB against 69ms and
2.7GB for the unfused implementation.

**Knowing when AdamW allocates.** Adam creates its moment buffers *lazily, on
the first `optimizer.step()`*. With gradient accumulation that is iteration 7,
not iteration 0, so a configuration can run cleanly for several iterations and
then fail at the same point every time. It looks like a data bug and is not.

## Throughput

Every iteration processes 8,192 tokens, at 8,076 tokens per second in
benchmarks. Three profiling results shaped the configuration:

**Batch size stopped mattering once the GPU was saturated.** Time per
iteration scaled linearly with `micro_batch`, so tokens per second was flat. Spare VRAM cannot be turned into speed on a saturated card, which is why
it went into model capacity instead.

**Shape mattered more than parameter count.** At a similar parameter count, 12
wide blocks ran 17% faster than 24 narrow ones. Wider matmuls keep the GPU
busier, and fewer blocks shorten the sequential chain of kernel launches.

**Attention heads are computed in one projection.** Computing each head
separately issues a matmul far too small to occupy the GPU. Folding the heads
into the tensor shape cuts the attention projections in a forward pass from
576 (12 blocks × 16 heads × 3) to 36.

## ROCm-specific problems

Documented because they cost days and are poorly covered elsewhere.

**`gfx1102` has no prebuilt kernels.** The RX 7600 reports as `gfx1102`, and
the ROCm PyTorch build ships no compiled kernels for it. The failure is a
segfault with no Python traceback rather than a clear error. Fix:

```bash
HSA_OVERRIDE_GFX_VERSION=11.0.0
```

This presents the card as `gfx1100`, and nothing runs without it.

**`expandable_segments:True` crashes the driver.** The allocator flag PyTorch
recommends in its own OOM message triggers a hard GPU page fault and a core
dump on this stack. It relies on virtual-memory APIs that are mature on CUDA
and not here, plausibly made worse by the GFX override, since memory mapping is
more hardware-specific than compute kernels. Do not use it.

**The desktop and the training job share the GPU.** Under memory pressure the
display driver loses its own framebuffer allocation:

```
amdgpu_dm_plane_helper_prepare_fb *ERROR* Failed to pin framebuffer with error -12
```

`-12` is `ENOMEM`. It takes down the compositor and logs the user out. Closing a
second monitor helps. Routing display output through an integrated GPU would
fix it properly.

## Checkpointing, the hard way

The training drive is an NTFS hard disk, mounted on Linux via `ntfs3` and
bind-mounted into Docker. That combination lost data three times, and each
failure needed a different fix:

1. **Non-atomic writes.** A crash mid-`torch.save()` corrupts the only
   checkpoint. Writes now go to a temp file that `os.replace()` moves over the
   real one. Rename is atomic, so a good checkpoint is never half-overwritten.
2. **Writes that looked saved but weren't.** A file can be readable at the
   correct size while existing only in the page cache, and an abrupt container
   restart loses it. Writes now `fsync()` before the rename.
3. **A `SIGKILL` mid-rename corrupted the file record itself.** Atomicity and
   `fsync` cannot recover this. The filesystem driver was interrupted in the
   middle of a metadata transaction, leaving a directory entry that `stat()`
   rejects with `EINVAL`. Two checkpoints are now written alternately, so a
   corrupted write costs 500 iterations instead of everything.

Two more traps are worth knowing. A bind mount does not pick up a filesystem
mounted at the host path *after* the container starts: when the drive silently
remounted under a different name, writes went to the empty directory
underneath, which lived on a 3GB tmpfs, and filled RAM until Docker wedged.
`data.py` now refuses to tokenize into a directory with under 50GB free. And
resuming needs more memory than starting fresh, because
`optimizer.load_state_dict()` restores Adam's moment buffers immediately
instead of deferring them.

## How it got here

This is the second model. The first, a 153M-parameter version on the same
hardware and dataset, set the baseline:

| | First model | This model |
|---|---|---|
| Parameters | 152,849,489 | 203,631,616 |
| Shape | 24 × 512 | 12 × 1024 |
| Training tokens | ~2.5B | 9.99B |
| Best validation loss | 3.2659 | **2.9344** |
| Perplexity | 26.2 | **18.8** |

A **28% reduction in perplexity**. The redesign came from profiling the first
model rather than from assumptions, and three findings drove it.

**An ablation result reversed at scale.** The first model's deep-and-narrow
shape came from a sweep at ~15M parameters, where spending parameters on depth
beat spending them on width. Re-measured at ~150M, the conclusion inverted:
wide-and-shallow was both larger and faster.

**1.61GB of VRAM was holding identical copies of one matrix.** The first model
stored its causal mask as a buffer inside every attention head: 384 identical
1024×1024 triangles, 20% of the card and more than the model's own weights.
Moving to `scaled_dot_product_attention` removed them and also cut the weights
file from 2.22GB to 611MB.

**Weight tying silently broke initialisation.** `nn.Embedding` defaults to
`normal_(0, 1)` while `nn.Linear` gives std ≈ 0.018, so sharing one matrix
under PyTorch's defaults left the output projection ~55× too large. The loss
at initialisation came out at **646 instead of ln(50257) = 10.82**. A smoke test
caught it before the run started, and GPT-2's explicit initialisation fixed
it.

## Next steps

- **Instruction tuning.** Fine-tuning on prompt/response pairs that terminate
  is what would let the model answer and stop. It needs a small dataset and a
  few epochs, so hours rather than weeks.
- **`<|endoftext|>` between documents.** Training windows currently straddle
  document boundaries. Fixing it needs a full re-tokenize, so it belongs with
  the next dataset rebuild.
- **More data.** The `sample-100BT` subset is a one-line change to `data.py`,
  though at 200GB tokenized it needs the disk to match.
