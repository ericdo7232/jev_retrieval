# Decision model for DecisionRAG: pplx-decider-v1.2 with forked scoring

DecisionRAG asks a yes/no question about every candidate (cluster, page, paragraph) in one shared context. Jev reads the context once and answers every question independently. We can't use Jev yet, so we use [`perplexity-ai/pplx-decider-v1.2`](https://huggingface.co/perplexity-ai/pplx-decider-v1.2) as a stand-in. It is a 27B Qwen3.5 model and the public checkpoint needs no token.

## pplx-decider-flash-v1.3 (4B): the fast stand-in

[`perplexity-ai/pplx-decider-flash-v1.3`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) is a 4B model (Qwen3.5-4B, 32 layers: 24 Gated DeltaNet, 8 full attention), distilled from Perplexity's 27B. Same layer design and readout as v1.2, so forked and fast scoring work unchanged; the scorer reads the prompt protocol from the checkpoint.

- **Size:** ~9 GB in bf16 (8.6 GiB loaded; peak ~20 GiB while scoring): one A6000 per model copy, on `lil-interns` (not preemptible).
- **Smoke test** (1 × A6000, bf16, 2026-11-28, `results/pplx_smoke_20261128-181031.json`): smoke, needle (6/6 rank 1), isolation and fast pass. Kernels: 11 of 12 questions agree with Transformers to < 0.001, one borderline question (p 0.08 vs 0.14) differs by bf16 round-off, so protocol v4 uses the looser max |dp| < 0.1 limit.
- **Speed** (from the smoke test's workloads, ~4–5k tokens/s; one A6000, DecisionRAG at 10% of clusters):

  | | Per question | 20 questions | 500 questions, 4 A6000s | 500 questions, 8 A6000s |
  |---|---|---|---|---|
  | fast | ~1.9 min | ~40 min | ~4 h | ~2 h |
  | forked | ~2.5 min | ~50 min | ~5 h | ~2.5 h |

  Stage 2 (~10,800 page titles) is about three quarters of the time: fast 11 s stage 1, 85 s stage 2, 13 s stage 3, ~2 s rerank. Add ~3 min per job for loading plus ~1 min of warm-up on the first calls. v1.2 (27B) on 2 × A6000: ~15 min per question forked, so Flash forked is ~6x faster per question on half the GPUs. **Measured** on the 20-question DecisionRAG pilot (2026-11-29): median 99 s per question fast (p95 335 s), 140 s forked, ~475k and ~680k tokens per question.
- **Readout in float32 (default since 2026-11-29):** with the bf16 readout, page scores took few distinct values and hundreds of the ~11,500 stage-2 pages tied exactly, so document order (not the model) ordered them and the gold page's rank jumped between modes (2 → 51, 580 → 23). `Scorer(readout_fp32=True)` runs only the final readout (markers only, no measurable cost) in float32; `readout_fp32=False` restores bf16.
- **Fast vs forked:** fast mode is only 1.4x faster here (Flash's questions are already short) and changes some answers (mean |dp| 0.026, max 0.72; top-5 overlap 3.8/5 on the needle check, gold still rank 1). The pilot runs both.
- **Protocol v4:** the context (template, state, `<|fim_middle|>`) and each question (`Question:\n`, instruction, options, `<|fim_suffix|>`) are tokenized separately, and nothing follows the marker. The model's evaluated computation is one sequence per question (context + question); forked scoring reproduces it except that the state does not see the question, as with v1.2. Joint mode is v1.2 only.
- **Tokens per yes/no question:** ~35 forked (v1.2: ~52), ~19 fast (v1.2: ~20).
- **Quality:** no published retrieval numbers; the card says to use it "when latency or cost matters more than the last points of accuracy". Compare it with v1.2 on the DecisionRAG pilot.

```bash
SETUP=$(sbatch --parsable slurm/setup-flash.sub)                                          # download, ~9 GB, CPU
sbatch --dependency=afterok:$SETUP --kill-on-invalid-dep=yes slurm/pplx-smoke-flash.sub   # smoke test, 1 x A6000
```

## The problem with the model's normal (joint) mode

The model puts the state and all the questions in one sequence, with one readout per question. Its 16 full-attention layers are noncausal, so every question sees every other question. Answers then depend on which other candidates are in the request: the model card measures −2.9 to −4.8 points when competing candidates are grouped. DecisionRAG merges P(yes) across requests and multiplies page by paragraph scores, so it needs scores that don't depend on the rest of the request.

## Forked scoring (`pplx/scorer.py`)

The state is computed once and cached. Each question then runs as its own branch that attends to the cached state and to itself only, at the positions and with the tokens it has in a request of its own:
- **Gated DeltaNet layers:** each branch starts from the state's final recurrent state and convolution window.
- **Full-attention layers:** each branch attends to the state's cached keys and values plus its own; the two parts are merged by their log-sum-exp.
- **Cost:** the same as joint mode, about 50 tokens per question on top of the state.

**The one approximation:** sent alone, a question is also seen by the state's tokens in the full-attention layers. Here the state is encoded once without seeing any question. The query is in the state, so the state still knows what is being asked; it just doesn't know which candidate each question is about.

Checked on CPU against the unmodified Transformers model, using a tiny random model with the same architecture, in float32:
- forked matches Transformers run with the same attention pattern (max difference 5e-6);
- forked answers don't change when other questions are added, removed or reordered (5e-7);
- joint answers do change (0.23).

The scorer also has `exact` (each question alone, the state recomputed every time), `joint`, and `official` / `official_masked` (the Transformers model, for checking).

**GPUs:** in bf16 the weights are about 52 GB, so the 64 layers are split across two A6000s: 31 on the first GPU with the embeddings, 33 on the second; answers match the model card's bf16 numbers. With `--fp8` (RTX 6000 Ada only, see below) the model fits on one GPU.

## Making it faster

The bf16 run on 2 × A6000 took about 15 minutes per DecisionRAG question (~1.3M tokens through a 27B model), about a week for 500 questions. pplx is a stand-in until Jev API access, and final numbers (and latency) will come from the Jev API, so we trade a little fidelity for speed, and measure what each shortcut costs.

| Speed-up | Gain | Fidelity cost | Where | Status |
|---|---|---|---|---|
| FP8 on one RTX 6000 Ada | FP8 tensor cores; one GPU per model copy instead of two | FP8 rounding; `reference` step compares with bf16 | `pplx/fp8.py`, `--fp8` | Built, awaiting the Ada smoke test |
| Fast mode: shorter question branches | 1.84x fewer tokens per question (1.31M → 0.71M) | Full-attention layers only; `fast` step compares with forked | `score(..., mode="fast")` | Built, awaiting the Ada smoke test |
| MLP in chunks of 8,192 tokens | Lower peak memory on long states (needed to fit one 48 GB GPU) | None (per-token operation) | `Scorer(mlp_chunk=8192)` | Built |
| Timing without compilation | A fair estimate: each workload runs twice, the second is used (the first call of a new shape spent ~20 s compiling kernels) | None | `pplx/smoke.py` | Built |
| Keep 10% of clusters instead of 15% | Stage 2 about ⅓ smaller (~0.5M tokens per question in total) | The paper's ablation shows recall levels off above 10% | DecisionRAG navigator | Planned |
| Questions split across GPU jobs, resuming after preemption | Linear in the number of GPUs | None | DecisionRAG navigator | Planned |

## Running on the cluster (Unicorn, partition `lil-interns`)

From `decision_models/` on the cluster, after `git pull`:

```bash
SETUP=$(sbatch --parsable slurm/setup.sub)                                          # install + download (~52 GB), CPU only
sbatch --dependency=afterok:$SETUP --kill-on-invalid-dep=yes slurm/pplx-smoke.sub   # smoke test on 2 x A6000
squeue -u $USER
```

Logs: `logs/pplx-setup-<job>.out` and `logs/pplx-smoke-<job>.out`. Results go to `results/pplx_smoke_<time>.json`.

## What the smoke test checks (`pplx/smoke.py`)

| Step | Pass if |
|---|---|
| `load` | Model loads (prints precision, layers and weights per GPU) |
| `kernels` | Forked scoring with the GPU kernels (flash-linear-attention, varlen FlashAttention) agrees with the Transformers model run with the same attention pattern: mean \|Δp\| < 0.01, max < 0.05 (FP8: < 0.02 and < 0.1, since FP8 turns tiny round-off differences into occasional rounding flips) |
| `smoke` | P(refund) > 0.5 > P(late delivery) on an obvious customer message |
| `needle` | Gold page in the top 5 of 200 titles for at least 5 of the 6 queries |
| `isolation` | Re-asking 29 questions in another subset and order changes P(yes) by less than 0.02 |
| `fast` | Fast mode against forked on the 6 needle workloads (1,200 questions): gold page still in the top 5 for at least 5 of 6, mean \|Δp\| < 0.05; also prints the token counts |
| `timing` | Information only: seconds, tokens/s and peak memory on stage-sized workloads, for forked and fast (each run twice; the second, without kernel compilation, is used), and an estimate per DecisionRAG query |
| `reference` | Only with `--reference old.json`: answers on the same workloads agree with an earlier run (e.g. FP8 against bf16): mean \|Δp\| < 0.02, max < 0.15, needle gold ranks unchanged |

## FP8 on one RTX 6000 Ada (`--fp8`, `pplx/fp8.py`)

The 2 × A6000 bf16 run measured about 1,000–1,400 tokens/s, roughly 15 minutes per DecisionRAG question. The A6000 (Ampere) has no FP8 tensor cores; the RTX 6000 Ada does. With `--fp8`:

- The large projections (attention, Gated DeltaNet in/out, MLP) run as FP8 matrix multiplies: weights quantized at load with one scale per output channel, activations at run time with one scale per token. Everything else (norms, convolutions, the recurrent and attention kernels, embeddings, readout) stays bf16.
- Scales are per token, not per tensor, so a question's answer does not depend on the other questions packed with it (a per-tensor scale would break forked scoring's isolation).
- The model is about 27 GB and fits on one 48 GB card, so each GPU runs its own copy on its own share of the questions instead of two GPUs sharing one copy.

```bash
sbatch slurm/pplx-smoke-ada.sub --reference results/pplx_smoke_<bf16 run>.json
```

## Fast mode (`score(..., mode="fast")`)

pplx adds a 48-token template to every yes/no question, and only the page number differs between candidates: about 85% of the tokens in stage 2. Fast mode is forked scoring with two shortcuts, cutting a branch from ~51 to ~19 tokens and a DecisionRAG question from ~1.31M to ~0.71M tokens (1.84x):

- The question text up to the first digit ("Question 0: Is the information … on Page ") is computed once as part of the shared state.
- Branches end at the readout marker; the 9 chat-template tokens after it are dropped.

Both shortcuts only change the 16 full-attention layers (shared tokens don't see the branch; the marker doesn't see the dropped tokens). The shared part depends only on the question template, so answers still don't depend on the other questions. The smoke test's `fast` step measures the agreement with forked on 1,200 needle questions. Final numbers come from the Jev API; this is for the pplx proof of concept.

`default_partition` is preemptible; resubmit if the job is preempted. CPU tests of the FP8 layer and the scorer paths: `PPLX_TEST_CKPT=<dir with the checkpoint's small files> python -m pytest -q tests` (several directories separated by `:` run each test on every checkpoint, e.g. v1.2 and Flash v1.3).

## If something fails

- **`CUDA available False`** in the log: the PyPI torch build needs a newer NVIDIA driver than the node has. Reinstall with an older CUDA build:
  ```bash
  sbatch --wrap 'TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash pplx/setup.sh' --partition=lil-interns --cpus-per-task=8 --mem=32G --time=01:00:00 --output=logs/pplx-setup-%j.out
  ```
- **`kernels` fails but the other steps pass:** a GPU kernel disagrees with Transformers. Paste the log.
- **"varlen attention returns log-sum-exp: no"** in the setup log: forked scoring still works, but attention over the shared state runs in plain PyTorch (slower).
- **Out of memory:** lower `--budget` (tokens per forward pass, default 16384), passed after the script, e.g. `sbatch slurm/pplx-smoke-ada.sub --budget 8192 ...`.
- **`load` says `FP8 rowwise_emulated`:** this torch build has no rowwise FP8 kernel for the GPU; the same numbers are computed with an extra pass (slightly slower).

## Files

```
env.sh                  paths (WORK_DIR, PPLX_CKPT)
common.py               workloads (stage-shaped, needle questions)
pplx/scorer.py          forked / fast / exact / joint scoring, layers split across GPUs, optional FP8
pplx/fp8.py             FP8 linear layers (per-channel weights, per-token activations)
pplx/smoke.py           cluster smoke test
tests/test_fp8.py       CPU tests: FP8 layer, FP8, fast-mode and chunked-MLP scorer paths
pplx/setup.sh           environment + checkpoint download
slurm/setup.sub         runs pplx/setup.sh (CPU job)
slurm/pplx-smoke.sub    smoke test on 2 x A6000 (bf16)
slurm/pplx-smoke-ada.sub  smoke test on 1 x RTX 6000 Ada (FP8), compared with a bf16 run
slurm/setup-flash.sub   downloads pplx-decider-flash-v1.3 into $PPLX_FLASH_CKPT (same environment)
slurm/pplx-smoke-flash.sub  smoke test of Flash v1.3 on 1 x A6000 (bf16)
results/, logs/         outputs (results are committed, logs are not)
```

**Earlier attempt, not used:** `kev/`, `jev27b/`, `bench.py`, `clients.py`, `compare.py`, `slurm/kev.sub` and `slurm/jev27b.sub` tested Kev-27B and JEV-27B, and both failed to run. They can be deleted.
