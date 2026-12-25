---
name: online-egm-optimization
description: >-
  Zero-downtime online compute optimization workflow combining an orchestrator,
  local implementation workers (e.g. codex-worker), and stateless EGM Goldfish
  reviewers (egm-codebase-details, egm-design, egm-inventive-catalyst). Use when
  optimizing long-running training, data pipelines, or GPU/CPU jobs in real time
  without pausing production runs, iterating on code + real execution logs until
  Goldfish audits return CLEAN.
---

# Online EGM Optimization

Optimize long-running compute jobs (ML training, data extraction, evaluation) **online without pausing production runs**, using a closed loop of **telemetry -> TRIZ architecture -> local worker implementation -> stateless EGM Goldfish audit -> isolated pre-swap gate -> zero-loss checkpoint hot-swap -> live-log re-audit**.

## Core Operating Principles

1. **Never Pause Live Work to Develop or Review**
   - Keep the current stable build running on the compute host while designing, implementing, testing, and auditing Wave `N+1` locally.
   - Only pause production right after a natural checkpoint boundary (e.g. `250`-step save, `~0` lost steps).
2. **Cost-Aware Hot-Swap ("Tagging")**
   - Weigh expected net wall-clock savings against switching cost (restart + memory probe + `torch.compile` warmup, typically `3–5 min`).
   - If Wave `N` alone will immediately hit a secondary bottleneck (e.g., CPU DataLoader wall), **do not pay a wasted swap** — keep production running, build Wave `N+1` in parallel, and perform **one** high-impact swap.
   - Always back up the active checkpoint (`<ckpt>.pre-waveN-stepXXXX.pt`) and verify its step/state before swapping so rollback is instant.
3. **Preserve Mathematical & Recipe Equivalence**
   - Never silently alter effective batch size, loss weighting, RNG/stream ordering, or precision invariants. Every optimization wave must include deterministic numerical parity tests (`atol`/`rtol`) against the baseline.
4. **Strict Command & Watchdog Discipline**
   - Every remote SSH/WSL/container command must carry short connect timeouts (`-o ConnectTimeout=8`), explicit `timeout <sec>`, and `NotificationTimeoutSeconds`. Never leave a remote command unmonitored.

---

## Roles & Subagents

- **Orchestrator (Main Agent)**:
  - Owns bottleneck diagnosis, live telemetry inspection, wave scoping, pre-swap safety gates, checkpoint-boundary hot-swaps, and periodic health checks.
- **Implementation Worker** (e.g. `codex-worker` in the local project directory):
  - Implements each wave locally with explicit file scope, parity requirements, and full local `pytest` verification. Never touches the live remote job.
- **Stateless EGM Goldfish Reviewers** (model is **not hardcoded** — **default to `Gemini Helium (XHigh)`** unless the user explicitly requests another model):
  - **`egm-codebase-details`** (Code Auditor): Pedantic line-by-line check of mathematical parity, sync-free GPU ops, buffer/FD lifetimes, and checkpoint resume compatibility.
  - **`egm-design`** (Systems Critic): Hostile production audit of VRAM/WDDM caps, host RAM/pinned-memory/swap cliffs, `torch.compile`/CUDA-Graph bloat, phase transitions, and worker-recycle stability.
  - **`egm-inventive-catalyst`** (TRIZ Architect): Invoked whenever real profiler/live logs expose a contradiction (e.g., GPU speedup yields zero wall-clock gain; `t_wait_s` is tiny yet GPU is idle) to synthesize the next highest-ROI wave.

---

## Standard Wave Lifecycle

### Step 1: Instrument & Measure First (No Blind Tuning)
Before guessing bottlenecks, ensure the job emits:
- **Zero-sync production telemetry** on logged steps: `t_step_s`, `t_wait_s` (loader wait), and cache hit rate (all host-side `perf_counter` / CPU counters, zero extra CUDA syncs).
- **Opt-in stage profiler** (e.g. `--profile-steps N`, default `0` in production): CUDA-event split (`t_wait_s`, `t_h2d_s`, `t_model_s`, `t_loss_s`, `t_bwd_s`, `t_opt_s`) used only in short `/tmp` smoke tests. Always discard step `0` (compile warmup) and compare active-worker steps vs tail idle-worker steps to spot **CPU scheduling contention** on the main CUDA launch thread.

### Step 2: Diagnose & Architect with TRIZ Goldfish
Feed real execution logs (`train.log`, profiler split, `nvidia-smi`, `free -h`, `ps -eo pid,ni,rss,pcpu`) + relevant source files to **`egm-inventive-catalyst`** (defaulting to `Gemini Helium (XHigh)` unless specified). Split the blueprint into:
- **Wave A**: Highest ROI, smallest diff, exact mathematical parity.
- **Wave B**: Follow-up if a secondary wall (e.g., CPU decode/aug or I/O) remains.

### Step 3: Implement Locally via Worker
Delegate implementation + parity tests to a local worker (`codex-worker`) with:
- Exact file scope, invariants, edge cases, and P0 parity traps called out upfront.
- Requirement to run the full local test suite (`0` failures) before returning.

### Step 4: Pre-Deployment Goldfish Audit Loop (Until `CLEAN`)
Run **`egm-codebase-details`** and **`egm-design`** (defaulting to `Gemini Helium (XHigh)` unless specified) in parallel against the worker's report and modified files:
- If either flags any P0 or P1 defect, patch via a focused follow-up worker and re-audit.
- Do **not** deploy to the compute host until **both** return **`CLEAN`**.

### Step 5: Staged Verification & Mandatory `/tmp` Pre-Swap Gate
1. **Stage without touching live code**: `rsync` to a separate staging directory (e.g. `~/Workspaces/<repo>-waveN/`) and run CPU-only tests (`CUDA_VISIBLE_DEVICES="" python -m pytest ...`) while production keeps running.
2. **Wait for checkpoint boundary**: Schedule a timer right before the next checkpoint save.
3. **Pause, Back Up, and Run `/tmp` Compiled Smoke**:
   - Stop production cleanly right after checkpoint save; copy checkpoint to `<ckpt>.pre-waveN-stepXXXX.pt` and verify its metadata.
   - Run a short compiled GPU smoke test into `/tmp` covering **every heavy phase/mode** (e.g. frozen + unfrozen backbone) with 1–2s background polling of `nvidia-smi` (VRAM, util, W) and `free -m` (RAM, swap).
   - **Pass criteria**:
     - Peak compiled VRAM ≤ hard safety cap (e.g. `<= 13.8 GiB` on 16 GB WDDM, zero spill).
     - Peak host RAM safely below VM/OS limit (`Swap ≈ 0`).
     - Zero post-warmup recompiles (`TORCH_LOGS=recompiles`).
     - Measured steady-state `s/step` improvement justifies the swap.

### Step 6: Hot-Swap & Live-Log Goldfish Re-Audit
1. Sync staging into production, update launch script, and resume from the backed-up/latest checkpoint (`0` lost steps).
2. After `10–30 min` of steady-state live execution (and across at least one worker-recycle or phase-transition boundary when applicable), capture **raw** live logs, `nvidia-smi`, `free -h`, `df -h`, and `ps` worker RSS/CPU.
3. Feed the **raw live logs** back into **`egm-design`** (defaulting to `Gemini Helium (XHigh)` unless specified):
   - If **`CLEAN`**: leave cruising unattended on periodic health-check timers.
   - If a new bottleneck or P0/P1 hazard appears: loop back to Step 2 online without stopping the run.

---

## High-ROI Optimization Checklist (Battle-Tested Patterns)

- **Host CPU / DataLoader Contention**:
  - Pin main/CUDA/autograd/`pin_memory` to dedicated cores (`0..3`, `nice 0`) and confine workers to remaining cores (`4..N`, `os.nice(15)`, `torch.set_num_threads(1)`).
  - Move heavy per-sample CPU image augmentations + `float32` normalization to **sync-free vectorized GPU ops** and transfer `uint8` H2D (`4×` less IPC, pinned RAM, and H2D bandwidth).
  - Bound `prefetch_factor` inversely with microbatch size (`B=1 -> 3`, `B=2 -> 2`, `B>=4 -> 1`) to prevent pinned-RAM cliffs.
  - Bound per-worker open file handles (`lru_max_open`) and recycle workers periodically (`--worker-recycle-steps`) to keep RSS flat.
- **I/O & Codec Bottlenecks (Online Progressive Caching)**:
  - When large lossless media/text files are decoded redundantly across epochs, build a compact, seekable, bit-exact local cache (e.g. `sub-delta + zstd-1` split by needed camera/subset) using a **background builder** (`--nice 19`, `POSIX_FADV_DONTNEED`, atomic `.tmp` -> `fsync` -> `os.replace`, `--min-free-gib` disk guard).
  - Adopt newly cached episodes transparently on LRU miss so live training accelerates continuously with **zero restarts**.
- **GPU & `torch.compile` Efficiency**:
  - Increase homogeneous microbatch size (`B=1 -> 2 -> 4`) with exact sample-weighted gradient/metric accumulation (`b / effective_batch`) and progressive fallback (`4 -> 2 -> 1`) in `probe_memory`.
  - Enable TF32 (`torch.set_float32_matmul_precision("high")`) where appropriate.
  - Set `options={"triton.cudagraphs": False}` under tight VRAM caps or variable microbatch shapes to avoid private CUDA Graph pool bloat while keeping Triton fusion.
  - Eliminate Python `dict` arguments and tiny variable-shape helpers from `torch.compile` boundaries, and replace boolean-mask CUDA-CPU syncs with fixed-shape `scatter_add_` (routing invalid entries to a dummy trash bin).
