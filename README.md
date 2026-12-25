# Online EGM Optimization (`/online-egm-optimization`)

<p align="center">
  <strong>English</strong> | <a href="./README.ko.md">한국어</a>
</p>

**A zero-downtime agentic optimization workflow for long-running ML training, data pipelines, and GPU/CPU serving engines.**  
It runs a closed loop of **live telemetry → TRIZ architecture → local worker implementation → stateless EGM Goldfish audit → isolated pre-swap gate → atomic hot-swap → live-log re-audit**, pushing compute pipelines toward their hardware roofline without pausing production or sacrificing numerical parity.

> **What is EGM (Epistemic Goldfish Method)?**  
> Stateless adversarial reviewer agents ("Goldfish") with zero prior implementation bias audit every wave's code, system design, and raw live execution logs from a clean slate—catching silent mathematical drift, OOM cliffs, race conditions, and silent fallbacks *before* and *after* deployment.

---

## Why This Workflow?

Optimizing multi-day GPU training jobs or always-on inference servers usually breaks down in three ways:

1. **Stopping production to develop and debug** wastes wall-clock hours, loses checkpoint progress, and repeatedly pays cold-start / `torch.compile` warmup costs.
2. **Guesswork tuning hits the wrong bottleneck**—e.g., making a GPU kernel 2× faster with 0% wall-clock gain because CPU DataLoader contention or NVMe I/O is the real wall.
3. **Speedups silently break correctness or stability**—skewed effective batch weighting, floating-point reduction-order drift, memory leaks, or cache thrashing hours later.

`online-egm-optimization` solves all three via **Measure-First Profiling**, **Stateless Goldfish Audits**, and **Cost-Aware Hot-Swapping ("Tagging")**.

---

## Architecture & Wave Lifecycle

```mermaid
flowchart LR
    Live["Live Production Run<br/>(Training / Serving)<br/>Zero-sync Telemetry"] -->|"Raw logs + Profiler"| TRIZ["TRIZ Architect<br/>(egm-inventive-catalyst)<br/>Wave N+1 Blueprint"]
    TRIZ -->|"Scoped spec + Parity contract"| Worker["Local Implementation Worker<br/>(codex-worker / claude-worker)<br/>Code + Unit/Parity Tests"]
    Worker -->|"Modified files + Test report"| Audit["Stateless Goldfish Audit<br/>egm-codebase-details + egm-design"]
    Audit -->|"P0 / P1 found"| Worker
    Audit -->|"Both CLEAN"| Gate["Isolated Pre-Swap Gate<br/>Staging + /tmp Smoke + Bounds"]
    Gate -->|"Natural boundary / Atomic swap"| Live
    Live -->|"10-30 min steady-state logs"| ReAudit["Live-Log Goldfish Re-Audit<br/>(egm-design)"]
    ReAudit -->|"CLEAN -> Cruise"| Live
    ReAudit -->|"Next bottleneck"| TRIZ
```

### Core Operating Principles
1. **Never Pause Live Work to Develop or Review**  
   Keep production running while designing, implementing, unit-testing, and Goldfish-auditing Wave `N+1` locally. Swap only at a natural checkpoint boundary or via atomic release-symlink swap.
2. **Cost-Aware Hot-Swap ("Tagging")**  
   Weigh net wall-clock savings against switching overhead (restart + memory probe + compile warmup). If Wave `N` alone immediately hits a secondary bottleneck, keep production running, build Wave `N+1` in parallel, and perform **one** high-impact swap.
3. **Preserve Mathematical & Recipe Equivalence**  
   Never silently alter effective batch size, loss weighting, RNG/stream ordering, or output tokens/logprobs. Every wave requires deterministic parity tests (`atol`/`rtol` or bit/logprob equality).
4. **Dual Stateless Goldfish Gate (Pre-Deploy + Live-Log Re-Audit)**  
   Deploy only when both `egm-codebase-details` (parity, sync-free ops, buffer/FD lifetimes) and `egm-design` (VRAM/RAM/swap/thermal/rollback safety) return `CLEAN`. After 10–30 min of live steady-state execution, feed raw live logs back into `egm-design` for re-audit.

---

## Battle-Tested Case Studies

### Case Study 1: RealityView4DGS — Zero-Downtime 100k-Step 4D Gaussian Splatting Training
* **Environment**: Single 16 GB WDDM GPU (Windows/WSL2), 60+ hour unattended 100k-step multi-phase training (Phase A → B → C → D), heavy lossless multi-view image decoding.
* **Initial Bottleneck**: Tight 16 GB WDDM VRAM cap + CPU DataLoader/image-decode contention + 9p/disk I/O wall (Stage 1 v2.1 Gate 2 baseline `2.165 s/step`, Phase A `6.84 GiB` / Phase B `7.37 GiB` VRAM).
* **How Online EGM Was Applied**:
  - Developed and Goldfish-audited every wave locally while training kept running, validated every heavy phase in an isolated `/tmp` compiled GPU smoke test, backed up checkpoints (`<ckpt>.pre-waveN-stepXXXX.pt`), and hot-swapped right after checkpoint saves with **0 lost steps**.
  - The patterns battle-tested here became the **High-ROI Optimization Checklist** built into [`SKILL.md`](./SKILL.md).
* **Key Optimizations**:
  - **Host CPU / DataLoader Contention**: Pinned main/CUDA/autograd threads to dedicated cores (`0..3`, `nice 0`) and confined workers to `4..N` (`nice 15`, `torch.set_num_threads(1)`); moved per-sample CPU augmentations + `float32` normalization to sync-free vectorized GPU ops (`uint8` H2D, `4×` less IPC, pinned RAM, and H2D bandwidth); bounded `prefetch_factor` inversely with microbatch size; kept RSS flat with `lru_max_open` + periodic `--worker-recycle-steps`.
  - **Online Progressive Caching**: Background builder (`--nice 19`, `POSIX_FADV_DONTNEED`, atomic `.tmp → fsync → os.replace`, `--min-free-gib` guard) generated seekable, bit-exact `sub-delta + zstd-1` caches adopted transparently on LRU miss for continuous live speedup with **zero restarts**.
  - **GPU & `torch.compile` Under 16 GB WDDM**: Scaled homogeneous microbatch size (`B=1 → 2 → 4`) with exact sample-weighted gradient accumulation (`b / effective_batch`) and progressive fallback (`4 → 2 → 1`); set `options={"triton.cudagraphs": False}` to prevent private CUDA Graph pool bloat while keeping Triton fusion; eliminated Python `dict` and boolean-mask CUDA-CPU syncs via fixed-shape `scatter_add_`.

---

### Case Study 2: TurboKingfisher (`Qwen4-bc250`) — 70 tok/s Qwen4-35B-A3B Serving on a 16 GB AMD BC-250
* **Environment**: AMD BC-250 (`gfx1013` RDNA2, 40 CU @ 1000 MHz / 700 mV, **16 GB unified GDDR6**, PCIe 2.0 x2 NVMe `797.5 MB/s`), serving `Qwen4-35B-A3B-Heretic-SMX3_XL` (`28.8 GB` GGUF: 30 DeltaNet + 10 Full Attention + 20B N-gram PLE).
* **Hard Constraints**: `GTT ≤ 12.25 GiB`, `MemAvailable ≥ 1.25 GiB`, `VRAM ≤ 0.48 GiB`, and **100% token & logprob parity** against v1.
* **How Online EGM Was Applied**:
  - Iterated across **24 waves (~50 hours)** on a `llama.cpp` fork (`+14,841 / -1,663` lines across 117 files, including **43 custom/modified Vulkan GLSL shaders**).
  - Every promoted release passed **pre-deployment Goldfish code + design audits → 5-gate verification (`parity`, `perf`, `ctx-stress`, `quality42`, `reuse`) → atomic release symlink swap (`releases/current`) → live-log Goldfish re-audit**.

| Metric (`bc-250`, 40 CU @ 1000 MHz) | v1 (Phase 1) | w24 (Final) | Speedup |
|---|---:|---:|---:|
| Short-context decode (`perf`, `fast_4k`) | 21.0 tok/s | **70.5 tok/s** | **3.35×** |
| Long-context decode (`dsh_16k`) | 20.4 tok/s | **63.5 tok/s** | **3.12×** |
| `quality42` decode (50-request average) | 23.8 tok/s (`42.8 ms/tok`) | **77.3 tok/s (`13.09 ms/tok`)** | **3.25×** |
| Long-context prefill (`dsh_16k`, 12k tokens) | 94.0 tok/s | **551.0 tok/s** | **5.86×** |
| Quality (`quality42` Bucket B / C / Tool Calls) | 0.90 / 0.40 / 1.00 | **Identical** (token & logprob match) | — |

* **Key Wave Breakthroughs**:
  - **GPU time `32.5 ms → 11.94 ms` (−63%)**: Optimistic in-graph MoE lookup (`moe_lookup.comp`, eliminating 40/tok CPU-GPU syncs = `7.2 ms`), 43 Vulkan GLSL shaders (`gdn_step`, `attn_prep`, `flash_attn_rows`, `mul_mat_vec_hc_13_*`, 2-stage LM head `logits_max_*`), 13-bit HC packing, lightweight RADV compute barriers, and graph replay (`2,134 → 590` barrier groups).
  - **NVMe miss wait `8.65 ms → 0.49 ms` (−94%)**: Shrunk compute/upload buffers + lossless `f32 → bf16` router weights to expand MoE cache (`9,216 → 10,272 MiB`), and turned reclaimable Linux page cache outside GTT into a **secondary L2 evicted-expert tier** (`mincore()` + idle NVMe prefetch).
  - **Prefill `94 → 551 tok/s`**: `-ub 512 -b 2048` + 4 merged ubatches with diagonal scheduling + cache tail lending (`LEND`) + large-tile `mul_mm_columns` + prompt checkpoint reuse → **88–91% GPU and 93–95% NVMe saturation**.
* **Real P0/P1 Bugs Caught by Goldfish Audits Before Production**:
  - `Wave 1 (P0)`: A >2s lookup wait silently dropped up to 99 recorded dispatches (corrupting outputs)—caught before deploy and covered with a stall-injection parity test.
  - `w8`: RADV `precise` on `dot()` reversed 4-mul accumulation order (bit drift)—fixed with explicit accumulation order.
  - `w17`: Fused norm shader accumulated in 32-lane order instead of the original 64-lane order—caught and fixed.
  - `w24`: Idle OS page reclamation collapsed the adaptive evicted-expert budget to ~0 for ~4,000 tokens—caught and bounded.

---

## Installation & Usage

This repository follows the **Agent Skill (`SKILL.md`)** format. Clone it into your agent's skills directory:

```bash
# Antigravity / Gemini CLI (global skill)
git clone https://github.com/TaeYun240203/online-egm-optimization.git \
  ~/.gemini/config/skills/online-egm-optimization

# Or project-local skill
git clone https://github.com/TaeYun240203/online-egm-optimization.git \
  .agents/skills/online-egm-optimization
```

### Recommended Subagent Roles
* **Orchestrator (Main Agent)**: Bottleneck diagnosis, live telemetry inspection, wave scoping, pre-swap safety gates, atomic hot-swaps, and health checks.
* **Implementation Worker** (e.g. `codex-worker`, `claude-worker`): Local code implementation + unit/parity tests (never touches live production).
* **Stateless EGM Goldfish Reviewers**:
  - `egm-codebase-details`: Line-by-line audit of mathematical parity, sync-free GPU ops, buffer/FD lifetimes, and checkpoint compatibility.
  - `egm-design`: Hostile production audit of VRAM/RAM/swap/thermal limits, phase transitions, rollback safety, and post-deploy live logs.
  - `egm-inventive-catalyst`: TRIZ architect invoked when profiler/live logs expose a contradiction to synthesize the next highest-ROI wave.

### Example Prompt
```text
/online-egm-optimization Keep the current training/serving job running.
Profile the live bottleneck, design and implement Wave N+1 locally,
audit with Goldfish until CLEAN, run an isolated pre-swap gate, and hot-swap cleanly.
```

---

## Repository Structure

```text
.
├── README.md       # English documentation
├── README.ko.md    # Korean documentation (한국어)
├── SKILL.md        # 6-step Online EGM Optimization skill instructions & checklist
└── LICENSE         # MIT License
```

## License
MIT
