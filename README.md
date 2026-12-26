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
* **Environment**: Single RTX 5080 16 GB WDDM GPU (Windows/WSL2), 100k-step multi-phase training (Phase A → B → C → D), heavy lossless multi-view FFV1/image decoding.
* **Initial Bottleneck**: Tight 16 GB WDDM VRAM cap + CPU DataLoader/FFV1 decoding contention + disk I/O wall (`19.83 s/step` Phase A / `17.62 s/step` Phase B → **~510 hours / ~21 days** projected for 100k steps; even after early Wave 1.5–2.2 fixes at `~4.1–4.3 s/step`, 100k steps still took **~110 hours / ~4.6 days**).
* **Model Setup**:
  - **Orchestrator**: `Gemini Neon (High)` (Antigravity)
  - **Implementation Worker**: `GPT 6.2 Sol` via `codex-worker` (`--effort medium` for typical waves, `--effort high` for complex debugging/design, `--effort low` for routine checks)
  - **Stateless Goldfish Reviewers** (`egm-codebase-details`, `egm-design`, `egm-inventive-catalyst`): `Gemini Hydrogen (High)` during the live 100k run *(subsequently A/B benchmarked and standardized on `Gemini Helium (XHigh)`)*

| Stage / Metric (RTX 5080 16 GB WDDM) | Initial Baseline | Mid-Wave (Wave 1.5–2.2) | Final (Wave 3–4 Online Caching) | Speedup |
|---|---:|---:|---:|---:|
| Pre-training dataset extraction | ~51 hours | — | **4h 37m** | **~11×** |
| Phase B step time (DINOv3 unfrozen) | `17.62 s/step` | `4.26 s/step` | **`1.62 s/step`** (`t_wait = 0.8 ms`) | **10.9×** |
| Phase C step time (steady-state) | `19.83 s/step` | `4.1–4.3 s/step` | **`1.40 s/step`** (`t_wait = 1.0 ms`) | **14.2×** |
| Projected 100k-step wall-clock | **~510 h (~21 days)** | ~110 h (~4.6 days) | **~42–45 h (~1.8 days)** | **~11–12× (~19 days saved)** |

* **How Online EGM Was Applied**:
  - Developed and Goldfish-audited every wave locally while training kept running, validated every heavy phase in an isolated `/tmp` compiled GPU smoke test, backed up checkpoints (`<ckpt>.pre-waveN-stepXXXX.pt`), and hot-swapped right after checkpoint saves with **0 lost steps** and **0 post-warmup recompiles** (`7.89 GiB` VRAM, `4.9 GiB` WSL2 RAM).
  - The patterns battle-tested here became the **High-ROI Optimization Checklist** built into [`SKILL.md`](./SKILL.md).
* **Key Optimizations**:
  - **Host CPU / DataLoader Contention**: Pinned main/CUDA/autograd threads to dedicated cores (`0..3`, `nice 0`) and confined workers to `4..N` (`nice 15`, `torch.set_num_threads(1)`); moved per-sample CPU augmentations + `float32` normalization to sync-free vectorized GPU ops (`uint8` H2D, `4×` less IPC, pinned RAM, and H2D bandwidth); bounded `prefetch_factor` inversely with microbatch size; kept RSS flat with `lru_max_open` + periodic `--worker-recycle-steps`.
  - **Online Progressive Caching**: Background builder (`--nice 19`, `POSIX_FADV_DONTNEED`, atomic `.tmp → fsync → os.replace`, `--min-free-gib` guard) generated seekable, bit-exact `sub-delta + zstd-1` caches adopted transparently on LRU miss for continuous live speedup with **zero restarts**.
  - **GPU & `torch.compile` Under 16 GB WDDM**: Scaled homogeneous microbatch size (`B=1 → 2 → 4`) with exact sample-weighted gradient accumulation (`b / effective_batch`) and progressive fallback (`4 → 2 → 1`); set `options={"triton.cudagraphs": False}` to prevent private CUDA Graph pool bloat while keeping Triton fusion; eliminated Python `dict` and boolean-mask CUDA-CPU syncs via fixed-shape `scatter_add_`.

---

### Case Study 2: TurboKingfisher (`Qwen4-bc250`) — 70 tok/s Qwen4-35B-A3B Serving on a 16 GB AMD BC-250
* **Environment**: AMD BC-250 (`gfx1013` RDNA2, 40 CU @ 1000 MHz / 700 mV, **16 GB unified GDDR6**, PCIe 2.0 x2 NVMe `797.5 MB/s`), serving `Qwen4-35B-A3B-Heretic-SMX3_XL` (`28.8 GB` GGUF: 30 DeltaNet + 10 Full Attention + 20B N-gram PLE).
* **Hard Constraints**: `GTT ≤ 12.25 GiB`, `MemAvailable ≥ 1.25 GiB`, `VRAM ≤ 0.48 GiB`, and **100% token & logprob parity** against v1.
* **Model Setup**:
  - **Phase 1 (Architecture Design & v1 Baseline)**:
    - **Orchestrator**: `Gemini Neon (High)` (Antigravity)
    - **Implementation Worker**: `GPT 6.2 Sol` (`codex-worker`, `--effort medium` / `high`)
    - **Stateless Goldfish Reviewers**: `Gemini Helium (XHigh)` (`egm-design`, `egm-codebase-details`, `egm-implementation-readiness`, `egm-zoom-out` — 4/4 CLEAN)
  - **Phase 2 (24-Wave Vulkan Shader & Engine Optimization, ~50 hours)**:
    - **Orchestrator & Implementation**: `Claude Opus 5.6` (Claude Code)
    - **Stateless Goldfish Reviewers**: `Claude Opus 5.6` stateless subagents (`egm-codebase-details`, `egm-design`, `egm-inventive-catalyst`) for every pre-deploy and live-log audit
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
