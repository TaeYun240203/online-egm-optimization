# Online EGM Optimization (`/online-egm-optimization`)

<p align="center">
  <a href="./README.md">English</a> | <strong>한국어</strong>
</p>

**프로덕션 학습·서빙을 멈추지 않고(Zero-Downtime), 실측 텔레메트리 → TRIZ 아키텍처 → 로컬 워커 구현 → 무상태 Goldfish 감사 → 격리 스모크 게이트 → 원자적 핫스왑 → 실로그 재감사 루프로 컴퓨트 파이프라인을 물리 한계까지 끌어올리는 에이전트 워크플로우 스킬입니다.**

> **EGM (Epistemic Goldfish Method)이란?**  
> 구현 컨텍스트에 오염되지 않은 **무상태(stateless) 적대적 리뷰어 에이전트(Goldfish)**들이 매 웨이브의 코드·시스템 설계·실제 실행 로그를 백지 상태에서 감사해, 최적화 과정에서 흔히 터지는 **수학적 드리프트·OOM·레이스 컨디션·무음 폴백**을 배포 전후로 차단하는 방법론입니다.

---

## 왜 만들었나?

수십~수백 시간짜리 GPU 학습이나 상시 추론 서버를 최적화할 때 흔히 겪는 3가지 문제가 있습니다.

1. **개발·디버깅 때문에 런을 계속 끊어먹는다** → 체크포인트 손실, 워밍업/`torch.compile` 비용 누적, 벽시계 시간 낭비.
2. **추측 기반 튜닝으로 엉뚱한 병목을 고친다** → GPU 커널을 2배 빠르게 했는데 CPU DataLoader나 NVMe I/O 병목 때문에 벽시계 이득이 0%.
3. **빠르게 만들다 조용히 결과가 틀어지거나 몇 시간 뒤 죽는다** → 유효 배치 가중치 왜곡, 부동소수점 누적 순서 드리프트, 메모리 누수, 캐시 스래싱.

`online-egm-optimization`은 이 3가지를 **측정 우선(Measure-First) + 무상태 감사(Goldfish) + 비용 인지 핫스왑(Cost-Aware Tagging)**으로 해결합니다.

---

## 아키텍처 & 웨이브 라이프사이클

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

### 4대 운영 원칙
1. **라이브 작업을 절대 멈추지 않는다 (Never Pause Live Work to Develop or Review)**  
   Wave `N+1`의 설계·구현·단위 테스트·Goldfish 감사는 전부 로컬에서 진행하고, 실제 교체는 자연 체크포인트 경계(또는 원자적 릴리스 심볼릭 링크 스왑)에서 수 초 내에 끝냅니다.
2. **비용 인지 핫스왑 (Cost-Aware "Tagging")**  
   재시작·메모리 프로브·`torch.compile` 비용보다 순 이득이 클 때만 스왑합니다. Wave `N`만 넣으면 곧바로 2차 병목(CPU DataLoader, NVMe 등)에 막힌다면, 라이브를 유지한 채 Wave `N+1`까지 묶어 **한 번의 고임팩트 스왑**으로 교체합니다.
3. **수학적·레시피 동등성 보존 (Bit/Metric Parity)**  
   유효 배치 크기, 손실 가중치, RNG/스트림 순서, 출력 토큰/logprob을 조용히 바꾸는 최적화는 금지합니다. 모든 웨이브는 결정론적 동등성 테스트(`atol`/`rtol` 또는 토큰·logprob 일치)를 통과해야 합니다.
4. **무상태 Goldfish 이중 게이트 (Pre-Deploy + Live-Log Re-Audit)**  
   배포 전 `egm-codebase-details`(코드·수학·동기화·수명)와 `egm-design`(VRAM/RAM/스왑/열/롤백)이 모두 `CLEAN`일 때만 배포하고, 10–30분 정상 운전 뒤 원시 실행 로그를 다시 `egm-design`에 넣어 재감사합니다.

---

## 실전 적용 사례 (Battle-Tested Case Studies)

### 사례 1. RealityView4DGS — 100k-Step 4D Gaussian Splatting 무중단 온라인 학습 최적화
* **환경**: 단일 RTX 5080 16 GB WDDM GPU (Windows/WSL2), 100k-step 다단계(Phase A→B→C→D) 학습, 대용량 무손실 멀티뷰 FFV1/이미지 디코딩.
* **초기 병목**: 16 GB WDDM VRAM 상한 + CPU DataLoader/FFV1 디코딩 경합 + 디스크 I/O 병목 (초기 Phase A `19.83 s/step` / Phase B `17.62 s/step` → 100k 기준 **약 510시간 / ~21일** 소요 예상; 1차 최적화 Wave 1.5–2.2의 `~4.1–4.3 s/step`에서도 **약 110시간 / ~4.6일** 소요).
* **모델 구성**:
  - **오케스트레이터 (Orchestrator)**: `Gemini Neon (High)` (Antigravity)
  - **구현 워커 (Worker)**: `GPT 6.2 Sol` (`codex-worker` — 일반 웨이브 `--effort medium`, 고난도 디버깅/설계 `--effort high`, 단순 작업 `--effort low`)
  - **무상태 금붕어 감사 (Goldfish Reviewers)**: `Gemini Hydrogen (High)` (`egm-codebase-details`, `egm-design`, `egm-inventive-catalyst`; *이후 오프라인 A/B 벤치마크를 거쳐 기본 금붕어 모델을 `Gemini Helium (XHigh)`로 표준화*)

| 단계 / 지표 (RTX 5080 16 GB WDDM) | 초기 기준선 | 중간 (Wave 1.5–2.2) | 최종 (Wave 3–4 온라인 캐싱) | 단축 배수 |
|---|---:|---:|---:|---:|
| 사전 데이터셋 추출 | 약 51시간 | — | **4시간 37분** | **~11×** |
| Phase B 스텝 시간 (DINOv3 언프리즈) | `17.62 s/step` | `4.26 s/step` | **`1.62 s/step`** (`t_wait = 0.8 ms`) | **10.9×** |
| Phase C 스텝 시간 (정상 상태) | `19.83 s/step` | `4.1–4.3 s/step` | **`1.40 s/step`** (`t_wait = 1.0 ms`) | **14.2×** |
| 100k 스텝 예상 벽시계 시간 | **약 510시간 (~21일)** | 약 110시간 (~4.6일) | **약 42–45시간 (~1.8일)** | **~11–12× (약 19일 단축)** |

* **온라인 적용 방식**:
  - 본학습을 중단하지 않고 로컬 구현·Goldfish 감사를 돌린 뒤, 모든 고부하 Phase를 `/tmp` 컴파일 스모크 게이트로 검증하고 체크포인트 백업(`<ckpt>.pre-waveN-stepXXXX.pt`) 후 자연 체크포인트 경계에서 **0-step 손실 핫스왑** 및 **재컴파일 0건** 유지 (`7.89 GiB` VRAM, `4.9 GiB` WSL2 RAM).
  - 이 과정에서 검증된 패턴들이 현재 [`SKILL.md`](./SKILL.md)의 **High-ROI Optimization Checklist** 원형이 되었습니다.
* **적용된 주요 최적화**:
  - **CPU/DataLoader 경합 해소**: 메인/CUDA/autograd 스레드 코어 피닝(`0..3`, `nice 0`) 및 워커 격리(`4..N`, `nice 15`, `torch.set_num_threads(1)`), CPU 증강·`float32` 정규화를 동기화 없는 GPU 벡터 연산으로 이동해 `uint8` H2D 전송(`4×` IPC/핀닝 RAM/대역폭 절감), `prefetch_factor` 마이크로배치 반비례 제한, `lru_max_open` + `--worker-recycle-steps`로 RSS 평탄화.
  - **무중단 온라인 점진적 캐싱 (Online Progressive Caching)**: 백그라운드 빌더(`--nice 19`, `POSIX_FADV_DONTNEED`, `.tmp → fsync → os.replace`, `--min-free-gib` 가드)가 무손실 비트 동일 `sub-delta + zstd-1` 탐색 가능 캐시를 생성하면, 실행 중인 학습이 LRU 미스 시 투명하게 채택해 **재시작 0회로 학습 속도가 실시간 가속**.
  - **16 GB WDDM 제약 하 `torch.compile` 최적화**: 균일 마이크로배치 확장(`B=1 → 2 → 4`, 정확한 샘플 가중 그래디언트 누적 `b / effective_batch` + 자동 폴백 `4 → 2 → 1`), `options={"triton.cudagraphs": False}`로 CUDA Graph 풀 폭증 차단(Triton 퓨전 유지), `dict` 인자·불리언 마스크 CUDA-CPU 동기화 제거(`scatter_add_`).

---

### 사례 2. TurboKingfisher (`Qwen4-bc250`) — 16 GB AMD BC-250에서 Qwen4-35B-A3B 70 tok/s 서빙 엔진
* **환경**: AMD BC-250 (`gfx1013` RDNA2, 40 CU @ 1000 MHz / 700 mV, **16 GB 통합 GDDR6**, PCIe 2.0 x2 NVMe `797.5 MB/s`), `Qwen4-35B-A3B-Heretic-SMX3_XL` (`28.8 GB` GGUF: 30 DeltaNet + 10 Full Attn + 20B N-gram PLE).
* **제약**: `GTT ≤ 12.25 GiB`, `MemAvailable ≥ 1.25 GiB`, `VRAM ≤ 0.48 GiB`, **출력 토큰·logprob v1과 100% 비트 동일성 유지**.
* **모델 구성**:
  - **Phase 1 (아키텍처 설계 & v1 기준선)**:
    - **오케스트레이터**: `Gemini Neon (High)` (Antigravity)
    - **구현 워커**: `GPT 6.2 Sol` (`codex-worker`, `--effort medium` / `high`)
    - **무상태 금붕어 감사**: `Gemini Helium (XHigh)` (`egm-design`, `egm-codebase-details`, `egm-implementation-readiness`, `egm-zoom-out` — 4/4 CLEAN)
  - **Phase 2 (24개 웨이브 Vulkan 셰이더·엔진 최적화, 약 50시간)**:
    - **오케스트레이터 & 구현**: `Claude Opus 5.6` (Claude Code)
    - **무상태 금붕어 감사**: `Claude Opus 5.6` 무상태 서브에이전트 (`egm-codebase-details`, `egm-design`, `egm-inventive-catalyst`)로 매 웨이브 배포 전 감사 + 실로그 재감사 수행
* **온라인 적용 방식**:
  - 약 50시간, **24개 웨이브**에 걸쳐 `llama.cpp` 포크(`+14,841 / -1,663줄`, 117개 파일, **Vulkan GLSL 셰이더 43개**)를 반복 최적화.
  - 매 웨이브마다 **배포 전 코드·설계 Goldfish 감사 → 게이트 5종(`parity`, `perf`, `ctx-stress`, `quality42`, `reuse`) → 원자적 릴리스 심볼릭 링크 스왑(`releases/current`) → 상용 실로그 재감사** 수행.

| 지표 (`bc-250`, 40 CU @ 1000 MHz) | v1 (Phase 1) | w24 (최종) | 향상 배수 |
|---|---:|---:|---:|
| 짧은 문맥 디코드 (`perf`, `fast_4k`) | 21.0 tok/s | **70.5 tok/s** | **3.35×** |
| 긴 문맥 디코드 (`dsh_16k`) | 20.4 tok/s | **63.5 tok/s** | **3.12×** |
| `quality42` 디코드 (50요청 평균) | 23.8 tok/s (`42.8 ms/tok`) | **77.3 tok/s (`13.09 ms/tok`)** | **3.25×** |
| 긴 문맥 프리필 (`dsh_16k`, 12k 토큰) | 94.0 tok/s | **551.0 tok/s** | **5.86×** |
| 품질 (`quality42` B / C / 툴콜) | 0.90 / 0.40 / 1.00 | **완전 동일** (토큰·logprob 일치) | — |

* **웨이브별 핵심 돌파구**:
  - **GPU 시간 `32.5 ms → 11.94 ms` (−63%)**: 인-그래프 낙관적 MoE 조회(`moe_lookup.comp`, 40층 CPU-GPU 동기화 `7.2 ms` 제거), 43개 커스텀 Vulkan 셰이더(`gdn_step`, `attn_prep`, `flash_attn_rows`, `mul_mat_vec_hc_13_*`, 2단계 LM head `logits_max_*`), 13-bit HC 패킹, RADV 경량 compute barrier, 그래프 재제출(`2,134 → 590` 배리어 묶음).
  - **NVMe 미스 대기 `8.65 ms → 0.49 ms` (−94%)**: 계산/업로드 버퍼 축소 + 라우터 `f32 → bf16` 무손실 변환으로 MoE 캐시 확장(`9,216 → 10,272 MiB`), GTT 밖 회수 가능 RAM을 밀려난 전문가용 **2차 페이지 캐시(`mincore()` + 유휴 프리페치)**로 활용.
  - **프리필 `94 → 551 tok/s`**: `-ub 512 -b 2048` + 4-ubatch 대각선 병합 + 캐시 끝 빌려주기(`LEND`) + 대형 타일 `mul_mm_columns` + 프롬프트 체크포인트 재사용 → **GPU 88–91%, NVMe 93–95% 물리 한계 도달**.
* **Goldfish 감사가 배포 전에 잡아낸 실제 P0/P1 결함 예시**:
  - `Wave 1 (P0)`: 조회 대기가 2초를 넘으면 기록해 둔 디스패치 최대 99개가 미제출되어 출력이 깨지는 버그 차단 → 멈춤 주입 동등성 테스트 추가.
  - `w8`: RADV `precise`가 `dot()`에 걸려 4-곱 덧셈 순서가 뒤집히는 비트 드리프트 포착 → 명시적 누적 순서로 수정.
  - `w17`: 합친 norm 셰이더가 32-lane 순서로 더해 원래 64-lane 셰이더와 비트가 어긋나는 문제 포착.
  - `w24`: 유휴 시간 커널 페이지 회수로 적응형 캐시 한도가 `0`으로 붕괴해 4,000토큰 동안 회복 못 하는 문제 포착.

---

## 설치 및 사용법

이 레포는 **Agent Skill (`SKILL.md`)** 포맷을 따릅니다. 사용하는 에이전트 환경의 스킬 디렉터리에 클론하세요.

```bash
# Antigravity / Gemini CLI (전역 스킬)
git clone https://github.com/TaeYun240203/online-egm-optimization.git \
  ~/.gemini/config/skills/online-egm-optimization

# 또는 프로젝트 로컬 스킬
git clone https://github.com/TaeYun240203/online-egm-optimization.git \
  .agents/skills/online-egm-optimization
```

### 권장 서브에이전트 구성
* **Orchestrator (Main Agent)**: 병목 진단, 라이브 텔레메트리 수집, 웨이브 스코핑, 프리-스왑 게이트, 핫스왑 및 헬스체크 관리.
* **Implementation Worker** (예: `codex-worker`, `claude-worker`): 로컬 워크스페이스에서 코드 구현 + 동등성/단위 테스트 실행 (라이브 호스트 비접촉).
* **Stateless EGM Goldfish Reviewers**:
  - `egm-codebase-details`: 수학적 동등성, 동기화 누락, 버퍼/FD 수명, 체크포인트 호환성 코드 감사.
  - `egm-design`: VRAM/RAM/스왑/열/크래시/롤백 시스템 감사 및 배포 후 실로그 재감사.
  - `egm-inventive-catalyst`: 프로파일러와 실로그에서 모순(예: GPU 가속했는데 벽시계 변화 없음)이 발견될 때 TRIZ 기반 다음 웨이브 설계.

### 실행 예시
```text
/online-egm-optimization 현재 돌아가는 학습(또는 서빙) 프로세스를 멈추지 말고
실측 프로파일 기반으로 다음 최적화 Wave를 설계·구현·감사·핫스왑해 줘.
```

---

## 디렉터리 구조

```text
.
├── README.md       # 영문 문서 (English)
├── README.ko.md    # 한국어 문서
├── SKILL.md        # 6단계 온라인 EGM 최적화 절차 및 체크리스트
└── LICENSE         # MIT License
```

## License
MIT
