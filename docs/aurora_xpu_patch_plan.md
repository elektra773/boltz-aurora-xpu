# Aurora XPU Compatibility Patch Plan

## Goal

Run Boltz-2 inference on Aurora Intel Data Center GPU Max hardware through PyTorch `xpu`, while preserving existing CPU and CUDA behavior.

This plan is intentionally scoped to inference first. Training support can follow once the inference path is stable on Aurora.

## Current Blockers

### 1. CLI and launcher only model `gpu`, `cpu`, and `tpu`

`src/boltz/main.py` exposes `--accelerator` as `["gpu", "cpu", "tpu"]` and forwards that directly into PyTorch Lightning `Trainer(...)`.

Impact:
- There is no first-class path for `xpu`.
- On Aurora, `gpu` does not imply CUDA and may not map cleanly to Intel GPU support.

### 2. Hardcoded CUDA AMP contexts in the live inference path

The codebase uses `torch.autocast("cuda", enabled=False)` and `torch.cuda.amp.autocast(enabled=False)` in multiple inference-critical modules, including:

- `src/boltz/model/models/boltz2.py`
- `src/boltz/model/layers/pairformer.py`
- `src/boltz/model/layers/attention.py`
- `src/boltz/model/layers/attentionv2.py`
- `src/boltz/model/modules/diffusionv2.py`
- `src/boltz/model/modules/diffusion.py`
- `src/boltz/model/modules/encodersv2.py`
- `src/boltz/model/modules/trunkv2.py`
- `src/boltz/model/loss/confidencev2.py`
- `src/boltz/model/loss/distogramv2.py`
- `src/boltz/model/loss/bfactor.py`
- `src/boltz/model/layers/triangular_attention/primitives.py`

Impact:
- These paths assume CUDA exists even when kernels are disabled.
- Aurora guidance for PyTorch explicitly expects `torch.xpu` instead of `torch.cuda`.

### 3. CUDA-specific kernel gating

`Boltz1.setup()` and `Boltz2.setup()` gate kernels using `torch.cuda.is_available()` plus CUDA compute capability checks.

Impact:
- On Aurora, NVIDIA-only kernels should be disabled by policy.
- Current gating is tied to CUDA visibility rather than backend capability.

### 4. CUDA-only cleanup and default tensor-device assumptions

There are direct `torch.cuda.empty_cache()` calls and fallback tensors created on `"cuda"` when available.

Impact:
- These are not fatal conceptually, but they block a clean `xpu` execution path.

### 5. Tests and profiling are CUDA-only

The profiling helpers and kernel tests are explicitly written for CUDA.

Impact:
- They cannot validate Aurora readiness.
- They should be split into backend-agnostic smoke tests plus optional CUDA-only benchmarks.

## Patch Strategy

## Phase 0: Establish the Aurora target environment

Target the Aurora software stack documented by ALCF:

- `module load frameworks`
- Use PyTorch with Intel GPU support through `xpu`
- Keep `intel_extension_for_pytorch` optional, because ALCF notes much of the functionality is upstreaming into PyTorch

Reference material:
- ALCF PyTorch on Aurora: <https://docs.alcf.anl.gov/aurora/data-science/frameworks/pytorch/>
- Aurora containers note showing XPU wheels: <https://docs.alcf.anl.gov/aurora/containers/containers/>

Deliverable:
- A short Aurora runbook committed under `docs/` or `scripts/aurora/`

## Phase 1: Add backend-aware device utilities

Create a small utility module, for example:

- `src/boltz/utils/device.py`

Responsibilities:

- normalize user-facing accelerator strings
- expose helpers such as:
  - `get_runtime_device_type()`
  - `is_cuda_device()`
  - `is_xpu_device()`
  - `empty_backend_cache()`
  - `autocast_disabled_context(device_type)`
- centralize backend-specific checks so model code stops importing `torch.cuda` semantics directly

Recommended behavior:

- accepted CLI accelerators: `cpu`, `cuda`, `gpu`, `xpu`, `tpu`
- map `gpu` to:
  - `cuda` if `torch.cuda.is_available()`
  - `xpu` if `torch.xpu.is_available()` and CUDA is absent
- fail fast with a helpful message if `gpu` is requested but neither backend exists

## Phase 2: Replace hardcoded CUDA AMP usage

Patch all live model/inference paths to use backend-aware autocast disabling instead of literal `"cuda"`.

Suggested replacement pattern:

```python
from boltz.utils.device import autocast_disabled_context

with autocast_disabled_context(tensor_or_module_device):
    ...
```

Implementation notes:

- For code already forcing FP32 math, preserve the current behavior by disabling autocast on the active backend.
- Replace `torch.cuda.amp.autocast(enabled=False)` with `torch.amp.autocast(device_type=device_type, enabled=False)` where supported, or a no-op fallback context manager.
- Prefer deriving the device type from tensors or module parameters instead of global availability checks.

Priority files:

- `src/boltz/model/models/boltz2.py`
- `src/boltz/model/layers/pairformer.py`
- `src/boltz/model/layers/attention.py`
- `src/boltz/model/layers/attentionv2.py`
- `src/boltz/model/modules/diffusionv2.py`
- `src/boltz/model/modules/encodersv2.py`
- `src/boltz/model/modules/trunkv2.py`
- `src/boltz/model/loss/confidencev2.py`

## Phase 3: Make inference launcher XPU-aware

Patch `src/boltz/main.py` to:

- accept `xpu` as an accelerator choice
- optionally accept `cuda` explicitly for clarity
- normalize `gpu` to the available backend
- disable NVIDIA-specific kernels automatically on non-CUDA backends

Recommended CLI behavior:

- `--accelerator xpu` for Aurora Intel GPUs
- `--accelerator cpu` for CPU fallback
- `--accelerator gpu` keeps convenience behavior and auto-selects `cuda` or `xpu`

Open question to resolve during implementation:

- whether current `pytorch-lightning==2.5.0` handles Aurora cleanly via `accelerator="gpu"` once tensors are on `xpu`, or whether an explicit custom accelerator/plugin is needed

Recommended implementation order:

1. Try normalized dispatch using stock Lightning first.
2. If Lightning rejects `xpu`, add a small XPU integration layer or bypass Lightning accelerator inference by moving more control into Boltz predict setup.

## Phase 4: Remove CUDA-specific runtime assumptions

Patch the following patterns:

- `torch.cuda.is_available()` checks used as generic GPU checks
- `torch.cuda.empty_cache()` calls
- tensors created on `"cuda"` as the only GPU fallback

Examples:

- `src/boltz/model/models/boltz2.py`
- `src/boltz/model/models/boltz1.py`

Recommended replacements:

- backend-aware availability helpers
- `empty_backend_cache(device)`
- use `next(module.parameters()).device` or batch tensor device when allocating scalars

## Phase 5: Disable CUDA-only optional kernels on Aurora

The optional cuEquivariance path is NVIDIA-specific and should remain off on Aurora.

Required behavior:

- `use_kernels=False` whenever backend is not CUDA
- document that Aurora uses the generic PyTorch path, similar in spirit to how other frameworks on Aurora fall back from CUDA-only optional extensions to base PyTorch implementations

This is consistent with ALCF guidance that optional CUDA-native extensions often remain CPU/CUDA-only while base PyTorch can run on `xpu`.

## Phase 6: Add backend-aware smoke tests

Add tests that validate backend handling without requiring Aurora hardware in CI.

Suggested additions:

- `tests/test_device_utils.py`
  - accelerator normalization
  - backend selection logic
  - no-op behavior when `xpu` is unavailable
- `tests/test_backend_safe_imports.py`
  - import model modules on CPU-only systems without touching CUDA-only AMP APIs
- `tests/test_predict_cli.py`
  - `--accelerator xpu` parses
  - non-CUDA backends force `use_kernels=False`

Keep these existing files backend-scoped or optional:

- `tests/test_kernels.py`
- `tests/profiling.py`

Those should either:

- remain CUDA benchmark utilities, or
- be renamed to make that constraint obvious

## Phase 7: Aurora validation

Validation should happen in three layers.

### Layer A: CPU-only local validation

- install without `[cuda]`
- run a tiny input on `--accelerator cpu`
- verify no code path requires `torch.cuda`

### Layer B: Aurora interactive GPU smoke test

On an Aurora compute node:

- load `frameworks`
- confirm `torch.xpu.is_available()`
- run a minimal Python probe:

```python
import torch
print(torch.xpu.is_available())
print(torch.xpu.device_count())
```

- run a single Boltz-2 prediction with:

```bash
boltz predict <input.yaml> --accelerator xpu --devices 1 --no_kernels
```

### Layer C: Aurora performance sanity test

- compare wall clock for `cpu` versus `xpu`
- measure memory footprint on one GPU
- test one larger realistic complex before scaling out to multiple devices

## Recommended Implementation Sequence

1. Add `src/boltz/utils/device.py`
2. Patch `src/boltz/main.py`
3. Patch `src/boltz/model/models/boltz2.py`
4. Patch the attention, pairformer, diffusion, encoder, and loss modules to remove literal CUDA AMP contexts
5. Patch Boltz-1 in the same style for consistency
6. Add backend-aware tests
7. Validate on local CPU
8. Validate on Aurora XPU

## Risks

### Lightning XPU integration may be the real blocker

The code edits above are necessary, but the deciding factor may be whether `pytorch-lightning==2.5.0` cleanly supports Aurora's XPU runtime in this project configuration.

Mitigation:

- test a tiny Lightning `Trainer(accelerator=...)` XPU script on Aurora first
- if needed, replace the strict Lightning accelerator assumption with backend-aware setup logic in `predict`

### BF16 support may require staged rollout

Boltz-2 currently uses `precision="bf16-mixed"` in prediction.

Mitigation:

- first prove correctness with FP32 on XPU
- then re-enable BF16 once numerics and stability are confirmed on Aurora

### Optional dependencies may differ on Aurora

Some Python wheels in a generic environment may not match the Aurora frameworks module.

Mitigation:

- prefer the ALCF-provided PyTorch environment on compute nodes
- avoid pinning CUDA-specific extras in Aurora instructions

## Acceptance Criteria

The patch is successful when all of the following are true:

- `boltz predict ... --accelerator xpu` starts on Aurora without CUDA errors
- the same codebase still runs on CPU
- CUDA users still retain the optional cuEquivariance path
- non-CUDA backends automatically disable CUDA-only kernels
- no live inference path imports or requires `torch.cuda` semantics for correctness

## Nice-to-Have Follow-ups

- add `docs/aurora.md` with a tested job script
- add a lightweight backend report command to print selected accelerator and disabled features
- add a small benchmark harness for CPU vs CUDA vs XPU inference
