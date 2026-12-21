# RS-MELLUM-06B: Vulkan feasibility research

Decision: **CONDITIONAL GO for further research; no GO for implementation or production execution.** The source suggests reuse is plausible, but physical-device capabilities, numerical parity, and model correctness remain unverified. WP4 is gated on WP1–WP3 establishing feasibility; they cannot establish it here. No experimental implementation has been made.

## Baseline and environment

Isolated detached worktree: `/tmp/rustingstrata-mellum-vulkan-research`, exact commit `f29d4c822c0fd93f370a9473042da8dc98071fb5` (shared rotation tables). Local CUDA prototype commits `6bb96aa5` and `b6af4467` were inspected as references only. Existing dirty worktree and branches were not altered. The referenced upstream PR states were not fetched or independently verified; the locally available commit history was used.

PCI identifies Intel Raptor Lake-P Iris Xe. Ubuntu kernel 6.8.0-151; Mesa Vulkan 25.2.8. The session has no `/dev/dri`, and headless `vulkaninfo --summary` exposes only llvmpipe, not Iris Xe. llvmpipe reports subgroup 8 and FP64 true; neither says anything about the Intel hardware. The backend requires a supported 32-lane subgroup or fixed 64-lane subgroup, plus other features. Whether Iris Xe meets the complete preflight and supports FP64 is unknown. An ordinary `vulkaninfo` invocation also failed due to inaccessible X; unsetting DISPLAY enabled the headless query.

At inspection, RAM was 15 GiB total, 7.3 GiB available, 4 GiB swap with only 201 MiB free. The checkpoint is 8,071,294,048 bytes (7.52 GiB), exceeding then-available RAM even before runtime allocations. GPU and CPU share system memory on this iGPU; no separate Iris Xe Vulkan heap/budget could be measured. Loading now would risk severe memory pressure; no production attempt was made. Even memory mapping, offload or cache eviction cannot guarantee sufficient resident memory. Remeasure available RAM and actual Vulkan memory budget on an accessible GPU, reserve OS and runtime headroom, and derive expert residency from actual tensor sizes before selecting a configuration.

## Architecture and capability matrix

| Area | Finding | Status |
|---|---|---|
| Shared YaRN | `MellumRope::prepare()` produces local F64 NeoX and full F64 YaRN tables; `RopeTable::frequencies()` and `gain()` expose them; CPU uses absolute positions. | Reusable |
| Gain | `Yarn::new` treats metadata gain as final; CPU multiplies each sin/cos by it once. Local gain is 1. | Preserve once for each Q and K rotation; GPU untested |
| GPU orchestration | CUDA draft adds a backend table-rotation operation, per-layer table selection, disables fused normal-RoPE and routes decode and chunked prefill through the selection. Restricts single device/slot, F16 KV, ordinary numerics, no speculative/RPC. | Reusable pattern; not directly reusable CUDA kernel or F64 device-buffer contract for no-FP64 Vulkan |
| Vulkan RoPE | `rope_neox.comp` handles split-half pairs but derives geometric frequencies from base; YaRN needs individual prepared frequencies and final gain. `common.glsl` has FP64 and float-float range reduction/polynomial paths. | New table interface/shader variant needed |
| GQA 32:4, head 128, SWA 1024 | Existing generic attention, window, prefill and F16 KV mechanisms appear relevant. | Shape, chunk-boundary and ring semantics require validation |
| 64 experts / top 8 | Existing router, MoE, residency and CPU/GPU handoff exist. | Mellum normalization, ordering, selection and handoff not validated |
| Q4_K / Q6_K | Existing generic Vulkan quantized kernels support these families. | Actual model paths and shapes unverified |
| Q5_0 / Q8_0, 896 columns | 896 is divisible by 32 and 128, not 256. Ordinary `gemv_cols` permits type blocks; `moe_gemv_q.comp` has a partial final 256-element block. Fused down-combine falls back for `cols % 256 != 0`. GEMM requires multiples of 64. | Plausible ordinary mode; validate partial reads and numerical results. Llama numerics requires 256-column divisibility and rejects 896 |
| F16 KV | Existing generic KV code supports it; CUDA draft restricts to it. | Must validate explicitly on Vulkan |
| Native FP64 | Iris Xe capability not observable in this session. | Unknown; do not require FP64 |

The backend uses some `crate::cuda::Gpu` helpers for generic quantization decisions; that is a source-level dependency to audit, not evidence that CUDA execution is needed. GPU admission in `src/config.rs` currently rejects Mellum. Any experiment must retain explicit guards for unsupported modes and reject llama numerical mode rather than weakening admission globally.

## Numerical precision

The following is a host-side *sensitivity calculation*, not a Vulkan shader test: using the production fixture's 128-dimensional, base 500000, factor 16, original context 8192, beta 32/1 tables, compare F64 `sin/cos(position * frequency)` against host F64 trig of `f32(position * f32(frequency))`. Values are max absolute sin/cos error over all 64 pairs, before gain. This demonstrates the cost of a naive single-FP32 frequency and phase; it does not model shader trig, actual GPU rounding, rotated vectors, or compensated arithmetic.

| Position | Maximum error |
|---:|---:|
| 0 | 0 |
| 1 | 1.43e-8 |
| 127 | 5.81e-6 |
| 1023 | 2.71e-5 |
| 1024 | 1.76e-5 |
| 8191 | 1.04e-4 |
| 8192 | 1.41e-4 |
| 32768 | 5.55e-4 |
| 131071 | 2.08e-3 |

Candidate design: split each prepared F64 frequency into FP32 high and residual low parts and adapt the existing float-float phase multiplication and range reduction to take that pair directly. Its position conversion is exact for all requested positions (<2^24). Keep CPU F64 as oracle and test compiler/driver behavior and gain on real hardware. Native F64 is another candidate when available. FP32-only frequency tables and ordinary phase are a baseline, not established as sufficiently accurate. No error bound or device parity has been measured for either candidate.

## Validation and next steps

No shader, CPU/Vulkan rotation, Mellum-Tiny, SWA, router, logits, top-k, regression, or production tests ran: no accessible compatible Vulkan device and no implemented table shader. No physical hardware result or production suitability is claimed. Required sequence:

1. Expose the render device to the execution environment; run headless `vulkaninfo` and RustingStrata Vulkan preflight, recording device identity, subgroup features, FP64 and heap budget. A physical-device failure is a hardware/backend blocker, not a reason to substitute llvmpipe.
2. Add a backend-neutral prepared table operation supporting F64 CPU source and a non-FP64 high/low representation, plus Vulkan table shader variants; reuse existing rotation, attention and MoE orchestration. Explicitly restrict single-device, single-slot, ordinary numerics, F16 KV and other unsupported modes initially. Do not change CUDA/HIP implementation.
3. Compare local and YaRN rotations, including gain exactly once, against CPU F64 at every requested position, and test 896-column Q5_0/Q8_0 partial GEMV including prefill and fallback. Establish numerical tolerances from measured errors and model behavior.
4. Validate tiny forward, chunked/sequential decoding, 1024-token SWA boundary, router probabilities and expert IDs, finite logits, absolute errors and top-k agreement; run existing Vulkan regressions on the physical GPU.
5. Reassess available shared memory and expert-cache allocations, then only if focused tests succeed attempt a minimal production pass and short greedy generation with a safe measured budget.

Scope estimate: a backend operation and representation, Vulkan shader and SPIR-V generation, shared decode/prefill routing and admission guards, plus targeted numerical, kernel and integration tests. The existing CUDA draft touches roughly ten files; Vulkan will need additional shader/build/tests, and the amount is uncertain until hardware and integration failures are known. Existing cache and attention paths should be reused, without a new Mellum-specific model pipeline. This is a qualitative estimate, not a validated minimal patch.

## Follow-up: render-device access

The agent's default sandbox mounts a private `/dev` with no DRI nodes. Host-accessible command execution exposes `/dev/dri/renderD128`; the active user has a read/write ACL, so no group or udev changes were needed. Headless `vulkaninfo` identifies physical Intel Iris Xe RPL-U (`8086:a7a1`), Mesa 25.2.8, Vulkan 1.4.318, subgroup default 32, range 8–32, shaderFloat16 true and shaderFloat64 false. At the time of inspection Vulkan reported an 11.48 GiB shared heap with a 6.81 GiB budget. This is a shared system-memory budget, not additional VRAM. The production checkpoint still exceeds the reported budget, and the production run remains gated on focused tests and a fresh memory assessment.

The earlier statements that the Iris Xe was inaccessible and its FP64 support unknown describe the initial sandbox only; the host-accessible observations above supersede them.

Physical-device results so far: `vulkan::tests::vulkan_topk_rows_matches_cpu` passed and confirmed backend preflight on Iris Xe. A research test `tests/rs_mellum_vulkan_rope.rs` compared the existing non-FP64 NeoX shader (128 dimensions, base 500000, two heads) with CPU at 0, 1, 127, 1023, 1024, 8191, 8192, 32768 and 131071. Maximum absolute output error was 0 at 0 and at most 1.192092896e-7 at all other positions. This verifies the existing geometric local RoPE only, not YaRN table rotation, gain or whole-model parity. The existing no-FP64 implementation is promising evidence for adapting float-float arithmetic, not proof of the proposed table representation.

## Follow-up: physical tests and isolated shader prototype

The following results supersede the earlier statement that no physical tests or shader prototype ran. The worktree contains a *research-only* prepared-frequency shader, its generated SPIR-V, a test registered in `src/vulkan/mod.rs`, and additional targeted tests. It does not implement the backend trait operation, table upload in `GpuModel`, per-layer routing, admission, or inference. Its float-float inputs are high and residual low FP32 parts computed from the shared F64 `RopeTable` frequencies; it applies `RopeTable::gain()` once to both sin and cos. It reuses the float-float phase calculation and range reduction from `common.glsl`. It is an experimental proof of numerical feasibility, not a complete Mellum backend.

| Physical Iris Xe test | Result |
|---|---|
| Prepared local and YaRN table shader, positions 0, 1, 127, 1023, 1024, 8191, 8192, 32768, 131071, three consecutive token positions and two heads | Passed; maximum absolute output error vs shared CPU implementation 1.192092896e-7 for this deterministic input. YaRN gain included. |
| Existing local NeoX shader, same starting positions, two heads | Passed; maximum absolute output error 1.192092896e-7. |
| Q5_0 and Q8_0 896-column synthetic dequant, GEMV, MoE GEMV and prefill GEMM | Passed CPU-reference tolerances including partial final superblock and multiple tokens. This does not validate every production tensor, expert residency, or CPU/GPU handoff. |
| 32 query / 4 KV heads, dimension 128; F16 KV, prefill versus sequential attention decode from position 1023 | Passed; relative L2 7.49e-7. |
| 32:4, dimension 128, F16 KV, window 1024 over positions 1023–1025, compared to CPU | Passed; relative L2 4.89e-7. This is an attention-kernel test with sinks, not a model-level ring-cache test. |
| 64-expert top-8 normalized softmax routing, three synthetic token rows including ties | Expert IDs matched CPU; maximum absolute routing-weight error 2.98e-8. |
| Existing `vulkan::tests` | 10 passed after registering the experimental shader, including physical top-k; most are host-side unit tests. |
| Existing generic attention prefill/decode and sink/window regressions | Passed on Vulkan; tested shapes include both shorter and longer contexts. |

Commands used `CARGO_TARGET_DIR=/home/svininykh-av/DAIRN/RustingStrata-rs-mellum/.research-vulkan-target`, `cargo test --offline`, and host-accessible execution; integration tests selected `STRATA_TEST_BACKENDS=vulkan`. Device initialization was verified in test output. The shader test uses a preliminary 2e-5 output tolerance, and the observed error is not a proof for all inputs, frequency sets, compilers or hardware. One dispatch beginning at 131071 also covers 131072 and 131073, beyond the production fixture's nominal maximum position; this is only an arithmetic test.

The results justify continued integration research but do not authorize a conclusion of production readiness. Mellum-Tiny forward parity, model-level sequential/chunked prefill and SWA, router activations from a model, finite logits, top-k agreement, expert handoff, broader regression testing, and production generation are not yet completed. No production model was loaded. Production remains unsafe to attempt with the observed memory budget, before the required model-level tests. Preserve explicit rejection of unsupported modes while wiring the shared abstraction; the separate CUDA and HIP implementations have not been changed.

## Subsequent integration

The later direct-`GpuModel` Vulkan integration and its Mellum-Tiny physical-device results supersede the earlier statements that the shader was not wired or model parity had not run. See [research-results/README.md](research-results/README.md) for exact commands, results, limitations, and saved logs. Standard CLI admission remains CPU-only; this remains an experimental isolated worktree.

## VK-02 continuation

Current-upstream Vulkan integration, six partial-residency Tiny runs, shader reproducibility and CLI smoke tests are documented in [vk02-results/README.md](vk02-results/README.md). Production parity and physical CUDA validation remain open.

Independent short production reference and offset analysis are recorded in [vk02-results/reference-report.md](vk02-results/reference-report.md). The Tiny and CLI results stand, but production numerical discrepancies make the upstream publication decision NO-GO.
