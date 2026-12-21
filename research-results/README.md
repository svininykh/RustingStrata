# Mellum Vulkan integration on Iris Xe

Baseline `f29d4c822c0fd93f370a9473042da8dc98071fb5`. The enclosing local commit is the integration revision; `git rev-parse HEAD` prints its exact SHA. This is a detached research worktree; no branch or PR is updated.

The experiment enables Mellum only via direct `GpuModel` with Vulkan. Standard CLI admission and discovery remain CPU-only. Other backends reject Mellum and multi-device, multislot, speculative/RPC, non-F16 KV and llama numerics remain rejected. Compensated shader positions must remain below 2^24. CPU is F32 KV, Vulkan is F16 KV; FP16 prefill also differs numerically. The physical device is Intel Iris Xe RPL-U, Mesa 25.2.8, no shaderFloat64. No production checkpoint was loaded.

Fixture: deterministic Mellum-Tiny (4 layers, 8 experts per layer, top 2, 256 logits) with sliding window metadata set to 1024 for this test. Input token at index i is `(17*i+3)%256`. CPU and Vulkan process the same 1026 tokens. Logit comparisons cover all 256 values at zero-based positions 1023, 1024 and 1025, both sequential decode and independent prefills; prefill-then-decode is also checked. The ordered top 5 and argmax match for all reported comparisons, with zero token mismatches at those positions. This is not a test of production weights or production model shape.

| Slots | Position | Decode max absolute logit error | Prefill max absolute logit error |
|---|---:|---:|---:|
| 32/32 | 1023 | 1.613553613e-4 | 4.719346762e-4 |
| 32/32 | 1024 | 1.511424780e-4 | 3.732293844e-4 |
| 32/32 | 1025 | 1.734346151e-4 | 4.106760025e-4 |
| 0/32 | 1023 | 1.605805010e-4 | 4.719346762e-4 |
| 0/32 | 1024 | 1.502037048e-4 | 3.732293844e-4 |
| 0/32 | 1025 | 1.726746559e-4 | 4.106760025e-4 |

The zero-slot run recorded 8,208 sequential expert misses and 4,104 mailbox writes and reads, confirming CPU handoff. The full-cache run recorded 8,208 hits and zero misses. A partially populated (nonzero) cache was not tested. Model-level routing probabilities and all intermediate activations were not compared separately.

## Exact commands

Run from `/tmp/rustingstrata-mellum-vulkan-research`, using host-executed commands with access to `/dev/dri/renderD128`.:

```sh
export CARGO_TARGET_DIR=/home/svininykh-av/DAIRN/RustingStrata-rs-mellum/.research-vulkan-target
MELLUM_TEST_TOKENS=1026 cargo test --offline --lib mellum_vulkan_tiny_model_parity -- --nocapture --test-threads=1
MELLUM_TEST_TOKENS=1026 STRATA_EXPERT_MB=0 cargo test --offline --lib mellum_vulkan_tiny_model_parity -- --nocapture --test-threads=1
cargo test --offline --lib gguf::mellum -- --nocapture --test-threads=1
cargo test --offline --lib vulkan::tests -- --nocapture --test-threads=1
STRATA_TEST_BACKENDS=vulkan cargo test --offline --test kernels -- --nocapture --test-threads=1
cargo test --offline --test vulkan_split_kv -- --nocapture --test-threads=1
STRATA_VK_TURBO=1 cargo test --offline --test vulkan_split_kv -- --nocapture --test-threads=1
cargo test --offline --test backend spirv_is_fresh -- --nocapture
glslc --target-env=vulkan1.3 -O -o /tmp/mellum-rope-verify.spv src/vulkan/shaders/rope_table_research.comp
cmp src/vulkan/spv/rope_table_research.spv /tmp/mellum-rope-verify.spv
```

Raw outputs are in this directory. Mellum CPU: 14 passed. Vulkan library: 10 passed. Vulkan kernels: 55 passed and 5 ignored; seven model-dependent cases returned early because their reference model was absent, and some optional operations/backends skipped. Split-KV: default command failed 5/5 because Turbo KV requires `STRATA_VK_TURBO=1`; with it 5/5 passed, but CUDA cross-comparisons were skipped because CUDA was unavailable. Shader freshness test failed at the unchanged upstream `attn_prefill.glsl` cooperative matrix declaration with installed shaderc 2023.8; the new shader independently rebuilt byte-identically. Broader full-model Vulkan tests requiring missing reference models and CUDA-specific comparisons were not tested.
