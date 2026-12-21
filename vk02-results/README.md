# RS-MELLUM-VK-02 interim validation

Status: research candidate, not ready for upstream publication. Baseline CPU `63a55964e93463f6f76426f6f7bdba546f488667`; shared foundation `f29d4c822c0fd93f370a9473042da8dc98071fb5`; preserved Vulkan `7bcdda8efde28f43c95dceef634123e583d770c5`; fetched upstream main `e59dbd14e182f0a8c38cab1d412ee35dfac10041`; #564 merge `41cfa8f2`, freshness fix `ee168752a5b1e14d3ea3c5bfe65e26ddcd3ce372`. Both are ancestors of upstream main. Experimental Vulkan commit cherry-picked as `4f933e18304b044688d8932e026afdcdd9ebaf40`. Run `git rev-parse HEAD` for this branch's current SHA.

Hardware: Intel Iris Xe RPL-U, driver Mesa 25.2.8, shaderFloat64 false. System RAM 15 GiB; Vulkan budget measured 6.35 GiB during build. Checkpoint SHA-256 `38bddfb1d61e8a57cb2b8c6a5abd0b5ea01f0402c664f06925cdacbe0e1d6183`; file size 8,071,294,048 bytes. Hashing was the only read of the production model; it was not loaded for inference. llama.cpp checkout `5e6424ef90123734b8e31f952c86c5ff0b709900` recognizes Mellum; its CPU reference was built, but independent logits, token and long-prompt comparisons have not yet been performed.

## Tiny model results

The deterministic fixture and original reference logits come from `7bcdda8e`. Original Tiny window is 32; for the 2050-token boundary test only, its in-memory metadata is changed to window 1024. All 256 logits are compared at zero-based positions 1023, 1024, 1025, 2047, 2048, 2049 for sequential decode and independent chunked prefills. Tests also compare prefill-to-decode transitions and repeated inference after reset. CPU uses F32 KV, Vulkan F16 KV. Existing 0.002 maximum absolute logit tolerance was not weakened. Maximum observed CPU/Vulkan error across all comparisons and cache sizes: 0.0004719346762. Greedy and ordered top-five mismatches: zero at these six positions. No test timed out or reported a worker stall or allocation failure.

| Slots | Sequential hits | Sequential misses | Mailbox writes / reads |
|---:|---:|---:|---:|
| 32 | 16400 | 0 | 0 / 0 |
| 24 | 12300 | 4100 | 8200 / 8200 |
| 16 | 8200 | 8200 | 8200 / 8200 |
| 8 | 4100 | 12300 | 8200 / 8200 |
| 1 | 681 | 15719 | 8200 / 8200 |
| 0 | 0 | 16400 | 8200 / 8200 |

This exercises the attention window at two boundaries, not a forced bounded KV-ring eviction or wrap. The model also contains full-attention layers. CUDA physical execution and HIP were not tested. Absence of invalid reads was assessed through passing numerical tests, not a GPU memory sanitizer.

## Commands

Run from the Vulkan worktree, on the host where `/dev/dri/renderD128` is accessible:

```sh
export CARGO_TARGET_DIR=/home/svininykh-av/DAIRN/RustingStrata-rs-mellum/.research-vulkan-target
export GLSLC=/opt/vulkan-sdk/1.4.370.0/x86_64/bin/glslc
cargo test --locked --offline --test backend spirv_is_fresh -- --nocapture
cargo test --locked --offline --lib gguf::mellum -- --nocapture --test-threads=1
cargo test --locked --offline --lib vulkan::tests -- --nocapture --test-threads=1
MELLUM_TEST_TOKENS=2050 MELLUM_TEST_SLOTS=32 STRATA_FIXED_EXPERTS=1 timeout 180 cargo test --locked --offline --lib mellum_vulkan_tiny_model_parity -- --nocapture --test-threads=1
for slots in 24 16 8 1 0; do
  if [ "$slots" = 0 ]; then cache_mb=0; else cache_mb=64; fi
  MELLUM_TEST_TOKENS=2050 MELLUM_TEST_SLOTS="$slots" STRATA_FIXED_EXPERTS=1 STRATA_EXPERT_MB="$cache_mb" timeout 180 cargo test --locked --offline --lib mellum_vulkan_tiny_model_parity -- --nocapture --test-threads=1
done
STRATA_TEST_BACKENDS=vulkan cargo test --locked --offline --test kernels -- --nocapture --test-threads=1
STRATA_VK_TURBO=1 cargo test --locked --offline --test vulkan_split_kv -- --nocapture --test-threads=1
cargo test --locked --offline --bin rustingstrata mellum_runner_admission_rejects_explicit_gpu_before_backend_open -- --nocapture
```

Results: Tiny matrix 6/6, Mellum CPU 14/14, Vulkan library 10/10, kernel suite 57 passed/5 ignored; seven model-dependent kernel cases skipped for missing reference models. Split-KV result is in `split-kv.log` (CUDA comparisons skip when no NVIDIA driver). CLI admission unit test passed. Existing SPIR-V artifacts regenerated into `/tmp/mellum-vk02-spirv` using SDK 1.4.370.0 / Shaderc v2026.5-rc1 and all matched committed files; `spirv_is_fresh` passed. `spirv-val --target-env vulkan1.3` passed for the only module added relative to upstream: `rope_table_research.spv`. Existing SPIR-V binaries are unchanged relative to upstream; new module memory model is `PhysicalStorageBuffer64 GLSL450`.

## CLI smoke tests

The ordinary Tiny fixture lacks tokenizer metadata. For CLI-only testing, `make-cli-fixture.py` creates a temporary copy with synthetic 256-entry byte-level tokenizer metadata; tensor data is unchanged. Original Tiny SHA-256 `716729a87c0fae6ff41a5ef68205fca3e069400f75fd6b614720deead0dc2316`; augmented copy `9ec4a60023a39a884c4eaff5f412d231218cbc7b8cc6b1a74acb842455de0d19`. The synthetic tokenizer does not establish production tokenizer parity.

The `cli-generate.log`, `cli-chat.log`, `cli-bench.log`, `cli-serve.log` and `cli-serve-response.json` files record successful generate, chat, short bench and local serve requests on Vulkan. Serve's 512-token warm-up exceeded the deliberately small 256-token smoke-test context; it logged a warm-up error, but the actual two-token request succeeded. Only explicit `--gpu --backend vulkan` is admitted for Mellum in this Vulkan branch. Auto backend, CUDA, HIP and unsupported loader modes remain rejected; GPU-only model discovery remains unchanged. Full production CLI behavior and actual output agreement are not yet validated.

CLI commands used the compiled binary at `/home/svininykh-av/DAIRN/RustingStrata-rs-mellum/.research-vulkan-target/debug/rustingstrata` (`BIN` below). The original file was exported with the `gguf::mellum::reproducible` test and `MELLUM_TINY_OUT=/tmp/rs-mellum-vk02-tiny.gguf`.

```sh
BIN=/home/svininykh-av/DAIRN/RustingStrata-rs-mellum/.research-vulkan-target/debug/rustingstrata
python3 vk02-results/make-cli-fixture.py
"$BIN" generate --model /tmp/rs-mellum-vk02-tiny-cli.gguf --prompt hello --gpu --backend vulkan --ctx 64 --chunk 16 --vram-margin 0 --threads 2 --temp 0 -n 2
printf 'hello\n' | "$BIN" chat --model /tmp/rs-mellum-vk02-tiny-cli.gguf --gpu --backend vulkan --ctx 256 --chunk 16 --vram-margin 0 --threads 2 --temp 0 -n 2
"$BIN" bench --model /tmp/rs-mellum-vk02-tiny-cli.gguf --gpu --backend vulkan --ctx 64 --chunk 16 --vram-margin 0 --threads 2 --pp 8 --tg 2 --reps 1
"$BIN" serve --model /tmp/rs-mellum-vk02-tiny-cli.gguf --gpu --backend vulkan --ctx 256 --chunk 16 --vram-margin 0 --threads 2 --parallel 1 --addr 127.0.0.1:18765 --no-webui
curl -sS --max-time 30 -H 'Content-Type: application/json' -d '{"model":"rs-mellum-vk02-tiny-cli","messages":[{"role":"user","content":"hello"}],"max_tokens":2,"temperature":0}' http://127.0.0.1:18765/v1/chat/completions
```

A second serve smoke test corrected the small-context warm-up limitation: the same serve command with `--ctx 1024 --chunk 64` completed its 512-token warm-up and then the same local request successfully. See `cli-serve-1024.log` and `cli-serve-1024-response.json`.

## Later reference results

The subsequent short production and independent Tiny results supersede the earlier production-status paragraph. See [reference-report.md](reference-report.md) and the saved logits. Absolute and ordered top-five production parity is not established; the publication decision is NO-GO. No additional production inference or layer-level investigation was performed after the resource constraint.
