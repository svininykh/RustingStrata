# Independent reference and production offset analysis

Status: **NO-GO for upstream publication**. The Tiny Vulkan integration passes the targeted matrix, but production full logits and ordered top-five do not consistently match the independent implementation. This report supersedes the earlier statement in `README.md` that production inference had not run.

## Settings and data

- Production checkpoint: `/opt/models/Mellum2.1-12B-A2.5B-Instruct-Q4_K_M.gguf`, 8,071,294,048 bytes; SHA-256 `38bddfb1d61e8a57cb2b8c6a5abd0b5ea01f0402c664f06925cdacbe0e1d6183`. llama.cpp calls its file type Q4_K - Medium; the model contains Q4_K, Q6_K, Q5_0 and Q8_0 tensors. No new model was downloaded.
- Independent llama.cpp revision `5e6424ef90123734b8e31f952c86c5ff0b709900`, CPU build with no GPU layers or extra weight buffers; F32 K/V, disabled flash attention, two threads. Requested context 128; llama.cpp reported 256. The no-special-token text `Hello` tokenizes to `[7995]`, as does RustingStrata.
- RustingStrata CPU: shared YaRN, F32 K/V, default scalar/non-fast matvec, two Rayon threads. Vulkan: Iris Xe, F16 K/V, context 128, chunk 16, 512 MiB margin, expert budget 128 MiB, fixed experts. GPU reported 552 MiB weights/state including 7 MiB KV and 209 MiB prefill, plus 31/1792 expert slots using 122 MiB. Four sequential output logit rows were saved for each implementation. The Vulkan run recorded 14 expert hits, 882 misses, 112 mailbox writes and 112 reads. It did not load all model weights onto the GPU.
- Each runtime was loaded once for this final short comparison. Four greedy output IDs were `[6826, 46, 233, 75]` in all three. Rows 0–3 correspond to logits after `Hello`, then after the first, second and third greedy outputs. Each row contains 98,304 little-endian F32 logits in the `*-production.f32` files. `llama-production.log`, `rust-production.log`, and `vulkan-production.log` contain run metadata.

## Production absolute and offset comparison

Differences are left minus right. `centered max` subtracts the mean difference of that entire row; this is only an analysis, not a replacement for absolute-logit parity or a changed tolerance.

| Row | Comparison | Mean signed offset | Std. dev. | Max absolute | Centered max absolute |
|---:|---|---:|---:|---:|---:|
| 0 | llama − Rust CPU | -0.0443 | 0.1089 | 0.5543 | 0.5524 |
| 1 | llama − Rust CPU | -0.0143 | 0.0704 | 0.3574 | 0.3431 |
| 2 | llama − Rust CPU | 0.0517 | 0.0614 | 0.3235 | 0.2771 |
| 3 | llama − Rust CPU | -1.0350 | 0.1820 | 1.9845 | 0.9495 |
| 0 | Rust CPU − Vulkan | 0.2698 | 0.1376 | 0.8825 | 0.7461 |
| 1 | Rust CPU − Vulkan | -0.1118 | 0.2267 | 1.3179 | 1.2060 |
| 2 | Rust CPU − Vulkan | -0.0583 | 0.0921 | 0.4659 | 0.5242 |
| 3 | Rust CPU − Vulkan | -0.0396 | 0.1559 | 1.1686 | 1.2082 |

The last llama/CPU row has a substantial common offset, but nonuniform differences remain after centering. Rust CPU versus Vulkan has substantial nonuniform differences too. A uniform shift therefore cannot explain away the discrepancies. Ordered top-five lists differ between llama and Rust on rows 0, 2, 3, and between Rust and Vulkan on all four rows. Exact lists and llama/Vulkan statistics are in `logit-offset-analysis.txt`. All compared greedy IDs agree for this one short prompt, which is insufficient to establish production parity.

Numerical modes are not identical: ggml's CPU Q4_K/Q6_K dot paths use Q8_K activations, Q5_0/Q8_0 use Q8_0 activations, and Rust's selected reference is non-fast F32 activation math; Vulkan also uses F16 KV. These are possible contributors, not a demonstrated cause of the production gap. No layer-level investigation or additional production inference was performed after the user's resource constraint.

## Independent Tiny diagnostic

On Tiny's BF16 tensors with synthetic byte-tokenizer metadata and prompt `Hello`, both implementations tokenized `[39, 68, 75, 75, 78]`; all four greedy IDs `[251,43,55,12]` and ordered top-five lists matched. With llama F32 KV and flash disabled, maximum absolute per-row errors were `0.0038950`, `0.0045843`, `0.0041559`, `0.0073466`. llama's BF16 matvec uses BF16 activation operands, unlike Rust's F32 reference. As a diagnostic, `widen-tiny.py` converts the same exactly representable BF16 tensor values to F32 without changing the underlying values. Rust's output was bit-identical before and after widening, and the corresponding llama-vs-Rust maximum errors became `7.75e-7`, `7.15e-7`, `8.34e-7`, `8.20e-7`; greedy and ordered top-five remained identical. This supports a BF16 arithmetic explanation for the Tiny discrepancy but does not explain the Q4_K_M production discrepancy.

## Reproduction

`llama_reference.cpp` is compiled against the pinned llama.cpp build; `examples/mellum_vk02_cpu_reference.rs` selects Rust CPU by default or Vulkan when `MELLUM_REFERENCE_VULKAN=1`. `RAYON_NUM_THREADS=2` is used. On the production run, the Rust command's token argument was `7995`; the Vulkan command also set `STRATA_EXPERT_MB=128 STRATA_FIXED_EXPERTS=1`. Both production commands used a memory monitor; the Vulkan command was additionally bounded by `timeout 180`, with a 2 GiB available-host-memory stop threshold. The prior llama and CPU commands used a 1 GiB stop threshold. The programs write raw full-logit arrays, which can be compared without reloading the checkpoint.

Not tested: production prompt crossing the 1024 boundary, full production `generate`/`chat`/`bench`/`serve`, production configurations beyond the single short 31-slot run, physical CUDA, HIP, forced bounded per-layer KV-ring wrapping, and CUDA cross-backend regression portions. The Tiny `serve` test had a successful warm-up and request on retry with 1024 context. Further independent production and layer-by-layer analysis are deferred per the latest user instruction.

Exact executable invocations (the surrounding monitoring loops are described above):

```sh
g++ -w -O2 -I/tmp/rs-mellum-vk02-llama/include -I/tmp/rs-mellum-vk02-llama/ggml/include vk02-results/llama_reference.cpp /tmp/rs-mellum-vk02-llama-build/bin/libllama.so /tmp/rs-mellum-vk02-llama-build/bin/libggml.so /tmp/rs-mellum-vk02-llama-build/bin/libggml-base.so -Wl,-rpath,/tmp/rs-mellum-vk02-llama-build/bin -o /tmp/rs-mellum-vk02-llama-ref
/tmp/rs-mellum-vk02-llama-ref /opt/models/Mellum2.1-12B-A2.5B-Instruct-Q4_K_M.gguf /tmp/rs-mellum-vk02-llama-production.bin
RAYON_NUM_THREADS=2 /home/svininykh-av/DAIRN/RustingStrata-rs-mellum/.research-vulkan-target/debug/examples/mellum_vk02_cpu_reference /opt/models/Mellum2.1-12B-A2.5B-Instruct-Q4_K_M.gguf /tmp/rs-mellum-vk02-rust-production.bin 7995
MELLUM_REFERENCE_VULKAN=1 STRATA_EXPERT_MB=128 STRATA_FIXED_EXPERTS=1 RAYON_NUM_THREADS=2 timeout 180 /home/svininykh-av/DAIRN/RustingStrata-rs-mellum/.research-vulkan-target/debug/examples/mellum_vk02_cpu_reference /opt/models/Mellum2.1-12B-A2.5B-Instruct-Q4_K_M.gguf /tmp/rs-mellum-vk02-vulkan-production.bin 7995
```

The Vulkan candidate passed `CARGO_TARGET_DIR=/tmp/rs-mellum-vk02-release cargo build --release --locked --offline` before this reference harness was added. The unified draft passed `cargo check --locked --offline --tests` after integration; physical execution and release build of that branch remain untested.
