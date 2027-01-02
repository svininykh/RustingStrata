//! Optional end-to-end CUDA probe. Teacher force a prompt suffix through the
//! packed decode path, including two rolling boundaries and a second request.
use super::*;

#[test]
#[ignore = "requires STRATA_MODEL, STRATA_TEST_CODEC, STRATA_TEST_TEXT and STRATA_NO_GRAPH=1"]
fn packed_prompt_suffix() -> anyhow::Result<()> {
    let path = PathBuf::from(std::env::var("STRATA_MODEL")?);
    let codec = rusting_strata::gpu_model::qwen4_codec::Codec::load(Path::new(&std::env::var(
        "STRATA_TEST_CODEC",
    )?))?;
    let cli = Cli::try_parse_from([
        "rs",
        "serve",
        "--gpu",
        "--backend",
        "cuda",
        "--kv",
        "q8",
        "--ctx",
        "4608",
        "--fixed-experts",
        "--chunk",
        "2048",
    ])?;
    let Some(Cmd::Serve { mut engine, .. }) = cli.cmd else {
        unreachable!()
    };
    engine.mtp = Some(0);
    let g = engine.open_model(&path)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let ids = tok.encode(&std::fs::read_to_string(std::env::var(
        "STRATA_TEST_TEXT",
    )?)?)?;
    let m = engine.load_inference_model(&g, None)?;
    let Runner::Gpu(mut gpu) = engine.runner(&m, &path)? else {
        anyhow::bail!("CUDA required")
    };
    const N: usize = 4096;
    const STEPS: usize = 128;
    anyhow::ensure!(ids.len() > N + STEPS, "test needs more than 4224 tokens");
    let mut baseline = None;
    for start in [N, N / 2] {
        gpu.reset()?;
        let now = Instant::now();
        gpu.prefill(&ids[..start])?;
        let predictions = gpu.with_codec(&codec, |step, bytes| {
            let mut top = Vec::new();
            for (i, &id) in ids.iter().enumerate().take(N + STEPS).skip(start) {
                if i == N {
                    eprintln!(
                        "prefix={start} initial_cache_bytes={bytes} prompt_seconds={:.3}",
                        now.elapsed().as_secs_f64()
                    );
                }
                let logits = step(id)?;
                anyhow::ensure!(logits.iter().all(|v| v.is_finite()), "nonfinite step {i}");
                if i >= N {
                    top.push(
                        logits
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .unwrap()
                            .0 as u32,
                    );
                }
            }
            Ok(top)
        })?;
        let hits = predictions
            .iter()
            .zip(&ids[N + 1..])
            .filter(|(a, b)| a == b)
            .count();
        eprintln!("prefix={start} hits={hits}/{STEPS}");
        if let Some(ref other) = baseline {
            let matches = predictions
                .iter()
                .zip(other)
                .filter(|(a, b)| a == b)
                .count();
            eprintln!("agreement={matches}/{STEPS}");
        }
        baseline = Some(predictions);
    }
    Ok(())
}

/// Run with STRATA_NO_GRAPH=1 and a matched set of GGUF, 1K and 2K files.
#[test]
#[ignore = "requires a Qwen4 model, both codec widths and a held-out text file"]
fn compare_codec_widths() -> anyhow::Result<()> {
    use rusting_strata::gpu_model::qwen4_codec::Codec;
    let path = PathBuf::from(std::env::var("STRATA_MODEL")?);
    let load = |name: &str| -> anyhow::Result<_> { Codec::load(Path::new(&std::env::var(name)?)) };
    let small = load("STRATA_TEST_1K")?;
    let large = load("STRATA_TEST_2K")?;
    assert_eq!((small.code_bytes(), large.code_bytes()), (1024, 2048));
    let backend = std::env::var("STRATA_TEST_BACKEND").unwrap_or("cuda".into());
    let cli = Cli::try_parse_from([
        "rs",
        "serve",
        "--gpu",
        "--backend",
        &backend,
        "--kv",
        "q8",
        "--ctx",
        "33024",
        "--fixed-experts",
        "--chunk",
        "4096",
    ])?;
    let Some(Cmd::Serve { mut engine, .. }) = cli.cmd else {
        unreachable!()
    };
    engine.mtp = Some(0);
    let g = engine.open_model(&path)?;
    let ids = Tokenizer::from_gguf(&g)?.encode(&std::fs::read_to_string(std::env::var(
        "STRATA_TEST_TEXT",
    )?)?)?;
    let m = engine.load_inference_model(&g, None)?;
    let Runner::Gpu(mut gpu) = engine.runner(&m, &path)? else {
        anyhow::bail!("GPU required")
    };
    const STEPS: usize = 128;
    let cases = std::env::var("STRATA_TEST_LENGTHS")
        .unwrap_or("133,2048,4096,8192,16384,32768,32768".into());
    for (round, n) in cases.split(',').enumerate() {
        let n = n.parse::<usize>()?;
        anyhow::ensure!(
            (133..=32768).contains(&n) && ids.len() > n + STEPS + 2,
            "invalid prompt length"
        );
        let mut variants = vec![("2K", Some(&large)), ("1K", Some(&small)), ("Q8", None)];
        if round % 2 == 1 {
            variants.reverse();
        }
        let padded = std::env::var("STRATA_TEST_PADDED")
            .ok()
            .map(|p| Codec::load(Path::new(&p)))
            .transpose()?;
        if let Some(ref p) = padded {
            variants.push(("padded", Some(p)));
        }
        for (name, codec) in variants {
            gpu.reset()?;
            let start = Instant::now();
            gpu.prefill(&ids[..n])?;
            let prefill = start.elapsed().as_secs_f64();
            let compact = Instant::now();
            let score = |step: &mut dyn FnMut(u32) -> anyhow::Result<Vec<f32>>,
                         bytes: usize|
             -> anyhow::Result<()> {
                let pack = compact.elapsed().as_secs_f64();
                step(ids[n])?;
                step(ids[n + 1])?;
                let start = Instant::now();
                let mut top = Vec::with_capacity(STEPS);
                for &id in &ids[n + 2..n + 2 + STEPS] {
                    let logits = step(id)?;
                    anyhow::ensure!(logits.iter().all(|v| v.is_finite()), "nonfinite output");
                    top.push(
                        logits
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .unwrap()
                            .0 as u32,
                    );
                }
                let tg = STEPS as f64 / start.elapsed().as_secs_f64();
                let hits = top
                    .iter()
                    .zip(&ids[n + 3..])
                    .filter(|(a, b)| a == b)
                    .count();
                println!(
                    "measurement {}",
                    json!({"backend":backend,"round":round,"n":n,"codec":name,"cache_bytes":bytes,"prefill":n as f64/prefill,"pack":pack,"tg":tg,"hits":hits,"top":top})
                );
                Ok(())
            };
            if let Some(codec) = codec {
                gpu.with_codec(codec, score)?;
            } else {
                score(&mut |id| gpu.step(id), 0)?;
            }
        }
    }
    Ok(())
}
