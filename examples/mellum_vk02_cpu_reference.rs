//! One-load CPU reference: write four full-logit rows after supplied prompt token IDs and greedy steps.
use rusting_strata::{gguf::{Gguf, MoeOptions}, model::{Model, State}, ops::argmax};
use std::{io::Write, path::Path};
fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    anyhow::ensure!(args.len() >= 4, "model output token-id...");
    let g = Gguf::open_with_moe_options(Path::new(&args[1]), MoeOptions { defer_preload: true, ..Default::default() })?;
    let tokenizer = rusting_strata::tokenizer::Tokenizer::from_gguf(&g)?;
    println!("rust_token_ids {:?}", tokenizer.encode("Hello")?);
    let m = Model::load_with_matvec(&g, None, &[], false)?;
    if std::env::var_os("MELLUM_REFERENCE_VULKAN").is_some() {
        let gpu = Box::new(rusting_strata::vulkan::Vk::new(0)?);
        let mut gm = rusting_strata::gpu_model::GpuModel::load(&m, gpu, 128, 16, 512 << 20, 0)?;
        let mut logits = Vec::new();
        for tok in &args[3..] { logits = gm.step(tok.parse()?)?; }
        let mut out = std::io::BufWriter::new(std::fs::File::create(&args[2])?);
        for j in 0..4 {
            for &x in &logits { out.write_all(&x.to_le_bytes())?; }
            let next = argmax(&logits) as u32; println!("greedy_{j} {next}");
            if j < 3 { logits = gm.step(next)?; }
        }
        out.flush()?;
        println!("expert hits={} misses={} mailbox_writes={} mailbox_reads={}", gm.hits, gm.misses, gm.mailbox_writes.get(), gm.mailbox_reads.get());
        return Ok(());
    }
    let mut state = State::new(&m.cfg);
    let mut logits = Vec::new();
    for tok in &args[3..] { logits = m.step(&mut state, tok.parse()?); }
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[2])?);
    for j in 0..4 {
        for &x in &logits { out.write_all(&x.to_le_bytes())?; }
        let next = argmax(&logits) as u32; println!("greedy_{j} {next}");
        if j < 3 { logits = m.step(&mut state, next); }
    }
    out.flush()?;
    Ok(())
}
