use rusting_strata::{backend::Backend, ops, vulkan::Vk};

#[test]
fn iris_neox_positions_against_cpu() -> anyhow::Result<()> {
    let vk = Vk::new(0)?;
    let gpu = &vk as &dyn Backend;
    let x: Vec<f32> = (0..256).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
    for pos in [0usize, 1, 127, 1023, 1024, 8191, 8192, 32768, 131071] {
        let input = gpu.zeros::<f32>(x.len())?;
        let step = gpu.zeros::<i32>(2)?;
        gpu.put(&x, &input, 0)?;
        gpu.put(&[pos as i32, 0], &step, 0)?;
        gpu.rope_neox(input.addr(), 128, 2, 2, 128, step.addr(), 500000.0)?;
        gpu.sync()?;
        let got = gpu.get::<f32>(&input, 0, x.len())?;
        let mut want = x.clone();
        for h in want.chunks_exact_mut(128) { ops::rope_neox(h, 128, pos, 500000.0); }
        let err = got.iter().zip(&want).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        eprintln!("position {pos}: max abs error {err:.9e}");
        assert!(err < 2e-5, "position {pos} error {err}");
    }
    Ok(())
}
