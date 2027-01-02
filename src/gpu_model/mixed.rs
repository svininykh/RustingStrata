//! Shared complete-layer GPU/CPU fixed placement and mixed execution adapter for dense `Model` /
//! `GpuModel` architectures (primary integration: Qwen3 Dense).
//!
//! Reuses `gpu_arena` (`ModelPlacementDesc`, `LayerPlacementPlan`, `PlacementControls`,
//! `PlacementDiagnostics`), `GpuModel` for the contiguous `0..gpu_layers` GPU prefix, and
//! `Model` + `State` for the `gpu_layers..n_layer` CPU tail and output projection without
//! duplicating transformer math.

use anyhow::{ensure, Context, Result};

use crate::backend::{Backend, Buf, GpuTensor};
use crate::config::LayerKind;
use crate::cpu_worker::TMAX;
use crate::gpu_arena::weights::{standalone_alloc_bytes, WeightArena};
use crate::gpu_arena::{
    select_initial_placement, sync_ledger_to_plan, DeviceCapabilityDesc, DeviceLedger,
    DeviceSupport, HeadResourceDesc, LayerOwnership, LayerPlacementPlan, LayerResourceDesc,
    LayerTensorSpec, ModelPlacementDesc, PlacementControls, PlacementDiagnostics,
};
#[cfg(test)]
use crate::gpu_arena::PlacementStrategy;
use crate::model::{CpuKvPrecision, Model, State};

use super::{decode_sizes, f32_up, prefill, q8_prefill_bytes, upload_f32_operand, GpuModel};

const DENSE_ARENA_ELIGIBLE_MAX: usize = 16 << 20;

fn tensor_spec_for<'a>(name: &str, t: &crate::weights::Tensor<'a>) -> LayerTensorSpec {
    let logical = t.data.len();
    let compute = if f32_up(name, t.ty) {
        t.rows
            .saturating_mul(t.cols)
            .saturating_mul(std::mem::size_of::<f32>())
    } else {
        logical
    };
    let arena_eligible = !f32_up(name, t.ty) && compute <= DENSE_ARENA_ELIGIBLE_MAX;
    LayerTensorSpec::new(
        Some(t.data.as_ptr() as usize),
        logical,
        compute,
        arena_eligible,
    )
}

/// Validate that `m` is a dense pure-attention model supported by [`MixedGpuModel`].
pub fn ensure_dense_mixed_supported(m: &Model<'_>) -> Result<()> {
    let c = &m.cfg;
    ensure!(
        !c.is_moe(),
        "shared dense layer placement supports dense models only ('{}' is MoE; use ExpertCache)",
        c.arch
    );
    ensure!(
        c.hc_n == 0 && c.mhc_streams == 0 && c.n_embd_ple == 0,
        "shared dense layer placement does not support multi-stream HC/mHC or PLE models ('{}')",
        c.arch
    );
    ensure!(
        c.idx_top_k == 0,
        "shared dense layer placement does not support QSA sparse-indexer layers ('{}')",
        c.arch
    );
    ensure!(
        c.layers.iter().all(|&k| k == LayerKind::Attn),
        "shared dense layer placement currently requires pure attention layers ('{}' has recurrent layers)",
        c.arch
    );
    ensure!(
        c.dflash.is_none() && c.eagle3.is_none() && m.draft_model.is_none(),
        "shared dense layer placement does not combine with speculative draft models"
    );
    Ok(())
}

/// Build a [`DeviceCapabilityDesc`] snapshot from an open GPU backend for `m`.
pub fn device_capability_from_backend(
    gpu: &dyn Backend,
    device_index: usize,
    vram_margin_bytes: usize,
    m: &Model<'_>,
) -> Result<DeviceCapabilityDesc> {
    let (free_bytes, total_bytes) = gpu.mem_info()?;
    let backend_name = gpu.name().to_string();
    let device_name = gpu.device();
    let supports_quants = m.w.g.tensors.values().all(|t| {
        super::cpu_only(&t.name)
            || crate::quant::GgmlType::from_u32(t.ty)
                .is_ok_and(|ty| ty.gpu(&backend_name) || f32_up(&t.name, ty))
    });
    let out_name = if m.w.get("output.weight").is_ok() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let supports_head_kernels = m.w.g.tensors.get(out_name).is_some_and(|t| {
        crate::quant::GgmlType::from_u32(t.ty)
            .is_ok_and(|ty| ty.gpu(&backend_name) || f32_up(&t.name, ty))
    }) && m.cfg.hadamard.is_none();
    let supports_arch = m.cfg.arch != "minicpm5_moe" || backend_name == "cuda";
    Ok(DeviceCapabilityDesc {
        device_index,
        arena_packing: backend_name == "hip",
        backend_name,
        device_name,
        total_bytes,
        free_bytes,
        existing_reserved_bytes: 0,
        vram_margin_bytes,
        uma: gpu.is_uma(),
        supports_layer_kernels: supports_quants && supports_arch,
        supports_head_kernels,
        supports_gpu_argmax: supports_head_kernels,
    })
}

/// Construct an architecture-independent [`ModelPlacementDesc`] for a dense `Model` (such as Qwen3 Dense).
pub fn build_qwen3_placement_desc(
    m: &Model<'_>,
    dev_cap: Option<&DeviceCapabilityDesc>,
    ctx: usize,
    chunk: usize,
    cpu_kv: CpuKvPrecision,
) -> Result<ModelPlacementDesc> {
    ensure_dense_mixed_supported(m)?;
    let c = &m.cfg;
    let gpu_name = dev_cap.map_or("vulkan", |d| d.backend_name.as_str());
    let kvw = c.n_head_kv * c.head_dim;

    let mat_suffixes: &[&str] = if c.arch == "minicpm5_moe" {
        &[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_gate.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ]
    } else {
        &[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ]
    };

    let mut layers = Vec::with_capacity(c.n_layer);
    for il in 0..c.n_layer {
        let phys_layer = c.phys_layer.get(il).copied().unwrap_or(il);
        let ownership = if phys_layer != il
            || c.phys_layer
                .iter()
                .enumerate()
                .any(|(jl, &p)| jl != il && p == phys_layer)
        {
            LayerOwnership::SharedPhysicalBlock(phys_layer)
        } else {
            LayerOwnership::ExclusiveModel
        };

        let mut tensors = Vec::with_capacity(mat_suffixes.len());
        for &suf in mat_suffixes {
            let full_name = format!("blk.{il}.{suf}");
            let t = m.w.layer(il, suf)?;
            tensors.push(tensor_spec_for(&full_name, &t));
        }

        let mut aux_bytes = 0usize;
        for suf in ["attn_norm.weight", "post_attention_norm.weight"] {
            let t = m.w.layer(il, suf)?;
            aux_bytes = aux_bytes.saturating_add(standalone_alloc_bytes(
                t.rows * t.cols * std::mem::size_of::<f32>(),
                gpu_name,
            ));
        }
        if c.arch != "minicpm5_moe" {
            for suf in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                let t = m.w.layer(il, suf)?;
                aux_bytes = aux_bytes.saturating_add(standalone_alloc_bytes(
                    t.rows * t.cols * std::mem::size_of::<f32>(),
                    gpu_name,
                ));
            }
        }
        if c.attn_sinks {
            let t = m.w.layer(il, "attn_sinks.weight")?;
            aux_bytes = aux_bytes.saturating_add(standalone_alloc_bytes(
                t.rows * t.cols * std::mem::size_of::<f32>(),
                gpu_name,
            ));
        }

        let kv_half_bytes = standalone_alloc_bytes(ctx * kvw * 2, gpu_name);
        let kv_device_bytes = kv_half_bytes.saturating_mul(2);

        let is_swa = c.swa.get(il).copied().unwrap_or(false) && c.n_swa > 0;
        let cpu_rows = if is_swa { c.n_swa.min(ctx) } else { ctx };
        let cpu_kv_bytes = 2 * cpu_rows * kvw * cpu_kv.elem_bytes();

        layers.push(LayerResourceDesc {
            layer_index: il,
            phys_layer,
            tensors,
            aux_device_bytes: aux_bytes,
            kv_device_bytes,
            kv_host_bytes: 0,
            cpu_kv_bytes,
            saved_state_bytes: 0,
            scratch_peak_bytes: 0,
            staging_peak_bytes: 0,
            support: DeviceSupport::CpuAndGpu,
            ownership,
        });
    }

    let emb_t = m.w.get("token_embd.weight")?;
    let (out_name, out_t, head_ownership) = match m.w.get("output.weight") {
        Ok(t) => {
            let tied = std::ptr::eq(t.data.as_ptr(), emb_t.data.as_ptr());
            (
                "output.weight",
                t,
                if tied {
                    LayerOwnership::TiedWithEmbedding
                } else {
                    LayerOwnership::ExclusiveModel
                },
            )
        }
        Err(_) => (
            "token_embd.weight",
            emb_t,
            LayerOwnership::TiedWithEmbedding,
        ),
    };
    let out_norm_t = m.w.get("output_norm.weight")?;
    let norm_device_bytes = standalone_alloc_bytes(
        out_norm_t.rows * out_norm_t.cols * std::mem::size_of::<f32>(),
        gpu_name,
    );
    let hidden_input_bytes = standalone_alloc_bytes(c.n_embd * 4, gpu_name)
        .saturating_add(standalone_alloc_bytes(c.n_embd * 4, gpu_name));
    let hq_aux_bytes = standalone_alloc_bytes(c.n_embd.div_ceil(32) * 36, gpu_name);
    let argmax_bytes = standalone_alloc_bytes(4, gpu_name);
    let logits_scratch_bytes = standalone_alloc_bytes(c.n_vocab * 4, gpu_name);
    let head = HeadResourceDesc {
        tensors: vec![tensor_spec_for(out_name, &out_t)],
        weight_quant: format!("{:?}", out_t.ty),
        norm_device_bytes,
        hidden_input_bytes,
        argmax_bytes,
        aux_device_bytes: hq_aux_bytes,
        logits_scratch_bytes,
        support: if m.cfg.hadamard.is_none() {
            DeviceSupport::CpuAndGpu
        } else {
            DeviceSupport::CpuOnly
        },
        ownership: head_ownership,
    };

    let pf_chunk = chunk.min(ctx);
    let fixed_scratch_bytes = if pf_chunk > 0 {
        standalone_alloc_bytes(prefill::Scratch::bytes_for(m, pf_chunk), gpu_name)
            .saturating_add(standalone_alloc_bytes(q8_prefill_bytes(c, pf_chunk), gpu_name))
    } else {
        0
    };

    let mut fixed_aux_bytes = 0usize;
    for (_, n) in decode_sizes(c, 1, false) {
        if n > 0 {
            fixed_aux_bytes = fixed_aux_bytes
                .saturating_add(standalone_alloc_bytes(TMAX * n * 4, gpu_name));
        }
    }
    for bytes in [
        TMAX * c.n_embd * 4,  // x
        TMAX * c.n_vocab * 4, // logits
        TMAX * 4,             // ids
        TMAX * 4,             // amax
        TMAX * 4,             // slots
        2 * TMAX * 4,         // step_buf
        2 * 4,                // ple_step
        2 * TMAX * 4,         // rope_buf
        8 * 4,                // gpu_mrope
    ] {
        fixed_aux_bytes =
            fixed_aux_bytes.saturating_add(standalone_alloc_bytes(bytes, gpu_name));
    }
    if let Some(r) = &c.hadamard {
        let extra_w = if r.dense {
            super::dense_hadamard_extra_width(c)?
        } else {
            c.n_embd
        };
        fixed_aux_bytes = fixed_aux_bytes
            .saturating_add(standalone_alloc_bytes(
                TMAX * extra_w.max(c.n_embd) * 4,
                gpu_name,
            ))
            .saturating_add(standalone_alloc_bytes(c.n_embd * 4, gpu_name))
            .saturating_add(standalone_alloc_bytes(c.n_ff * 4, gpu_name))
            .saturating_add(standalone_alloc_bytes(extra_w * 4, gpu_name));
    }

    Ok(ModelPlacementDesc {
        arch: c.arch.clone(),
        n_layer: c.n_layer,
        n_embd: c.n_embd,
        ctx,
        chunk: pf_chunk,
        fixed_scratch_bytes,
        fixed_aux_bytes,
        owned_host_only_bytes: m.ram_estimate(),
        layers,
        head,
    })
}

/// Independently resident GPU output head (`output_norm` + `output.weight` + 1-row workspace)
/// used when `head_on_gpu == true` and `gpu_layers < n_layer` (including `gpu_layers == 0`).
/// Allocates zero GPU transformer layers and zero GPU KV caches.
struct StandaloneGpuHead {
    output_norm: GpuTensor,
    output: GpuTensor,
    x_buf: Buf,
    h_buf: Buf,
    hq_buf: Option<Buf>,
    logits: Buf,
    amax: Buf,
    allocated_bytes: usize,
}

impl StandaloneGpuHead {
    fn load(m: &Model<'_>, gpu: &dyn Backend) -> Result<Self> {
        let c = &m.cfg;
        ensure!(
            m.cfg.hadamard.is_none(),
            "independent GPU output head does not yet support Hadamard-rotated heads"
        );
        ensure!(
            m.loras.is_empty(),
            "independent GPU output head does not yet support runtime output LoRA adapters"
        );
        let gpu_name = gpu.name();
        let norm_t = m.w.get("output_norm.weight")?;
        let arena = WeightArena::new(gpu);
        let output_norm = upload_f32_operand(gpu, &arena, &norm_t)?;
        let (out_name, out_t) = match m.w.get("output.weight") {
            Ok(t) => ("output.weight", t),
            Err(_) => ("token_embd.weight", m.w.get("token_embd.weight")?),
        };
        let output = gpu
            .upload(&out_t)
            .with_context(|| format!("failed uploading {out_name} for independent GPU output head"))?;

        let x_buf = gpu.alloc(c.n_embd * 4)?;
        let h_buf = gpu.alloc(c.n_embd * 4)?;
        let use_xq = gpu.gemv_input(output.ty) == crate::backend::GemvInput::Q8_32;
        let hq_buf = if use_xq {
            Some(gpu.alloc(c.n_embd.div_ceil(32) * 36)?)
        } else {
            None
        };
        let logits = gpu.alloc(c.n_vocab * 4)?;
        let amax = gpu.alloc(4)?;

        let mut allocated_bytes = standalone_alloc_bytes(output_norm.bytes(), gpu_name)
            .saturating_add(standalone_alloc_bytes(output.bytes(), gpu_name))
            .saturating_add(standalone_alloc_bytes(x_buf.len(), gpu_name))
            .saturating_add(standalone_alloc_bytes(h_buf.len(), gpu_name))
            .saturating_add(standalone_alloc_bytes(logits.len(), gpu_name))
            .saturating_add(standalone_alloc_bytes(amax.len(), gpu_name));
        if let Some(ref hq) = hq_buf {
            allocated_bytes = allocated_bytes.saturating_add(standalone_alloc_bytes(hq.len(), gpu_name));
        }

        Ok(Self {
            output_norm,
            output,
            x_buf,
            h_buf,
            hq_buf,
            logits,
            amax,
            allocated_bytes,
        })
    }

    fn run_projection(&self, gpu: &dyn Backend, m: &Model<'_>, x: &[f32]) -> Result<()> {
        let c = &m.cfg;
        let ne = c.n_embd;
        ensure!(x.len() == ne, "hidden width mismatch ({} != {ne})", x.len());
        gpu.put(x, &self.x_buf, 0)?;
        let hq = self.hq_buf.as_ref().map_or(0, Buf::addr);
        gpu.rms_norm_q(
            self.x_buf.addr(),
            ne,
            self.output_norm.ptr,
            self.h_buf.addr(),
            ne,
            ne,
            1,
            c.eps,
            hq,
            0,
        )?;
        gpu.gemvq(
            &self.output,
            self.h_buf.addr(),
            ne,
            hq,
            self.logits.addr(),
            c.n_vocab,
            1,
        )?;
        Ok(())
    }

    fn project_logits(&self, gpu: &dyn Backend, m: &Model<'_>, x: &[f32]) -> Result<Vec<f32>> {
        self.run_projection(gpu, m, x)?;
        gpu.get::<f32>(&self.logits, 0, m.cfg.n_vocab)
    }

    fn project_greedy(&self, gpu: &dyn Backend, m: &Model<'_>, x: &[f32]) -> Result<u32> {
        self.run_projection(gpu, m, x)?;
        gpu.argmax_rows(self.logits.addr(), m.cfg.n_vocab, 1, self.amax.addr())?;
        let id = gpu.get::<u32>(&self.amax, 0, 1)?;
        Ok(id[0])
    }
}

/// Complete-layer mixed CPU/GPU execution and transactional migration engine for dense `Model`s.
pub struct MixedGpuModel<'a> {
    m: &'a Model<'a>,
    gpu_part: Option<Box<GpuModel<'a>>>,
    standalone_head: Option<StandaloneGpuHead>,
    idle_gpu: Option<Box<dyn Backend>>,
    cpu_state: State,
    ctx: usize,
    chunk: usize,
    short: usize,
    dev_cap: Option<DeviceCapabilityDesc>,
    controls: PlacementControls,
    plan: LayerPlacementPlan,
    ledger: DeviceLedger,
    diag: PlacementDiagnostics,
}

impl<'a> MixedGpuModel<'a> {
    /// Initialize a `MixedGpuModel` using the shared load-time placement planner and opt-in
    /// [`PlacementControls`]. Placement is fixed for the lifetime of the model.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        m: &'a Model<'a>,
        mut gpu: Option<Box<dyn Backend>>,
        _reopen_spec: Option<(Option<String>, usize)>,
        ctx: usize,
        chunk: usize,
        short: usize,
        vram_margin: usize,
        cpu_kv: CpuKvPrecision,
        controls: PlacementControls,
    ) -> Result<Self> {
        ensure_dense_mixed_supported(m)?;
        ensure!(ctx > 0, "context length must be positive");
        if gpu.is_some() {
            ensure!(
                crate::cuda::kv_k_mode() == 0 && crate::cuda::kv_v_mode() == 0,
                "mixed/auto GPU layer placement requires symmetric f16 KV cache (--kv f16)"
            );
            ensure!(
                !(0..m.cfg.n_layer).any(crate::host_attn::on_host),
                "mixed/auto GPU layer placement cannot be combined with --kv-host"
            );
            ensure!(
                !crate::kv_stream::enabled(),
                "mixed/auto GPU layer placement cannot be combined with --kv-stream"
            );
        }

        let dev_cap = match gpu.as_deref() {
            Some(g) => Some(device_capability_from_backend(g, 0, vram_margin, m)?),
            None => None,
        };
        let desc = build_qwen3_placement_desc(m, dev_cap.as_ref(), ctx, chunk, cpu_kv)?;
        let (_req, plan) = select_initial_placement(&desc, dev_cap.as_ref(), &controls)?;

        let (total_vram, free_vram, uma) = dev_cap
            .as_ref()
            .map_or((0, 0, true), |dc| (dc.total_bytes, dc.free_bytes, dc.uma));
        let mut ledger = DeviceLedger::new(
            total_vram,
            free_vram,
            plan.effective_reserve_bytes,
            uma,
            plan.planned_budget.strategy,
        );
        sync_ledger_to_plan(&mut ledger, &plan);

        let mut tracked_allocated = None;
        let mut standalone_head = None;
        let gpu_part = if plan.gpu_layers > 0 {
            let g = gpu
                .take()
                .context("internal error: planner selected GPU layers without an open backend")?;
            let free_before = g.mem_info().ok().map(|(f, _)| f);
            let mut gp = GpuModel::load_part_snap(
                m,
                g,
                ctx,
                chunk,
                vram_margin,
                0,
                0..plan.gpu_layers,
                1,
                None,
                false,
            )?;
            if plan.gpu_layers == m.cfg.n_layer && !plan.head_device.is_gpu() {
                gp.gpu.sync()?;
                gp.output = None;
                gp.output_norm = None;
                gp.gpu.sync_freed()?;
            } else if plan.gpu_layers < m.cfg.n_layer && plan.head_device.is_gpu() {
                standalone_head = Some(StandaloneGpuHead::load(m, gp.gpu.as_ref())?);
            }
            gp.short = short;
            if let (Some(f0), Ok((f1, _))) = (free_before, gp.gpu.mem_info()) {
                tracked_allocated = Some(f0.saturating_sub(f1));
            }
            Some(Box::new(gp))
        } else {
            if plan.head_device.is_gpu() {
                let g = gpu
                    .as_deref()
                    .context("internal error: planner selected GPU output head without an open backend")?;
                let sh = StandaloneGpuHead::load(m, g)?;
                tracked_allocated = Some(sh.allocated_bytes);
                standalone_head = Some(sh);
            }
            None
        };

        let strategy = controls.resolved_strategy();
        let diag = PlacementDiagnostics::from_plan(
            &m.cfg.arch,
            strategy,
            dev_cap.as_ref(),
            &plan,
            tracked_allocated,
        );
        if controls.diagnostics {
            crate::say!("{}", diag.summary_line());
        } else {
            crate::detail!("{}", diag.summary_line());
        }

        Ok(Self {
            m,
            gpu_part,
            standalone_head,
            idle_gpu: gpu,
            cpu_state: State::new_with_kv(&m.cfg, cpu_kv),
            ctx,
            chunk,
            short,
            dev_cap,
            controls,
            plan,
            ledger,
            diag,
        })
    }

    pub fn model(&self) -> &'a Model<'a> {
        self.m
    }

    pub fn gpu_layers(&self) -> usize {
        self.plan.gpu_layers
    }

    pub fn cpu_layers(&self) -> usize {
        self.plan.cpu_layers
    }

    pub fn head_on_gpu(&self) -> bool {
        self.plan.head_device.is_gpu()
    }

    pub fn pos(&self) -> usize {
        self.cpu_state.pos
    }

    pub fn diagnostics_enabled(&self) -> bool {
        self.controls.diagnostics
    }

    pub fn placement_plan(&self) -> &LayerPlacementPlan {
        &self.plan
    }

    pub fn placement_diagnostics(&self) -> &PlacementDiagnostics {
        &self.diag
    }

    pub fn ledger(&self) -> &DeviceLedger {
        &self.ledger
    }

    pub fn backend_name(&self) -> &'static str {
        if let Some(gp) = &self.gpu_part {
            gp.gpu.name()
        } else if let Some(ig) = &self.idle_gpu {
            if self.standalone_head.is_some() {
                ig.name()
            } else {
                "cpu"
            }
        } else {
            "cpu"
        }
    }

    pub fn device_name(&self) -> Option<&str> {
        self.dev_cap.as_ref().map(|d| d.device_name.as_str())
    }

    /// Clear all GPU and CPU KV caches and reset sequence positions to 0.
    pub fn reset(&mut self) -> Result<()> {
        if let Some(gp) = self.gpu_part.as_mut() {
            gp.reset()?;
        }
        self.cpu_state.reset(&self.m.cfg);
        Ok(())
    }

    fn project_head_logits(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        if let Some(ref sh) = self.standalone_head {
            let gpu: &dyn Backend = if let Some(ref gp) = self.gpu_part {
                gp.gpu.as_ref()
            } else {
                self.idle_gpu
                    .as_deref()
                    .context("missing GPU backend for standalone GPU output head")?
            };
            let logits = sh.project_logits(gpu, self.m, x)?;
            self.diag
                .record_head_hidden_transfer(x.len() * std::mem::size_of::<f32>());
            self.diag
                .record_logits_readback(logits.len() * std::mem::size_of::<f32>());
            return Ok(logits);
        }
        Ok(self.m.run_cpu_head(x))
    }

    fn project_head_greedy(&mut self, x: &[f32]) -> Result<u32> {
        if let Some(ref sh) = self.standalone_head {
            let gpu: &dyn Backend = if let Some(ref gp) = self.gpu_part {
                gp.gpu.as_ref()
            } else {
                self.idle_gpu
                    .as_deref()
                    .context("missing GPU backend for standalone GPU output head")?
            };
            let id = sh.project_greedy(gpu, self.m, x)?;
            self.diag
                .record_head_hidden_transfer(x.len() * std::mem::size_of::<f32>());
            self.diag.record_argmax_readback(std::mem::size_of::<u32>());
            return Ok(id);
        }
        let logits = self.m.run_cpu_head(x);
        Ok(crate::ops::argmax(&logits) as u32)
    }

    /// Prefill `tokens` across the active GPU prefix and CPU tail, returning last-token logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "empty prompt");
        ensure!(
            self.cpu_state.pos + tokens.len() <= self.ctx,
            "context full ({} tokens; raise --ctx)",
            self.ctx
        );

        let n_layer = self.m.cfg.n_layer;
        let gpu_layers = self.plan.gpu_layers;
        if gpu_layers == 0 && !self.plan.head_device.is_gpu() {
            let logits = self
                .m
                .prefill(&mut self.cpu_state, tokens, &mut crate::term::prefilled);
            return Ok(logits);
        }
        if gpu_layers == n_layer && self.plan.head_device.is_gpu() {
            let gp = self
                .gpu_part
                .as_mut()
                .context("missing GPU model in FullGpu mode")?;
            let logits = gp.prefill(tokens)?;
            self.diag
                .record_logits_readback(logits.len() * std::mem::size_of::<f32>());
            self.cpu_state.pos = gp.pos;
            self.cpu_state.rope_pos = [gp.pos as i32; 4];
            return Ok(logits);
        }

        let ne = self.m.cfg.n_embd;
        let eff_chunk = if self.chunk > 0 {
            self.chunk.min(self.ctx).max(1)
        } else {
            1
        };
        let short_thresh = self.short.max(2);
        let mut last_x = Vec::new();

        for ts in tokens.chunks(eff_chunk) {
            let pos0 = self.cpu_state.pos;
            let rope: Vec<[i32; 4]> = (0..ts.len() as i32)
                .map(|i| {
                    if i == 0 {
                        self.cpu_state.rope_pos
                    } else {
                        [self.cpu_state.rope_pos[0] + i; 4]
                    }
                })
                .collect();

            let mut xs: Vec<Vec<f32>> = if gpu_layers == 0 {
                ts.iter().map(|&tk| self.m.embed(tk)).collect()
            } else {
                let gp = self
                    .gpu_part
                    .as_mut()
                    .context("missing GPU prefix model in mixed mode")?;
                if gp.pf.is_some() && ts.len() >= short_thresh {
                    gp.kv_room(ts.len())?;
                    let mut out = prefill::HandOut::default();
                    gp.prefill_chunk_to(ts, None, None, Some(&mut out))?;
                    ensure!(
                        out.xs.len() == ts.len() * ne,
                        "GPU prefix prefill returned {} floats for {}x{} chunk",
                        out.xs.len(),
                        ts.len(),
                        ne
                    );
                    self.diag
                        .record_handoff(out.xs.len() * std::mem::size_of::<f32>());
                    out.xs.chunks_exact(ne).map(|r| r.to_vec()).collect()
                } else {
                    let mut rows = Vec::with_capacity(ts.len());
                    for (ti, &tk) in ts.iter().enumerate() {
                        let emb = self.m.embed(tk);
                        let row = gp.rpc_step(pos0 + ti, 1, &emb)?;
                        self.diag
                            .record_handoff(row.len() * std::mem::size_of::<f32>());
                        rows.push(row);
                    }
                    rows
                }
            };

            for il in gpu_layers..n_layer {
                if xs.len() >= 2 {
                    self.m.run_cpu_layer_batch(
                        il,
                        &mut xs,
                        &mut self.cpu_state.layers[il],
                        pos0,
                        &rope,
                    );
                } else {
                    self.m.run_cpu_layer_step(
                        il,
                        &mut xs[0],
                        &mut self.cpu_state.layers[il],
                        pos0,
                        rope[0],
                    );
                }
            }

            self.cpu_state.pos = pos0 + ts.len();
            self.cpu_state.rope_pos = [rope[ts.len() - 1][0] + 1; 4];
            if let Some(gp) = self.gpu_part.as_ref() {
                debug_assert_eq!(gp.pos, self.cpu_state.pos);
            }
            last_x = xs.pop().unwrap();
            crate::term::prefilled(ts.len());
        }

        let logits = self.project_head_logits(&last_x)?;
        Ok(logits)
    }

    /// Decode a single token across the active GPU prefix and CPU tail, returning logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        ensure!(
            self.cpu_state.pos + 1 <= self.ctx,
            "context full ({} tokens; raise --ctx)",
            self.ctx
        );

        let n_layer = self.m.cfg.n_layer;
        let gpu_layers = self.plan.gpu_layers;
        if gpu_layers == 0 && !self.plan.head_device.is_gpu() {
            let logits = self.m.step(&mut self.cpu_state, token);
            return Ok(logits);
        }
        if gpu_layers == n_layer && self.plan.head_device.is_gpu() {
            let gp = self
                .gpu_part
                .as_mut()
                .context("missing GPU model in FullGpu mode")?;
            let logits = gp.step(token)?;
            self.diag
                .record_logits_readback(logits.len() * std::mem::size_of::<f32>());
            self.cpu_state.pos = gp.pos;
            self.cpu_state.rope_pos = [gp.pos as i32; 4];
            return Ok(logits);
        }

        let pos0 = self.cpu_state.pos;
        let rope0 = self.cpu_state.rope_pos;
        let emb = self.m.embed(token);
        let mut x = if gpu_layers == 0 {
            emb
        } else {
            let row = self
                .gpu_part
                .as_mut()
                .context("missing GPU prefix model in mixed mode")?
                .rpc_step(pos0, 1, &emb)?;
            self.diag
                .record_handoff(row.len() * std::mem::size_of::<f32>());
            row
        };

        for il in gpu_layers..n_layer {
            self.m
                .run_cpu_layer_step(il, &mut x, &mut self.cpu_state.layers[il], pos0, rope0);
        }
        self.cpu_state.pos = pos0 + 1;
        self.cpu_state.rope_pos = [rope0[0] + 1; 4];
        let logits = self.project_head_logits(&x)?;
        Ok(logits)
    }

    /// Eligible unconstrained greedy decode step returning only the argmax token ID.
    /// Uses GPU `argmax_rows` (4 B D2H instead of full logits readback) whenever the output head is on GPU.
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        ensure!(
            self.cpu_state.pos + 1 <= self.ctx,
            "context full ({} tokens; raise --ctx)",
            self.ctx
        );
        let n_layer = self.m.cfg.n_layer;
        let gpu_layers = self.plan.gpu_layers;
        if gpu_layers == 0 && !self.plan.head_device.is_gpu() {
            let logits = self.m.step(&mut self.cpu_state, token);
            return Ok(crate::ops::argmax(&logits) as u32);
        }
        if gpu_layers == n_layer && self.plan.head_device.is_gpu() {
            let gp = self
                .gpu_part
                .as_mut()
                .context("missing GPU model in FullGpu mode")?;
            let id = gp.step_greedy(token)?;
            self.diag.record_argmax_readback(std::mem::size_of::<u32>());
            self.cpu_state.pos = gp.pos;
            self.cpu_state.rope_pos = [gp.pos as i32; 4];
            return Ok(id);
        }

        let pos0 = self.cpu_state.pos;
        let rope0 = self.cpu_state.rope_pos;
        let emb = self.m.embed(token);
        let mut x = if gpu_layers == 0 {
            emb
        } else {
            let row = self
                .gpu_part
                .as_mut()
                .context("missing GPU prefix model in mixed mode")?
                .rpc_step(pos0, 1, &emb)?;
            self.diag
                .record_handoff(row.len() * std::mem::size_of::<f32>());
            row
        };

        for il in gpu_layers..n_layer {
            self.m
                .run_cpu_layer_step(il, &mut x, &mut self.cpu_state.layers[il], pos0, rope0);
        }
        self.cpu_state.pos = pos0 + 1;
        self.cpu_state.rope_pos = [rope0[0] + 1; 4];
        let id = self.project_head_greedy(&x)?;
        Ok(id)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_arena::{ExecutionMode, OutputHeadPolicy};
    use crate::gguf::Gguf;
    use crate::ops::argmax;
    use crate::testutil::make_qwen3_layers;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn selected_gpu_backend() -> Option<Box<dyn Backend>> {
        let filter = std::env::var("STRATA_TEST_BACKENDS").ok();
        let wanted: Vec<String> = filter
            .as_deref()
            .map(|s| {
                s.split(',')
                    .map(|x| x.trim().to_ascii_lowercase())
                    .filter(|x| !x.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let candidates = if wanted.is_empty() {
            vec![None]
        } else {
            wanted.into_iter().map(Some).collect()
        };
        for kind in candidates {
            if let Ok(b) = crate::backend::open(kind.as_deref(), 0) {
                if crate::gpu_arena::is_software_device_name(&b.device()) {
                    eprintln!(
                        "skipping software Vulkan adapter '{}' (physical GPU required)",
                        b.device()
                    );
                    continue;
                }
                return Some(b);
            }
        }
        None
    }

    #[test]
    fn qwen3_cpu_placement_and_descriptor_dedup_tied_head() {
        let path = std::env::temp_dir()
            .join(format!("strata_qwen3_mixed_cpu_{}.gguf", std::process::id()));
        make_qwen3_layers(&path, 2, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        let desc = build_qwen3_placement_desc(&m, None, 64, 16, CpuKvPrecision::F16).unwrap();
        assert_eq!(desc.arch, "qwen3");
        assert_eq!(desc.n_layer, 2);

        let controls = PlacementControls {
            strategy: Some(PlacementStrategy::Cpu),
            gpu_layers: Some(0),
            gpu_budget_bytes: None,
            output_head: None,
            diagnostics: true,
        };
        let mut mixed =
            MixedGpuModel::new(&m, None, None, 64, 16, 2, 0, CpuKvPrecision::F16, controls)
                .unwrap();
        assert_eq!(mixed.gpu_layers(), 0);
        assert_eq!(mixed.cpu_layers(), 2);
        assert_eq!(mixed.placement_plan().mode, ExecutionMode::CpuOnly);

        let mut ref_st = State::new_with_kv(&m.cfg, CpuKvPrecision::F16);
        let prompt = [1u32, 3, 5, 2];
        let want_pf = m.prefill(&mut ref_st, &prompt, &mut |_| {});
        let got_pf = mixed.prefill(&prompt).unwrap();
        assert_eq!(want_pf, got_pf);

        for &tok in &[4u32, 6, 1] {
            let want = m.step(&mut ref_st, tok);
            let got = mixed.step(tok).unwrap();
            assert_eq!(want, got);
        }
        drop(mixed);
        drop(m);
        drop(g);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn qwen3_fixed_mixed_boundaries_and_reset_on_physical_gpu() {
        if crate::cuda::kv_k_mode() != 0 || crate::cuda::kv_v_mode() != 0 {
            eprintln!("skipping: mixed placement requires symmetric f16 KV mode");
            return;
        }
        let Some(probe_gpu) = selected_gpu_backend() else {
            eprintln!("skipping GPU mixed Qwen3 test: no physical GPU backend available");
            return;
        };
        let backend_kind = probe_gpu.name().to_string();
        let dev_name = probe_gpu.device();
        eprintln!("running Qwen3 fixed mixed placement on {backend_kind} ({dev_name})");
        assert!(
            !crate::gpu_arena::is_software_device_name(&dev_name),
            "software adapter '{dev_name}' must never be accepted as physical GPU validation"
        );
        drop(probe_gpu);

        let path = std::env::temp_dir()
            .join(format!("strata_qwen3_mixed_gpu_{}.gguf", std::process::id()));
        make_qwen3_layers(&path, 2, 7);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let n_layer = m.cfg.n_layer;
        assert_eq!(n_layer, 2);

        let mut ref_st = State::new_with_kv(&m.cfg, CpuKvPrecision::F16);
        let prompt = [1u32, 2, 4, 3, 5];
        let ref_pf = m.prefill(&mut ref_st, &prompt, &mut |_| {});
        let mut ref_steps = Vec::new();
        for &t in &[2u32, 6, 1, 3] {
            ref_steps.push(m.step(&mut ref_st, t));
        }

        // 1. Static complete-layer boundaries: 0/2, 1/2, 2/2.
        for gpu_layers in 0..=n_layer {
            let bk = crate::backend::open(Some(&backend_kind), 0).unwrap();
            let controls = PlacementControls {
                strategy: Some(if gpu_layers == 0 {
                    PlacementStrategy::Cpu
                } else if gpu_layers == n_layer {
                    PlacementStrategy::Gpu
                } else {
                    PlacementStrategy::Mixed
                }),
                gpu_layers: Some(gpu_layers),
                gpu_budget_bytes: None,
                output_head: None,
                diagnostics: true,
            };
            let mut mixed = MixedGpuModel::new(
                &m,
                Some(bk),
                Some((Some(backend_kind.clone()), 0)),
                64,
                4,
                2,
                0,
                CpuKvPrecision::F16,
                controls,
            )
            .unwrap();
            assert_eq!(mixed.gpu_layers(), gpu_layers);
            assert_eq!(mixed.cpu_layers(), n_layer - gpu_layers);

            let pf = mixed.prefill(&prompt).unwrap();
            let diff_pf = max_abs_diff(&ref_pf, &pf);
            assert!(
                diff_pf < 2e-2 && argmax(&ref_pf) == argmax(&pf),
                "boundary gpu_layers={gpu_layers}: prefill diff={diff_pf}"
            );
            for (si, &t) in [2u32, 6, 1, 3].iter().enumerate() {
                let st = mixed.step(t).unwrap();
                let diff = max_abs_diff(&ref_steps[si], &st);
                assert!(
                    diff < 2e-2 && argmax(&ref_steps[si]) == argmax(&st),
                    "boundary gpu_layers={gpu_layers} step={si}: diff={diff}"
                );
            }
            if gpu_layers > 0 && gpu_layers < n_layer {
                assert!(mixed.placement_diagnostics().activation_transfer_bytes > 0);
            }
            // Verify reset restores exact prefill parity.
            mixed.reset().unwrap();
            let pf2 = mixed.prefill(&prompt).unwrap();
            assert!(max_abs_diff(&ref_pf, &pf2) < 2e-2 && argmax(&ref_pf) == argmax(&pf2));
        }

        drop(m);
        drop(g);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn qwen3_independent_gpu_head_matrix_and_greedy_argmax_on_physical_gpu() {
        if crate::cuda::kv_k_mode() != 0 || crate::cuda::kv_v_mode() != 0 {
            return;
        }
        let Some(probe_gpu) = selected_gpu_backend() else {
            return;
        };
        let backend_kind = probe_gpu.name().to_string();
        drop(probe_gpu);

        let path = std::env::temp_dir().join(format!(
            "strata_qwen3_indep_head_{}.gguf",
            std::process::id()
        ));
        make_qwen3_layers(&path, 2, 11);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        let mut ref_st = State::new_with_kv(&m.cfg, CpuKvPrecision::F16);
        let prompt = [1u32, 3, 2, 5];
        let ref_pf = m.prefill(&mut ref_st, &prompt, &mut |_| {});
        let mut ref_steps = Vec::new();
        for &t in &[4u32, 1, 6, 2] {
            ref_steps.push(m.step(&mut ref_st, t));
        }

        // 1. Validate (0, GPU), (1, GPU), (2, CPU), (2, GPU) + GPU greedy argmax.
        for (gpu_layers, head_policy) in [
            (0usize, OutputHeadPolicy::Gpu),
            (1, OutputHeadPolicy::Gpu),
            (2, OutputHeadPolicy::Cpu),
            (2, OutputHeadPolicy::Gpu),
        ] {
            let bk = crate::backend::open(Some(&backend_kind), 0).unwrap();
            let controls = PlacementControls {
                strategy: Some(PlacementStrategy::Mixed),
                gpu_layers: Some(gpu_layers),
                gpu_budget_bytes: None,
                output_head: Some(head_policy),
                diagnostics: true,
            };
            let mut mixed = MixedGpuModel::new(
                &m,
                Some(bk),
                Some((Some(backend_kind.clone()), 0)),
                64,
                4,
                2,
                0,
                CpuKvPrecision::F16,
                controls,
            )
            .unwrap();
            assert_eq!(mixed.gpu_layers(), gpu_layers);
            assert_eq!(mixed.head_on_gpu(), head_policy == OutputHeadPolicy::Gpu);
            if gpu_layers == 0 {
                assert_eq!(mixed.placement_plan().planned_kv_device_bytes, 0);
            }
            let pf = mixed.prefill(&prompt).unwrap();
            assert!(max_abs_diff(&ref_pf, &pf) < 2e-2 && argmax(&ref_pf) == argmax(&pf));
            let s0 = mixed.step(4).unwrap();
            assert!(max_abs_diff(&ref_steps[0], &s0) < 2e-2 && argmax(&ref_steps[0]) == argmax(&s0));
            let g1 = mixed.step_greedy(1).unwrap();
            assert_eq!(g1 as usize, argmax(&ref_steps[1]));
            if head_policy == OutputHeadPolicy::Gpu {
                assert!(mixed.placement_diagnostics().argmax_readback_bytes >= 4);
            }
        }

        drop(m);
        drop(g);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    #[ignore = "requires local /opt/models/Qwen3-0.6B-IQ3_XXS.gguf and physical Vulkan GPU"]
    fn qwen3_iq3_xxs_teacher_forced_parity_diagnostic() {
        let model_path = std::path::Path::new("/opt/models/Qwen3-0.6B-IQ3_XXS.gguf");
        let g = Gguf::open(model_path).unwrap();
        let m = Model::load(&g).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        let prompt_text = "The quick brown fox jumps over the lazy dog. In computer architecture, memory hierarchy balances latency and bandwidth across caches, main memory, and accelerators. ".repeat(4);
        let mut ids = tok.encode(&prompt_text).unwrap();
        ids.truncate(32);

        // CPU 0/28 reference: prefill 32 tokens + greedy generate 8 tokens.
        let mut cpu_st = State::new_with_kv(&m.cfg, CpuKvPrecision::F16);
        let mut ref_logits = Vec::new();
        let mut ref_toks = Vec::new();
        let l0 = m.prefill(&mut cpu_st, &ids, &mut |_| {});
        let mut next = argmax(&l0) as u32;
        ref_logits.push(l0);
        ref_toks.push(next);
        for _ in 1..8 {
            let l = m.step(&mut cpu_st, next);
            next = argmax(&l) as u32;
            ref_logits.push(l);
            ref_toks.push(next);
        }

        let top2 = |v: &[f32]| -> (usize, f32, usize, f32) {
            let mut b1 = (0usize, f32::NEG_INFINITY);
            let mut b2 = (0usize, f32::NEG_INFINITY);
            for (i, &x) in v.iter().enumerate() {
                if x > b1.1 { b2 = b1; b1 = (i, x); } else if x > b2.1 { b2 = (i, x); }
            }
            (b1.0, b1.1, b2.0, b2.1)
        };

        for (label, gpu_layers, head_policy) in [
            ("0/28_gpu_head", 0usize, OutputHeadPolicy::Gpu),
            ("7/28_cpu_head", 7, OutputHeadPolicy::Cpu),
            ("7/28_gpu_head", 7, OutputHeadPolicy::Gpu),
            ("28/28_cpu_head", 28, OutputHeadPolicy::Cpu),
            ("28/28_gpu_head", 28, OutputHeadPolicy::Gpu),
        ] {
            let bk = crate::backend::open(Some("vulkan"), 0).unwrap();
            let mut mixed = MixedGpuModel::new(
                &m,
                Some(bk),
                Some((Some("vulkan".into()), 0)),
                256,
                32,
                0,
                0,
                CpuKvPrecision::F16,
                PlacementControls {
                    strategy: Some(PlacementStrategy::Mixed),
                    gpu_layers: Some(gpu_layers),
                    gpu_budget_bytes: None,
                    output_head: Some(head_policy),
                    diagnostics: false,
                },
            )
            .unwrap();
            // Teacher-forced comparison on exact CPU reference tokens.
            let mut first_div = None;
            let mut max_diff_all = 0.0f32;
            for step_i in 0..8 {
                let got = if step_i == 0 {
                    mixed.prefill(&ids).unwrap()
                } else {
                    mixed.step(ref_toks[step_i - 1]).unwrap()
                };
                let diff = max_abs_diff(&ref_logits[step_i], &got);
                max_diff_all = max_diff_all.max(diff);
                let (c1, cv1, c2, cv2) = top2(&ref_logits[step_i]);
                let (g1, gv1, g2, gv2) = top2(&got);
                if c1 != g1 && first_div.is_none() {
                    first_div = Some((step_i, c1, cv1 - cv2, g1, gv1 - gv2, diff, c2, g2));
                }
            }
            eprintln!("PARITY[{label}]: max_abs_diff={max_diff_all:.6} first_div={first_div:?}");
        }
    }
}
