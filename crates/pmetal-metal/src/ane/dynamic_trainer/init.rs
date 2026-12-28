#![allow(unsafe_code)]
//! Initialization, accessors, degradation check, and kernel compilation.

#[allow(unused_imports)]
use super::*;

impl DynamicAneTrainer {
    /// Create a new dynamic ANE trainer.
    pub fn new(config: DynamicAneTrainerConfig) -> Self {
        let d = config.dim;
        let h = config.hidden_dim;
        let s = config.seq_len;
        let nl = config.n_layers;
        let v = config.vocab_size;
        let hd = config.head_dim.unwrap_or(d / config.n_heads);

        let nkv = if config.n_kv_heads > 0 {
            config.n_kv_heads
        } else {
            config.n_heads
        };

        let kernel_config = TransformerKernelConfig {
            dim: d,
            hidden_dim: h,
            n_heads: config.n_heads,
            n_kv_heads: nkv,
            head_dim: hd,
            seq_len: s,
            // Used to be a constant here, whatever the checkpoint said (#34).
            rope_theta: config.rope_theta,
        };

        // Try to initialize Metal GPU dW path using the process-wide global context.
        let (metal_ctx, gpu_dw, dw_scratch) = if d >= GPU_DW_MIN_DIM {
            match MetalContext::global() {
                Ok(ctx) => match DwGemm::new(ctx.clone()) {
                    Ok(dw) => {
                        info!(
                            dim = d,
                            metal4 = dw.uses_metal4(),
                            "GPU dW path enabled (Metal GEMM)"
                        );
                        let scratch = ScratchPool::new(ctx.clone());
                        (Some(ctx), Some(dw), Some(scratch))
                    }
                    Err(e) => {
                        info!("GPU dW init failed, falling back to cblas: {e}");
                        (None, None, None)
                    }
                },
                Err(e) => {
                    info!("MetalContext init failed, falling back to cblas: {e}");
                    (None, None, None)
                }
            }
        } else {
            info!(
                dim = d,
                threshold = GPU_DW_MIN_DIM,
                "dim below GPU dW threshold, using cblas"
            );
            (None, None, None)
        };

        // Shared Metal context for allocating unified-memory LayerGradients buffers
        // (reuses `MetalContext::global()` instead of constructing one context per layer).
        let grad_ctx = metal_ctx
            .clone()
            .unwrap_or_else(|| MetalContext::global().expect("Metal required on Apple Silicon"));

        let mut layer_weights = Vec::with_capacity(nl);
        let mut layer_acts = Vec::with_capacity(nl);
        let mut layer_grads = Vec::with_capacity(nl);
        let mut layer_adam = Vec::with_capacity(nl);

        let qd = kernel_config.q_dim(); // n_heads * head_dim
        let kvd = kernel_config.kv_dim(); // n_kv_heads * head_dim

        for _ in 0..nl {
            layer_weights.push(LayerWeights {
                wq: vec![0.0; qd * d],  // [q_dim, dim]
                wk: vec![0.0; kvd * d], // [kv_dim, dim]
                wv: vec![0.0; kvd * d], // [kv_dim, dim]
                wo: vec![0.0; d * qd],  // [dim, q_dim]
                w1: vec![0.0; h * d],
                w2: vec![0.0; d * h],
                w3: vec![0.0; h * d],
                rms_att: vec![0.0; d],
                rms_ffn: vec![0.0; d],
                wq_t: vec![0.0; d * qd],  // [dim, q_dim]
                wk_t: vec![0.0; d * kvd], // [dim, kv_dim]
                wv_t: vec![0.0; d * kvd], // [dim, kv_dim]
                wo_t: vec![0.0; qd * d],  // [q_dim, dim]
                w1_t: vec![0.0; h * d],
                w2_t: vec![0.0; d * h],
                w3_t: vec![0.0; h * d],
            });

            layer_acts.push(LayerActivations {
                layer_in: vec![0.0; d * s],
                xnorm: vec![0.0; d * s],
                q: vec![0.0; qd * s],        // [q_dim, seq]
                k: vec![0.0; kvd * s],       // [kv_dim, seq]
                v: vec![0.0; kvd * s],       // [kv_dim, seq]
                attn_out: vec![0.0; qd * s], // [q_dim, seq] (before Wo)
                o_out: vec![0.0; d * s],
                x2: vec![0.0; d * s],
                x2norm: vec![0.0; d * s],
                h1: vec![0.0; h * s],
                h3: vec![0.0; h * s],
                silu_out: vec![0.0; h * s],
                ffn_out: vec![0.0; d * s],
            });

            let lg = LayerGradients {
                wq: MetalBuffer::zeros(&grad_ctx, qd * d, BufferUsage::Shared)
                    .expect("failed to allocate wq gradient buffer"),
                wk: MetalBuffer::zeros(&grad_ctx, kvd * d, BufferUsage::Shared)
                    .expect("failed to allocate wk gradient buffer"),
                wv: MetalBuffer::zeros(&grad_ctx, kvd * d, BufferUsage::Shared)
                    .expect("failed to allocate wv gradient buffer"),
                wo: MetalBuffer::zeros(&grad_ctx, d * qd, BufferUsage::Shared)
                    .expect("failed to allocate wo gradient buffer"),
                w1: MetalBuffer::zeros(&grad_ctx, h * d, BufferUsage::Shared)
                    .expect("failed to allocate w1 gradient buffer"),
                w2: MetalBuffer::zeros(&grad_ctx, d * h, BufferUsage::Shared)
                    .expect("failed to allocate w2 gradient buffer"),
                w3: MetalBuffer::zeros(&grad_ctx, h * d, BufferUsage::Shared)
                    .expect("failed to allocate w3 gradient buffer"),
                rms_att: vec![0.0; d],
                rms_ffn: vec![0.0; d],
            };
            layer_grads.push(lg);

            layer_adam.push(LayerAdamState {
                wq: AdamParam::new(qd * d),
                wk: AdamParam::new(kvd * d),
                wv: AdamParam::new(kvd * d),
                wo: AdamParam::new(d * qd),
                w1: AdamParam::new(h * d),
                w2: AdamParam::new(d * h),
                w3: AdamParam::new(h * d),
                rms_att: AdamParam::new(d),
                rms_ffn: AdamParam::new(d),
            });
        }

        Self {
            config,
            kernel_config,
            layer_weights,
            kernels: None,
            io_pool: None,
            layer_acts,
            layer_grads,
            layer_adam,
            embed_weights: vec![0.0; v * d],
            embed_grad: vec![0.0; v * d],
            embed_adam: AdamParam::new(v * d),
            rms_final: vec![0.0; d],
            rms_final_grad: vec![0.0; d],
            rms_final_adam: AdamParam::new(d),
            adam_t: 0,
            last_lr: 0.0,
            last_batch_tokens: 0,
            compile_count: 0,
            gpu_dw,
            dw_scratch,
            metal_ctx,
            last_timings: StepTimings::default(),
            bwd_scratch: None,
            bwd_ids: None,
            step_bufs: None,
            loss_fn: None,
            decomposed_attn: false,
            decomposed_ffn: false,
            vocab_map: None,
            baseline_hw_ns: None,
            hw_ring: VecDeque::with_capacity(8),
            total_ane_evals: 0,
            last_refresh_step: 0,
            refresh_threshold: 1.15,
            max_evals_before_refresh: 25_000,
            kernels_b: None,
            io_pool_b: None,
            use_kernel_set_b: false,
        }
    }

    /// Get trainer config.
    pub fn config(&self) -> &DynamicAneTrainerConfig {
        &self.config
    }

    /// Current Adam step count.
    pub fn adam_t(&self) -> usize {
        self.adam_t
    }

    /// The learning rate the last optimizer step used, from the schedule
    /// (warmup, cosine decay) rather than the configured peak; 0 before the
    /// first step.
    pub fn last_learning_rate(&self) -> f32 {
        self.last_lr
    }

    /// The learning rate the next optimizer step will use in a run of
    /// `max_steps`.
    pub fn next_learning_rate(&self, max_steps: usize) -> f32 {
        self.get_lr(self.adam_t + 1, max_steps)
    }

    /// How many positions counted in the last batch's loss (its targets that
    /// were not [`IGNORE_TARGET`]).
    pub fn last_batch_tokens(&self) -> usize {
        self.last_batch_tokens
    }

    /// Number of ANE compilations performed (should be 9+ after compile_kernels).
    pub fn compile_count(&self) -> usize {
        self.compile_count
    }

    /// Check whether ANE throughput has degraded enough to warrant a kernel refresh.
    ///
    /// Returns `true` when either:
    /// - the 8-step moving average of `hw_execution_time_ns` exceeds
    ///   `baseline_hw_ns * refresh_threshold` (15% degradation), OR
    /// - `total_ane_evals` has reached `max_evals_before_refresh` (safety limit).
    ///
    /// Returns `false` if fewer than 8 samples have been collected (calibration
    /// window not yet filled) or no baseline has been established.
    pub fn check_degradation(&self) -> bool {
        // Safety limit: unconditional refresh after N total evaluations.
        if self.total_ane_evals >= self.max_evals_before_refresh {
            return true;
        }

        let Some(baseline) = self.baseline_hw_ns else {
            return false;
        };

        // Need a full ring buffer before triggering (avoids false positives during
        // early calibration).
        if self.hw_ring.len() < 8 {
            return false;
        }

        let moving_avg = self.hw_ring.iter().sum::<u64>() / self.hw_ring.len() as u64;
        let threshold = (baseline as f32 * self.refresh_threshold) as u64;
        moving_avg > threshold
    }

    /// Refresh ANE kernels to recover from throughput degradation.
    ///
    /// Recompiles all kernels via `compile_kernels()`, resets the hw_ring and
    /// `total_ane_evals`, and clears the baseline so it will be re-calibrated
    /// from the next 5 steps.
    pub fn refresh_kernels(&mut self) -> Result<()> {
        let step = self.adam_t;
        tracing::info!(
            step,
            total_evals = self.total_ane_evals,
            baseline_ns = self.baseline_hw_ns,
            "ANE kernel refresh: recompiling to recover throughput"
        );

        self.compile_kernels()?;

        // Reset degradation tracking so calibration restarts from scratch.
        self.hw_ring.clear();
        self.total_ane_evals = 0;
        self.baseline_hw_ns = None;
        self.last_refresh_step = step;

        tracing::info!(step, "ANE kernel refresh complete");
        Ok(())
    }

    /// Record a hardware execution time sample from a representative kernel.
    ///
    /// Always increments `total_ane_evals` (even on macOS 27+ when
    /// `hw_execution_time_ns` is reported as `0`). Pushes positive samples
    /// (hardware counter or caller-supplied wall-clock fallback) into the
    /// 8-slot ring buffer, establishing the baseline from the median of the
    /// first 5 samples.
    pub(super) fn record_hw_sample(&mut self, hw_ns: u64) {
        self.total_ane_evals += 1;

        // Ignore zero readings for latency ring (if caller had no fallback).
        if hw_ns == 0 {
            return;
        }

        if self.hw_ring.len() == 8 {
            self.hw_ring.pop_front();
        }
        self.hw_ring.push_back(hw_ns);

        // Establish baseline from the median of the first 5 valid samples.
        const CALIBRATION_WINDOW: usize = 5;
        if self.baseline_hw_ns.is_none() && self.hw_ring.len() >= CALIBRATION_WINDOW {
            let mut window: Vec<u64> = self
                .hw_ring
                .iter()
                .take(CALIBRATION_WINDOW)
                .copied()
                .collect();
            window.sort_unstable();
            let median = window[CALIBRATION_WINDOW / 2];
            self.baseline_hw_ns = Some(median);
            tracing::debug!(baseline_ns = median, "ANE throughput baseline established");
        }
    }

    /// Enforce a hard per-process ANE compile ceiling below Apple's ~119 limit.
    pub(super) fn check_compile_budget(&self, planned: usize) -> Result<()> {
        let total = self.compile_count.saturating_add(planned);
        if total > MAX_COMPILES_PER_PROCESS {
            return Err(MetalError::AneCompileFailed(format!(
                "ANE compile budget exceeded: {total} compiles would exceed safe ceiling \
                 ({MAX_COMPILES_PER_PROCESS}, below Apple's ~119/process limit)"
            )));
        }
        Ok(())
    }

    /// Install a VocabMap: `train_batch` then takes compact ids, which it maps
    /// back to the model's own. The classifier and loss still cover the
    /// whole vocabulary.
    pub fn install_vocab_map(&mut self, vocab_map: VocabMap) {
        info!(
            full_vocab = self.config.vocab_size,
            compact_vocab = vocab_map.compact_vocab,
            "Vocab map installed"
        );
        self.vocab_map = Some(vocab_map);
    }

    /// Whether a vocab map is installed.
    pub fn has_vocab_compaction(&self) -> bool {
        self.vocab_map.is_some()
    }

    /// The model's token ids for `tokens`, which are compact when a vocab map
    /// is installed. [`IGNORE_TARGET`] becomes the loss's [`IGNORE_INDEX`].
    pub(super) fn model_ids(&self, tokens: &[u16]) -> Vec<u32> {
        tokens
            .iter()
            .map(|&t| match &self.vocab_map {
                _ if t == IGNORE_TARGET => IGNORE_INDEX,
                Some(vm) => vm.compact_to_full[t as usize] as u32,
                None => t as u32,
            })
            .collect()
    }

    /// Compile all dynamic ANE kernels (called once at startup).
    ///
    /// Decomposed pipeline: one kernel per unique projection shape (IC, OC),
    /// plus attention-only and backward kernels. Each projection kernel is a
    /// simple single-matmul that compiles reliably at any model dimension.
    pub fn compile_kernels(&mut self) -> Result<()> {
        let rt = AneRuntime::global()?;
        let dkc = DynamicKernelConfig::new(self.kernel_config.clone());
        let d = self.kernel_config.dim;
        let h = self.kernel_config.hidden_dim;
        let s = self.kernel_config.seq_len;
        let qd = self.kernel_config.q_dim();
        let kvd = self.kernel_config.kv_dim();
        let score_ch = self.kernel_config.score_ch();
        let is_gqa = self.kernel_config.n_kv_heads != self.kernel_config.n_heads;

        // Compile helper with debug MIL dump on failure
        let compile =
            |out: &DynamicKernelOutput, rt: &AneRuntime, name: &str| -> Result<AneModel> {
                let wd = if out.static_weights.entries.is_empty() {
                    None
                } else {
                    Some(&out.static_weights)
                };
                debug!(
                    name,
                    ic = out.input_layout.ic,
                    sp = out.input_layout.total_spatial,
                    "Compiling dynamic kernel"
                );
                match rt.compile(out.mil_text.as_bytes(), wd) {
                    Ok(model) => Ok(model),
                    Err(e) => {
                        tracing::error!("Failed to compile {name}: {e}");
                        let dump_enabled = std::env::var("PMETAL_ANE_DUMP_MIL")
                            .ok()
                            .is_some_and(|v| !v.is_empty() && v != "0");
                        if dump_enabled {
                            use std::io::Write as _;
                            use std::os::unix::fs::OpenOptionsExt as _;
                            static DUMP_SEQ: std::sync::atomic::AtomicU64 =
                                std::sync::atomic::AtomicU64::new(0);
                            let seq = DUMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let safe_name: String = name
                                .chars()
                                .map(|c| {
                                    if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                                        c
                                    } else {
                                        '_'
                                    }
                                })
                                .collect();
                            let mil_path = std::env::temp_dir().join(format!(
                                "pmetal_ane_debug_{safe_name}_{}_{seq}.mil",
                                std::process::id()
                            ));
                            match std::fs::OpenOptions::new()
                                .write(true)
                                .create_new(true)
                                .mode(0o600)
                                .open(&mil_path)
                                .and_then(|mut f| f.write_all(out.mil_text.as_bytes()))
                            {
                                Ok(()) => tracing::error!(
                                    path = %mil_path.display(),
                                    bytes = out.mil_text.len(),
                                    "Full MIL written to private debug file"
                                ),
                                Err(we) => tracing::error!(
                                    path = %mil_path.display(),
                                    error = %we,
                                    "Could not write debug MIL"
                                ),
                            }
                        }
                        Err(e)
                    }
                }
            };

        // 1. Determine unique projection shapes needed (Fallback/Hybrid)
        let mut proj_shapes: Vec<(usize, usize)> = vec![
            (d, qd),  // Q fwd, Wo^T bwd
            (d, kvd), // K fwd, V fwd
            (qd, d),  // Wo fwd, Wq^T bwd
            (d, h),   // W1 fwd, W3 fwd, W2^T bwd
            (h, d),   // W2 fwd, W1^T bwd, W3^T bwd
            (kvd, d), // Wk^T bwd, Wv^T bwd
        ];
        proj_shapes.sort();
        proj_shapes.dedup();

        let kernel_count = proj_shapes.len() + 6; // projections + fused(2) + bwd1 + bwd2 + bwd_ffn(2)
        info!(
            kernels = kernel_count,
            projection_shapes = proj_shapes.len(),
            gqa = is_gqa,
            "Compiling ANE performance frontier kernels..."
        );

        // Detect UltraFusion for dual-die alternation.
        let is_ultra = MetalContext::global()
            .map(|ctx| ctx.properties().is_ultra_fusion)
            .unwrap_or(false);

        let attn_matrix_bytes = self.kernel_config.n_heads * s * s * 2;
        let attn_sram_threshold = 4_000_000;
        let will_decompose_attn = attn_matrix_bytes > attn_sram_threshold;
        let ffn_intermediate_bytes = 3 * h * s * 2;
        let ffn_sram_threshold = 8_000_000;
        let will_decompose_ffn = ffn_intermediate_bytes > ffn_sram_threshold;

        let primary_compiles = proj_shapes.len()
            + usize::from(!will_decompose_attn) * 3 // sdpa_fwd + sdpa_bwd1 + sdpa_bwd2
            + usize::from(!will_decompose_ffn) // ffn_fwd
            + 2; // ffn_bwd_w2t + ffn_bwd_w13t
        let ultra_fwd_compiles = if is_ultra {
            proj_shapes.len() + usize::from(!will_decompose_attn) + usize::from(!will_decompose_ffn)
        } else {
            0
        };
        self.check_compile_budget(primary_compiles + ultra_fwd_compiles)?;

        // 2. Compile projection kernels (retained for flexibility/caching)
        let mut projections = HashMap::new();
        let mut proj_inputs = HashMap::new();
        let mut proj_outputs = HashMap::new();
        for &(ic, oc) in &proj_shapes {
            let out = dynamic_kernel::gen_dynamic_projection(ic, oc, s, 0);
            let model = compile(&out, rt, &format!("proj_{ic}x{oc}"))?;
            projections.insert((ic, oc), model);
            proj_inputs.insert((ic, oc), IoSurface::for_tensor_f32(ic, s + oc)?);
            proj_outputs.insert((ic, oc), IoSurface::for_tensor_f32(oc, s)?);
            self.compile_count += 1;
        }

        // 3. Compile Fused Forward Kernels
        //
        // The fused SDPA kernel materializes the full attention matrix [heads, seq, seq]
        // on ANE SRAM. For large head counts × seq lengths, this exceeds the ~40 MB SRAM
        // budget and causes hardware rejection (status=0x1d). Detect this upfront and
        // fall back to decomposed projections + CPU BLAS attention.
        let sdpa_fwd = if will_decompose_attn {
            info!(
                heads = self.kernel_config.n_heads,
                seq = s,
                attn_matrix_mb = attn_matrix_bytes / (1024 * 1024),
                "Attention matrix too large for fused ANE kernel — using decomposed projections + CPU attention"
            );
            self.decomposed_attn = true;
            None
        } else {
            let k1 = dynamic_kernel::gen_dynamic_sdpa_fwd(&dkc, 0);
            let model = compile(&k1, rt, "sdpa_fwd")?;
            self.compile_count += 1;
            Some(model)
        };

        // FFN fused kernel: input spatial = s + 1 + 2*h. For large hidden_dim
        // the IOSurface and intermediate activations (3 × [h, s] fp16) exceed ANE SRAM.
        // Threshold: 3 * h * s * 2 bytes > 8 MB → decompose to projection kernels + CPU SiLU.
        let ffn_fwd = if will_decompose_ffn {
            info!(
                hidden_dim = h,
                seq = s,
                ffn_mb = ffn_intermediate_bytes / (1024 * 1024),
                "FFN intermediates too large for fused ANE kernel — using decomposed projections + CPU SiLU"
            );
            self.decomposed_ffn = true;
            None
        } else {
            let k2 = dynamic_kernel::gen_dynamic_ffn_w13(&dkc, 0);
            let model = compile(&k2, rt, "ffn_fwd")?;
            self.compile_count += 1;
            Some(model)
        };

        // 4. Compile Backward Kernels
        // Backward attention kernels also have O(seq^2) intermediates (score channels),
        // so skip them when decomposed attention is used.
        let (sdpa_bwd1, sdpa_bwd2) = if self.decomposed_attn {
            (None, None)
        } else {
            let k7 = dynamic_kernel::gen_dynamic_sdpa_bwd1(&dkc);
            let b1 = compile(&k7, rt, "sdpa_bwd1")?;
            self.compile_count += 1;

            let k8 = dynamic_kernel::gen_dynamic_sdpa_bwd2(&dkc);
            let b2 = compile(&k8, rt, "sdpa_bwd2")?;
            self.compile_count += 1;

            (Some(b1), Some(b2))
        };

        let k4 = dynamic_kernel::gen_dynamic_ffn_bwd_w2t(&dkc);
        let ffn_bwd_w2t = compile(&k4, rt, "ffn_bwd_w2t")?;
        self.compile_count += 1;

        let k5 = dynamic_kernel::gen_dynamic_ffn_bwd_w13t(&dkc);
        let ffn_bwd_w13t = compile(&k5, rt, "ffn_bwd_w13t")?;
        self.compile_count += 1;

        // 6. Allocate IOSurface pool for fused kernels
        let sdpa_fwd_sp = s + 2 * qd + 2 * kvd;
        let ffn_fwd_sp = s + 2 * h;
        let bwd1_in_ch = qd + 2 * kvd + d;
        let bwd1_out_ch = kvd + 2 * score_ch;
        let bwd2_in_ch = 2 * score_ch + qd + kvd;
        let bwd2_out_ch = qd + kvd;

        let io_pool = DynIoPool {
            proj_inputs,
            proj_outputs,
            sdpa_fwd_in: IoSurface::for_tensor_f32(d, sdpa_fwd_sp)?,
            sdpa_fwd_out: IoSurface::for_tensor_f32(d + 2 * qd + 2 * kvd, s)?,
            ffn_fwd_in: IoSurface::for_tensor_f32(d, ffn_fwd_sp)?,
            ffn_fwd_out: IoSurface::for_tensor_f32(3 * h, s)?,
            sdpa_bwd1_in: IoSurface::for_tensor_f32(bwd1_in_ch, s + qd)?,
            sdpa_bwd1_out: IoSurface::for_tensor(bwd1_out_ch, s)?,
            sdpa_bwd2_in: IoSurface::for_tensor(bwd2_in_ch, s)?,
            sdpa_bwd2_out: IoSurface::for_tensor(bwd2_out_ch, s)?,
            ffn_bwd_w2t_in: IoSurface::for_tensor_f32(d, s + h)?,
            ffn_bwd_w2t_out: IoSurface::for_tensor_f32(h, s)?,
            ffn_bwd_w13t_in: IoSurface::for_tensor_f32(h, 2 * s + 2 * d)?,
            ffn_bwd_w13t_out: IoSurface::for_tensor_f32(d, s)?,
        };

        self.kernels = Some(DynamicKernels {
            projections,
            sdpa_fwd,
            ffn_fwd,
            sdpa_bwd1,
            sdpa_bwd2,
            ffn_bwd_w2t: Some(ffn_bwd_w2t),
            ffn_bwd_w13t: Some(ffn_bwd_w13t),
        });
        self.io_pool = Some(io_pool);

        // 7. Compile B kernel set for dual-die alternation on UltraFusion chips.
        //
        // Uses variant=1 to produce MIL programs with a different hash.  The ANE
        // daemon assigns programs with different hashes to different dies, so
        // alternating between A and B sets per training step distributes thermal
        // load across both dies of an M3/M4/M5 Ultra, extending the
        // degradation-free window from ~40 to ~80 steps.
        if is_ultra {
            info!("UltraFusion detected — compiling variant-B kernel set for dual-die alternation");

            let mut proj_b = HashMap::new();
            let mut proj_in_b = HashMap::new();
            let mut proj_out_b = HashMap::new();
            for &(ic, oc) in &proj_shapes {
                let out_b = dynamic_kernel::gen_dynamic_projection(ic, oc, s, 1);
                let model_b = compile(&out_b, rt, &format!("proj_{ic}x{oc}_b"))?;
                proj_b.insert((ic, oc), model_b);
                proj_in_b.insert((ic, oc), IoSurface::for_tensor_f32(ic, s + oc)?);
                proj_out_b.insert((ic, oc), IoSurface::for_tensor_f32(oc, s)?);
                self.compile_count += 1;
            }

            let sdpa_fwd_b = if self.decomposed_attn {
                None
            } else {
                let k1b = dynamic_kernel::gen_dynamic_sdpa_fwd(&dkc, 1);
                let m = compile(&k1b, rt, "sdpa_fwd_b")?;
                self.compile_count += 1;
                Some(m)
            };

            let ffn_fwd_b = if self.decomposed_ffn {
                None
            } else {
                let k2b = dynamic_kernel::gen_dynamic_ffn_w13(&dkc, 1);
                let m = compile(&k2b, rt, "ffn_fwd_b")?;
                self.compile_count += 1;
                Some(m)
            };

            // Backward kernels always run on the primary kernel set (`self.kernels`);
            // skip compiling dead variant-B backward copies to conserve ANE compile
            // budget and memory on UltraFusion chips.

            let io_pool_b = DynIoPool {
                proj_inputs: proj_in_b,
                proj_outputs: proj_out_b,
                sdpa_fwd_in: IoSurface::for_tensor_f32(d, sdpa_fwd_sp)?,
                sdpa_fwd_out: IoSurface::for_tensor_f32(d + 2 * qd + 2 * kvd, s)?,
                ffn_fwd_in: IoSurface::for_tensor_f32(d, ffn_fwd_sp)?,
                ffn_fwd_out: IoSurface::for_tensor_f32(3 * h, s)?,
                sdpa_bwd1_in: IoSurface::for_tensor_f32(1, 1)?,
                sdpa_bwd1_out: IoSurface::for_tensor(1, 1)?,
                sdpa_bwd2_in: IoSurface::for_tensor(1, 1)?,
                sdpa_bwd2_out: IoSurface::for_tensor(1, 1)?,
                ffn_bwd_w2t_in: IoSurface::for_tensor_f32(1, 1)?,
                ffn_bwd_w2t_out: IoSurface::for_tensor_f32(1, 1)?,
                ffn_bwd_w13t_in: IoSurface::for_tensor_f32(1, 1)?,
                ffn_bwd_w13t_out: IoSurface::for_tensor_f32(1, 1)?,
            };

            let was_first_compile = self.kernels_b.is_none();
            self.kernels_b = Some(DynamicKernels {
                projections: proj_b,
                sdpa_fwd: sdpa_fwd_b,
                ffn_fwd: ffn_fwd_b,
                sdpa_bwd1: None,
                sdpa_bwd2: None,
                ffn_bwd_w2t: None,
                ffn_bwd_w13t: None,
            });
            self.io_pool_b = Some(io_pool_b);

            // Double the safety refresh window once (on first compile): with two
            // dies, degradation occurs at roughly twice the rate of evaluations.
            if was_first_compile {
                self.max_evals_before_refresh = self.max_evals_before_refresh.saturating_mul(2);
            }

            info!(
                max_evals = self.max_evals_before_refresh,
                "Dual-die alternation ready; safety refresh window doubled"
            );
        }

        // Pre-allocate backward scratch pool (eliminates ~13 Vec allocs per layer per step)
        let entries = backward_scratch_entries(d, h, s, qd, kvd);
        let scratch = BackwardScratch::build(&entries);
        let ids = backward_scratch_ids(&entries);
        let mode = match (self.decomposed_attn, self.decomposed_ffn) {
            (false, false) => "fully fused (small model)",
            (true, false) => "decomposed attention + fused FFN",
            (false, true) => "fused attention + decomposed FFN",
            (true, true) => "fully decomposed (ANE projections + CPU attention/SiLU)",
        };
        info!(
            size_kb = scratch.size_bytes() / 1024,
            mode, "backward scratch pool allocated"
        );
        self.bwd_scratch = Some(scratch);
        self.bwd_ids = Some(ids);

        // Initialize default loss function if not already set
        if self.loss_fn.is_none() {
            self.loss_fn = Some(Box::new(CrossEntropyLoss::new(self.config.vocab_size)));
        }

        Ok(())
    }
}
