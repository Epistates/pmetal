//! Exhaustive reference parity oracle over 250+ dense/GQA/MLA/hybrid/sliding/
//! TurboQuant model+RAM+context configurations for `crates/pmetal-models/src/cache_budget.rs`.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod alloc_counter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

    pub struct Counter;
    pub static BYTES: AtomicUsize = AtomicUsize::new(0);
    pub static LIVE: AtomicIsize = AtomicIsize::new(0);

    #[global_allocator]
    static MEMORY: Counter = Counter;

    unsafe impl GlobalAlloc for Counter {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            BYTES.fetch_add(layout.size(), Relaxed);
            LIVE.fetch_add(layout.size() as isize, Relaxed);
            unsafe { System.alloc(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            BYTES.fetch_add(size, Relaxed);
            LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
            unsafe { System.realloc(ptr, layout, size) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            LIVE.fetch_sub(layout.size() as isize, Relaxed);
            unsafe { System.dealloc(ptr, layout) }
        }
    }
}

use alloc_counter::{BYTES, LIVE};
use std::hint::black_box;
use std::sync::atomic::Ordering::Relaxed;

#[allow(dead_code)]
#[path = "../../crates/pmetal-models/src/cache_budget.rs"]
mod cache_budget;

use cache_budget::{
    CacheBudgetConfig, CacheModeRequestSpec, CacheModeSelectionSpec, CacheModeSourceSpec,
    CacheModeSpec, KvShapeSpec, TurboQuantPresetSpec, TurboQuantSpec, TurboQuantTensorSpec,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
}

// ── Independent Reference Oracle ────────────────────────────────────────────

fn ref_packed_words(dim: usize, bits: u8) -> usize {
    (dim * usize::from(bits)).div_ceil(32)
}

fn ref_bits_ok(bits: u8) -> bool {
    matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
}

fn ref_compat_group(k: usize, v: usize, pref: usize) -> Option<usize> {
    let ok =
        |g: usize| matches!(g, 32 | 64 | 128) && (k == 0 || k % g == 0) && (v == 0 || v % g == 0);
    if ok(pref) {
        return Some(pref);
    }
    [128usize, 64, 32].into_iter().find(|&g| ok(g))
}

fn ref_tq_row(cfg: TurboQuantTensorSpec, dim: usize) -> usize {
    let r = |d: usize, b: u8| 4 * ref_packed_words(d, b) + 4;
    match cfg {
        TurboQuantTensorSpec::Uniform { bits } => r(dim, bits),
        TurboQuantTensorSpec::Mixed {
            regular_bits,
            outlier_bits,
            outlier_count,
        } => {
            let o = outlier_count.min(dim);
            r(o, outlier_bits) + r(dim - o, regular_bits)
        }
    }
}

fn ref_sanitize_tq_tensor(head_dim: usize, cfg: TurboQuantTensorSpec) -> TurboQuantTensorSpec {
    match cfg {
        TurboQuantTensorSpec::Uniform { .. } => cfg,
        TurboQuantTensorSpec::Mixed {
            regular_bits,
            outlier_bits,
            outlier_count,
        } => {
            if head_dim <= 1 {
                TurboQuantTensorSpec::Uniform {
                    bits: outlier_bits.max(regular_bits),
                }
            } else {
                TurboQuantTensorSpec::Mixed {
                    regular_bits,
                    outlier_bits,
                    outlier_count: outlier_count.clamp(1, head_dim - 1),
                }
            }
        }
    }
}

fn ref_sanitize_mode(k: usize, v: usize, mode: CacheModeSpec) -> CacheModeSpec {
    match mode {
        CacheModeSpec::Quantized { bits, group_size } => {
            if !ref_bits_ok(bits) {
                return CacheModeSpec::Standard;
            }
            match ref_compat_group(k, v, group_size) {
                Some(g) => CacheModeSpec::Quantized {
                    bits,
                    group_size: g,
                },
                None => CacheModeSpec::Standard,
            }
        }
        CacheModeSpec::AsymmetricQuantized {
            key_bits,
            value_bits,
            group_size,
        } => {
            if !ref_bits_ok(key_bits) || !ref_bits_ok(value_bits) {
                return CacheModeSpec::Standard;
            }
            match ref_compat_group(k, v, group_size) {
                Some(g) => CacheModeSpec::AsymmetricQuantized {
                    key_bits,
                    value_bits,
                    group_size: g,
                },
                None => CacheModeSpec::Standard,
            }
        }
        CacheModeSpec::TurboQuant { config } => CacheModeSpec::TurboQuant {
            config: TurboQuantSpec {
                keys: ref_sanitize_tq_tensor(k, config.keys),
                values: ref_sanitize_tq_tensor(v, config.values),
                ..config
            },
        },
        other => other,
    }
}

fn ref_head_bytes(mode: CacheModeSpec, scalar: usize, k: usize, v: usize, seq: usize) -> usize {
    let affine = |d: usize, b: u8, g: usize| {
        let g = g.max(1);
        4 * ref_packed_words(d, b) + 2 * scalar * d.div_ceil(g)
    };
    let dense = (k + v) * scalar;
    match mode {
        CacheModeSpec::Quantized { bits, group_size } => {
            seq * (affine(k, bits, group_size) + affine(v, bits, group_size))
        }
        CacheModeSpec::AsymmetricQuantized {
            key_bits,
            value_bits,
            group_size,
        } => seq * (affine(k, key_bits, group_size) + affine(v, value_bits, group_size)),
        CacheModeSpec::TurboQuant { config } => {
            let dtok = (config.sink_tokens + config.recent_window.unwrap_or(0)).min(seq);
            let prow = ref_tq_row(config.keys, k) + ref_tq_row(config.values, v);
            dtok * dense + (seq - dtok) * prow
        }
        CacheModeSpec::SlidingWindow { window_size } => window_size.max(1).min(seq) * dense,
        CacheModeSpec::Rotating { max_size, keep } => {
            let sz = max_size.max(1);
            let sinks = keep.min(sz - 1);
            (sinks + (sz - sinks)).min(seq) * dense
        }
        CacheModeSpec::Standard => seq * dense,
    }
}

fn ref_footprint(cfg: &CacheBudgetConfig<'_>) -> usize {
    let windows = (cfg.mode == CacheModeSpec::Standard
        && !cfg.layer_windows.is_empty()
        && cfg.layer_windows.len() == cfg.num_layers)
        .then_some(cfg.layer_windows);
    let mut sum = 0usize;
    for i in 0..cfg.num_layers {
        let (h, k, v) = cfg.layer_shapes.get(i).copied().unwrap_or((
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.value_head_dim,
        ));
        let len = windows
            .and_then(|w| w[i])
            .unwrap_or(cfg.max_seq_len)
            .min(cfg.max_seq_len);
        sum += h * ref_head_bytes(cfg.mode, cfg.scalar_bytes, k, v, len);
    }
    sum
}

fn ref_preset(p: TurboQuantPresetSpec, k: usize, v: usize) -> TurboQuantSpec {
    let oc = |d: usize| if d <= 1 { 0 } else { d.div_ceil(4).min(d - 1) };
    let (rb, ob) = match p {
        TurboQuantPresetSpec::Q2_5 => (2, 4),
        TurboQuantPresetSpec::Q3_5 => (3, 5),
    };
    TurboQuantSpec::mixed(rb, ob, oc(k), rb, ob, oc(v))
}

fn ref_explicit(cfg: &CacheBudgetConfig<'_>, req: CacheModeRequestSpec) -> Option<CacheModeSpec> {
    let explicit = req.no_kv_quant
        || req.kv_quant == Some(0)
        || req.kv_turboquant
        || req.kv_turboquant_preset.is_some()
        || req.kv_quant.is_some()
        || req.kv_k_bits.is_some()
        || req.kv_v_bits.is_some();
    if !explicit {
        return None;
    }
    let raw = if req.no_kv_quant || req.kv_quant == Some(0) {
        CacheModeSpec::Standard
    } else if let Some(preset) = req.kv_turboquant_preset {
        CacheModeSpec::TurboQuant {
            config: ref_preset(preset, cfg.head_dim, cfg.value_head_dim),
        }
    } else {
        let q = req.kv_quant.unwrap_or(8);
        match (req.kv_k_bits, req.kv_v_bits) {
            (Some(k), Some(v)) if req.kv_turboquant => CacheModeSpec::TurboQuant {
                config: TurboQuantSpec::uniform(k, v),
            },
            (Some(k), Some(v)) => CacheModeSpec::AsymmetricQuantized {
                key_bits: k,
                value_bits: v,
                group_size: req.kv_group_size,
            },
            (Some(_), None) | (None, Some(_)) => {
                let k = req.kv_k_bits.unwrap_or(q);
                let v = req.kv_v_bits.unwrap_or(q);
                if req.kv_turboquant {
                    CacheModeSpec::TurboQuant {
                        config: TurboQuantSpec::uniform(k, v),
                    }
                } else if k == v {
                    CacheModeSpec::Quantized {
                        bits: k,
                        group_size: req.kv_group_size,
                    }
                } else {
                    CacheModeSpec::AsymmetricQuantized {
                        key_bits: k,
                        value_bits: v,
                        group_size: req.kv_group_size,
                    }
                }
            }
            (None, None) if req.kv_turboquant => CacheModeSpec::TurboQuant {
                config: TurboQuantSpec::uniform(q, q),
            },
            (None, None) => CacheModeSpec::Quantized {
                bits: q,
                group_size: req.kv_group_size,
            },
        }
    };
    let mut safe = ref_sanitize_mode(cfg.head_dim, cfg.value_head_dim, raw);
    for &(heads, k, v) in cfg.layer_shapes {
        if heads > 0 {
            safe = ref_sanitize_mode(k, v, safe);
        }
    }
    Some(safe)
}

fn ref_select(
    cfg: &CacheBudgetConfig<'_>,
    weights: u64,
    req: CacheModeRequestSpec,
    ws: Option<u64>,
) -> CacheModeSelectionSpec {
    let dense = ref_footprint(&CacheBudgetConfig {
        mode: CacheModeSpec::Standard,
        ..*cfg
    });
    let fp16 = ref_footprint(&CacheBudgetConfig {
        scalar_bytes: 2,
        mode: CacheModeSpec::Standard,
        ..*cfg
    }) as u64;
    if req.no_kv_quant || req.kv_quant == Some(0) {
        return CacheModeSelectionSpec {
            mode: CacheModeSpec::Standard,
            source: CacheModeSourceSpec::ForcedFp16,
            estimated_weight_bytes: weights,
            estimated_fp16_kv_bytes: fp16,
            estimated_dense_kv_bytes: dense as u64,
            working_set_bytes: ws,
        };
    }
    if let Some(mode) = ref_explicit(cfg, req) {
        return CacheModeSelectionSpec {
            mode,
            source: CacheModeSourceSpec::Explicit,
            estimated_weight_bytes: weights,
            estimated_fp16_kv_bytes: fp16,
            estimated_dense_kv_bytes: dense as u64,
            working_set_bytes: ws,
        };
    }
    let q8 = CacheModeSpec::Quantized {
        bits: 8,
        group_size: req.kv_group_size,
    };
    let q8_bytes = ref_footprint(&CacheBudgetConfig { mode: q8, ..*cfg });
    let total = weights.saturating_add(dense as u64);
    let promote = ws.is_some_and(|w| w > 0 && total > (w as f64 * 0.70) as u64 && q8_bytes < dense);
    CacheModeSelectionSpec {
        mode: if promote { q8 } else { CacheModeSpec::Standard },
        source: if promote {
            CacheModeSourceSpec::AutoQ8
        } else {
            CacheModeSourceSpec::AutoFp16
        },
        estimated_weight_bytes: weights,
        estimated_fp16_kv_bytes: fp16,
        estimated_dense_kv_bytes: dense as u64,
        working_set_bytes: ws,
    }
}

fn ref_context_that_fits(kv: &KvShapeSpec, free: u64, seqs: usize) -> usize {
    let s = seqs.max(1) as f64;
    let mut lo = 0usize;
    let mut hi = 1usize << 20;
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if kv.bytes(mid as u32, 2.0) * s <= free as f64 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn run_pass(seed: u64) -> usize {
    let mut rng = SplitMix64(seed);
    let alloc_before = BYTES.load(Relaxed);
    let mut checked = 0usize;

    // 1. Fixed landmark model architectures (dense, GQA, MLA, hybrid, sliding, TurboQuant).
    let glimmer_windows: [Option<usize>; 52] =
        std::array::from_fn(|i| (i % 4 != 3).then_some(2048));
    let full = CacheBudgetConfig {
        num_layers: 52,
        max_seq_len: 65_536,
        num_kv_heads: 2,
        head_dim: 128,
        value_head_dim: 128,
        scalar_bytes: 4, // KVCacheConfig::new defaults to Dtype::Float32
        mode: CacheModeSpec::Standard,
        layer_windows: &[],
        layer_shapes: &[],
    };
    let mixed = CacheBudgetConfig {
        layer_windows: &glimmer_windows,
        ..full
    };
    assert_eq!(cache_budget::kv_memory_footprint(&full), 6656 << 20);
    assert_eq!(cache_budget::kv_memory_footprint(&mixed), 1820 << 20);
    assert_eq!(
        cache_budget::select_cache_mode_with_working_set(
            &mixed,
            0,
            CacheModeRequestSpec::default(),
            Some(1 << 30),
        )
        .mode,
        CacheModeSpec::Standard
    );
    assert_eq!(
        cache_budget::select_cache_mode_with_working_set(
            &full,
            0,
            CacheModeRequestSpec::default(),
            Some(1 << 30),
        )
        .mode,
        CacheModeSpec::Quantized {
            bits: 8,
            group_size: 64
        }
    );
    checked += 4;

    // Heterogeneous shared-KV + asymmetric key/value dims (e.g. MLA/Gemma hybrid).
    let het_shapes: [(usize, usize, usize); 6] = [
        (4, 256, 128),
        (0, 256, 128), // shared KV consumer
        (2, 128, 128),
        (4, 256, 128),
        (0, 256, 128),
        (2, 80, 80), // unsupported affine group size -> forces dense fallback
    ];
    let het_cfg = CacheBudgetConfig {
        num_layers: 6,
        max_seq_len: 8192,
        num_kv_heads: 4,
        head_dim: 256,
        value_head_dim: 128,
        scalar_bytes: 2,
        mode: CacheModeSpec::Standard,
        layer_windows: &[],
        layer_shapes: &het_shapes,
    };
    for req in [
        CacheModeRequestSpec {
            kv_quant: Some(4),
            ..Default::default()
        },
        CacheModeRequestSpec {
            kv_turboquant_preset: Some(TurboQuantPresetSpec::Q2_5),
            ..Default::default()
        },
        CacheModeRequestSpec {
            kv_turboquant_preset: Some(TurboQuantPresetSpec::Q3_5),
            ..Default::default()
        },
        CacheModeRequestSpec {
            kv_k_bits: Some(8),
            kv_v_bits: Some(4),
            ..Default::default()
        },
        CacheModeRequestSpec {
            kv_k_bits: Some(5),
            kv_turboquant: true,
            ..Default::default()
        },
    ] {
        let got = black_box(cache_budget::select_cache_mode_with_working_set(
            &het_cfg,
            4 << 30,
            req,
            Some(16 << 30),
        ));
        let exp = ref_select(&het_cfg, 4 << 30, req, Some(16 << 30));
        assert_eq!(got, exp, "het config mismatch for req={req:?}");
        checked += 1;
    }

    // 2. MLA / Hybrid / GQA / Sliding context_that_fits exact checks.
    let gib = 1u64 << 30;
    let mla = KvShapeSpec {
        full_layers: 61,
        window_layers: 0,
        window: 0,
        elements_per_token: 576,
        global_elements_per_token: None,
    };
    assert_eq!(
        cache_budget::context_that_fits(&mla, gib, 1),
        (gib / (61 * 576 * 2)) as usize
    );
    let hybrid = KvShapeSpec {
        full_layers: 2,
        window_layers: 0,
        window: 0,
        elements_per_token: 256,
        global_elements_per_token: None,
    };
    assert_eq!(
        cache_budget::context_that_fits(&hybrid, gib, 1),
        (gib / (2 * 256 * 2)) as usize
    );
    let mixed_global = KvShapeSpec {
        full_layers: 8,
        window_layers: 32,
        window: 1024,
        elements_per_token: 256,
        global_elements_per_token: Some(576),
    };
    for seqs in [0usize, 1, 2, 4, 8, 16] {
        for free_mb in [0u64, 16, 256, 1024, 8192, 65_536] {
            let free = free_mb << 20;
            let got = black_box(cache_budget::context_that_fits(&mixed_global, free, seqs));
            let exp = ref_context_that_fits(&mixed_global, free, seqs);
            assert_eq!(got, exp, "context_that_fits seqs={seqs} free={free}");
            checked += 1;
        }
    }

    // 3. Weight estimation + default_context_tokens edge checks.
    for &params in &[0usize, 620_000_000, 7_000_000_000, 70_000_000_000] {
        for fp8 in [false, true] {
            let got = black_box(cache_budget::estimate_weight_bytes_from_param_count(
                params, fp8,
            ));
            let bpp = if fp8 { 1.05 } else { 2.0 };
            assert_eq!(got, (params as f64 * bpp) as u64);
            checked += 1;
        }
    }
    for &(disk, fp8, static_fp8, exp) in &[
        (4000u64, false, false, 4000u64),
        (4000, true, false, 2100),
        (4000, false, true, 4200),
        (4096, false, true, 4301),
        (0, true, false, 0),
    ] {
        assert_eq!(
            black_box(cache_budget::estimate_local_model_weight_bytes(
                disk, fp8, static_fp8
            )),
            exp
        );
        checked += 1;
    }
    for &(ctx, cap, exp) in &[
        (None, None, 4096usize),
        (Some(2048), None, 4096),
        (Some(131_072), Some(50_000), 49_152),
        (Some(32_768), Some(65_536), 32_768),
        (None, Some(9000), 8192),
    ] {
        assert_eq!(
            black_box(cache_budget::default_context_tokens(ctx, cap)),
            exp
        );
        checked += 1;
    }

    // 4. 240 randomized multi-regime model+RAM+context+mode parity configs.
    let layers_tab = [1usize, 4, 16, 28, 32, 40, 61, 80];
    let heads_tab = [1usize, 2, 4, 8, 16];
    let dims_tab = [1usize, 64, 80, 96, 128, 192, 256, 512];
    let seqs_tab = [1usize, 128, 2048, 4096, 16_384, 65_536, 131_072];
    let scalars_tab = [1usize, 2, 4];
    let bits_tab = [0u8, 2, 3, 4, 5, 6, 7, 8];
    let groups_tab = [16usize, 32, 64, 128, 256];
    let ws_tab: [Option<u64>; 6] = [
        None,
        Some(0),
        Some(8 << 30),
        Some(16 << 30),
        Some(32 << 30),
        Some(96 << 30),
    ];

    for _ in 0..240usize {
        let num_layers = layers_tab[rng.next_usize(layers_tab.len())];
        let max_seq_len = seqs_tab[rng.next_usize(seqs_tab.len())];
        let num_kv_heads = heads_tab[rng.next_usize(heads_tab.len())];
        let head_dim = dims_tab[rng.next_usize(dims_tab.len())];
        let value_head_dim = dims_tab[rng.next_usize(dims_tab.len())];
        let scalar_bytes = scalars_tab[rng.next_usize(scalars_tab.len())];
        let mode = match rng.next_usize(6) {
            0 => CacheModeSpec::Standard,
            1 => CacheModeSpec::SlidingWindow {
                window_size: rng.next_usize(8192),
            },
            2 => CacheModeSpec::Rotating {
                max_size: rng.next_usize(8192),
                keep: rng.next_usize(64),
            },
            3 => CacheModeSpec::Quantized {
                bits: bits_tab[rng.next_usize(bits_tab.len())],
                group_size: groups_tab[rng.next_usize(groups_tab.len())],
            },
            4 => CacheModeSpec::AsymmetricQuantized {
                key_bits: bits_tab[rng.next_usize(bits_tab.len())],
                value_bits: bits_tab[rng.next_usize(bits_tab.len())],
                group_size: groups_tab[rng.next_usize(groups_tab.len())],
            },
            _ => {
                let mixed_tq = rng.next_bool();
                let cfg = if mixed_tq {
                    TurboQuantSpec::mixed(
                        2,
                        4,
                        rng.next_usize(head_dim + 8),
                        3,
                        5,
                        rng.next_usize(value_head_dim + 8),
                    )
                } else {
                    TurboQuantSpec::uniform(
                        bits_tab[rng.next_usize(bits_tab.len())].max(2),
                        bits_tab[rng.next_usize(bits_tab.len())].max(2),
                    )
                };
                CacheModeSpec::TurboQuant { config: cfg }
            }
        };

        let cfg = CacheBudgetConfig {
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            value_head_dim,
            scalar_bytes,
            mode,
            layer_windows: &[],
            layer_shapes: &[],
        };
        let fp = black_box(cache_budget::kv_memory_footprint(&cfg));
        assert_eq!(
            fp,
            ref_footprint(&cfg),
            "footprint mismatch for cfg={cfg:?}"
        );

        let req = CacheModeRequestSpec {
            kv_quant: if rng.next_bool() {
                Some(bits_tab[rng.next_usize(bits_tab.len())])
            } else {
                None
            },
            kv_k_bits: if rng.next_bool() {
                Some(bits_tab[rng.next_usize(bits_tab.len())])
            } else {
                None
            },
            kv_v_bits: if rng.next_bool() {
                Some(bits_tab[rng.next_usize(bits_tab.len())])
            } else {
                None
            },
            kv_group_size: groups_tab[rng.next_usize(groups_tab.len())],
            kv_turboquant: rng.next_bool(),
            kv_turboquant_preset: match rng.next_usize(4) {
                0 => Some(TurboQuantPresetSpec::Q2_5),
                1 => Some(TurboQuantPresetSpec::Q3_5),
                _ => None,
            },
            no_kv_quant: rng.next_usize(10) == 0,
            fp8: rng.next_bool(),
        };
        let weights = rng.next_u64() % (64u64 << 30);
        let ws = ws_tab[rng.next_usize(ws_tab.len())];
        let sel = black_box(cache_budget::select_cache_mode_with_working_set(
            &cfg, weights, req, ws,
        ));
        assert_eq!(
            sel,
            ref_select(&cfg, weights, req, ws),
            "select mismatch for cfg={cfg:?} req={req:?}"
        );
        checked += 1;
    }

    assert!(checked >= 250);
    BYTES.load(Relaxed) - alloc_before
}

fn main() {
    let live_before = LIVE.load(Relaxed);
    let mut alloc_bytes = run_pass(0x9e37_79b9_7f4a_7c15);
    alloc_bytes += run_pass(0xd1b5_4a32_d192_ed03);
    let live_after = LIVE.load(Relaxed);
    assert_eq!(
        live_after, live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    println!("{alloc_bytes}");
}
