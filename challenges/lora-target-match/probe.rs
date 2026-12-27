//! Allocation counts for the exact LoRA target matcher used by production.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{HashMap, HashSet};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-lora/src/target_match.rs"]
mod target_match;
use target_match::{
    PEFT_PREFIX, TRUNK_PREFIX, adapter_key, canonical_module, hf_module_name, is_adapter_key,
    is_scope_targeted_flags, is_targeted_path, moe_role_with, native_key_from_map,
};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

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

// Mirrors `pmetal_models::moe_routing::is_router_path`.
fn ref_is_router_path(path: &str) -> bool {
    path.split('.')
        .any(|segment| matches!(segment, "router" | "gate" | "shared_expert_gate"))
}

fn ref_hf_module_name(path: &str) -> String {
    for variant in [".gemma1.", ".gemma2."] {
        if let Some(at) = path.find(variant) {
            return format!("{}.{}", &path[..at], &path[at + variant.len()..]);
        }
    }
    path.to_string()
}

fn ref_canonical_module(name: &str) -> String {
    let replaced = name.replace("model.language_model.", "model.");
    match replaced.strip_prefix("model.") {
        Some(rest) => rest.to_string(),
        None => replaced,
    }
}

fn ref_is_scope_targeted_flags(
    path: &str,
    tune_vision: bool,
    tune_projector: bool,
    tune_language: bool,
) -> bool {
    if path.contains("vision_tower")
        || path.contains("vision_model")
        || path.contains("visual.")
        || path.starts_with("visual")
    {
        return tune_vision;
    }
    if path.contains("mm_projector")
        || path.contains("multi_modal_projector")
        || path.contains("merger")
        || path.contains("aligner")
        || path.contains("embed_vision")
    {
        return tune_projector;
    }
    if path.contains("language_model")
        || path.contains("model.layers.")
        || path.starts_with("layers.")
    {
        return tune_language;
    }
    true
}

fn ref_moe_role_with(path: &str, is_router: impl Fn(&str) -> bool) -> Option<&'static str> {
    if is_router(path) {
        return Some("a router picks experts by argmax");
    }
    if path.contains(".experts.") {
        return Some("routed experts are read by the stacked expert kernels");
    }
    None
}

fn ref_is_targeted_path(
    path: &str,
    targets: &[String],
    output: Option<&str>,
    is_router: impl Fn(&str) -> bool,
) -> bool {
    if ref_moe_role_with(path, is_router).is_some() {
        return false;
    }
    if targets.is_empty() {
        return output != Some(path);
    }
    let module = ref_canonical_module(&ref_hf_module_name(path));
    for target in targets {
        let target = ref_canonical_module(target);
        if module == target {
            return true;
        }
        if let Some(rest) = module.strip_suffix(target.as_str()) {
            if rest.ends_with('.') {
                return true;
            }
        }
    }
    false
}

fn ref_is_adapter_key(path: &str) -> bool {
    path.ends_with(".lora_a") || path.ends_with(".lora_b") || path.ends_with(".lora_magnitude")
}

fn ref_adapter_key(path: &str) -> String {
    match path.strip_prefix("model.") {
        Some(rest) => rest.to_string(),
        None => path.to_string(),
    }
}

fn ref_native_key_from_map(
    name: &str,
    modules: &HashMap<String, String>,
    has_key: impl Fn(&str) -> bool,
) -> Option<String> {
    if let Some(rest) = name.strip_prefix("base_model.model.") {
        const PARTS: [(&str, &str); 6] = [
            (".lora_A.weight", ".lora_a"),
            (".lora_B.weight", ".lora_b"),
            (".lora_expert_A", ".lora_a"),
            (".lora_expert_B", ".lora_b"),
            (".lora_magnitude_vector.weight", ".lora_magnitude"),
            (".lora_magnitude_vector", ".lora_magnitude"),
        ];
        let (module, native) = PARTS
            .iter()
            .find_map(|(suffix, native)| rest.strip_suffix(suffix).map(|m| (m, *native)))?;
        let key = format!("{}{native}", modules.get(&ref_canonical_module(module))?);
        return if has_key(key.as_str()) {
            Some(key)
        } else {
            None
        };
    }
    if !ref_is_adapter_key(name) {
        return None;
    }
    if has_key(name) {
        return Some(name.to_string());
    }
    let stripped = ref_adapter_key(name);
    if has_key(stripped.as_str()) {
        return Some(stripped);
    }
    None
}

struct Fixtures {
    paths: Vec<String>,
    target_sets: Vec<(Vec<String>, Option<String>)>,
    modules: HashMap<String, String>,
    ours: HashSet<String>,
    peft_and_legacy_keys: Vec<String>,
    canonical_inputs: Vec<String>,
    adapter_inputs: Vec<String>,
    hf_inputs: Vec<String>,
}

fn build_fixtures(layer_offset: usize, layer_count: usize, seed: u64) -> Fixtures {
    let mut paths = Vec::new();
    let attn = ["q_proj", "k_proj", "v_proj", "o_proj"];
    let mlp = ["gate_proj", "up_proj", "down_proj"];

    for layer in layer_offset..(layer_offset + layer_count) {
        for p in attn {
            paths.push(format!("model.layers.{layer}.self_attn.{p}"));
            paths.push(format!("model.language_model.layers.{layer}.self_attn.{p}"));
            paths.push(format!("layers.{layer}.self_attn.{p}"));
        }
        for p in mlp {
            paths.push(format!("model.layers.{layer}.mlp.{p}"));
        }
        if layer % 2 == 0 {
            paths.push(format!("model.layers.gemma1.{layer}.self_attn.q_proj"));
            paths.push(format!("model.layers.gemma2.{layer}.mlp.down_proj"));
            paths.push(format!("model.layers.gemma1.{layer}.mlp.router.proj"));
        }
        if layer % 3 == 0 {
            // MoE routers and routed experts (plus near-misses that must stay eligible).
            paths.push(format!("model.layers.{layer}.mlp.gate"));
            paths.push(format!("model.layers.{layer}.mlp.router"));
            paths.push(format!("model.layers.{layer}.mlp.router.layer"));
            paths.push(format!("model.layers.{layer}.mlp.shared_expert_gate"));
            paths.push(format!("model.layers.{layer}.mlp.experts.gate_proj"));
            paths.push(format!("model.layers.{layer}.mlp.experts.0.gate_proj"));
            paths.push(format!("model.layers.{layer}.mlp.experts.0.down_proj"));
            paths.push(format!("model.layers.{layer}.mlp.experts.0.gate"));
            paths.push(format!("model.layers.{layer}.mlp.experts.router"));
            paths.push(format!("model.layers.{layer}.mlp.experts_gate_proj"));
            paths.push(format!("model.layers.{layer}.mlp.my_router"));
            paths.push(format!("model.layers.{layer}.mlp.experts"));
        }
        if layer % 4 == 0 {
            paths.push(format!(
                "model.vision_tower.encoder.layers.{layer}.self_attn.q_proj"
            ));
            paths.push(format!(
                "vision_model.encoder.layers.{layer}.self_attn.k_proj"
            ));
            paths.push(format!("visual.blocks.{layer}.attn.qkv"));
            paths.push(format!("model.visual.merger.mlp.{layer}"));
            paths.push(format!(
                "model.vision_tower.language_model.layers.{layer}.q_proj"
            ));
            paths.push(format!(
                "model.mm_projector.language_model.layers.{layer}.proj"
            ));
            paths.push(format!("multi_modal_projector.linear_{layer}"));
            paths.push(format!("model.mm_projector.{layer}"));
            paths.push(format!("model.aligner.proj_{layer}"));
            paths.push(format!("model.embed_vision.proj_{layer}"));
        }
    }

    // Special edge cases & standalone names.
    for extra in [
        "lm_head",
        "embed_out",
        "model.embed_tokens",
        "model.norm",
        "router",
        "gate",
        "shared_expert_gate",
        "visual_standalone",
        "experts.0.down_proj",
        "encoder.layer.0.attention.self.query",
        "model.layers.0.self_attn.xq_proj",
        "model.layers.0.self_attn.proj",
        "model.language_model.model.language_model.layers.0.mlp.up_proj",
        "model.layers.gemma1.0.gemma2.1.self_attn.v_proj",
        "custom.non_matching.module",
    ] {
        paths.push(extra.to_string());
    }

    let l0 = layer_offset;
    let l1 = layer_offset + 1;
    let l2 = layer_offset + 2;
    let target_sets = vec![
        (vec![], None),
        (vec![], Some("lm_head".to_string())),
        (vec![], Some("embed_out".to_string())),
        (
            vec![
                "q_proj".to_string(),
                "k_proj".to_string(),
                "v_proj".to_string(),
                "o_proj".to_string(),
                "gate_proj".to_string(),
                "up_proj".to_string(),
                "down_proj".to_string(),
            ],
            Some("lm_head".to_string()),
        ),
        (
            vec![
                format!("model.layers.{l0}.self_attn.q_proj"),
                format!("model.language_model.layers.{l1}.mlp.down_proj"),
                format!("layers.{l2}.self_attn.v_proj"),
                format!("model.layers.gemma1.{l0}.self_attn.q_proj"),
                "embed_out".to_string(),
            ],
            Some("embed_out".to_string()),
        ),
        (
            vec![
                "proj".to_string(),
                "q_proj".to_string(),
                format!("{l0}.self_attn.q_proj"),
                "router".to_string(),
                "experts.0.gate_proj".to_string(),
            ],
            None,
        ),
    ];

    let mut modules = HashMap::new();
    let mut ours = HashSet::new();
    let mut peft_and_legacy_keys = Vec::new();
    let mut canonical_inputs = Vec::new();
    let mut adapter_inputs = Vec::new();
    let mut hf_inputs = Vec::new();

    const ALL_PARTS: [&str; 6] = [
        ".lora_A.weight",
        ".lora_B.weight",
        ".lora_expert_A",
        ".lora_expert_B",
        ".lora_magnitude_vector.weight",
        ".lora_magnitude_vector",
    ];

    for (idx, path) in paths.iter().enumerate() {
        let hf = ref_hf_module_name(path);
        let canon = ref_canonical_module(&hf);
        let stem = ref_adapter_key(path);
        hf_inputs.push(path.clone());
        canonical_inputs.push(path.clone());
        canonical_inputs.push(hf.clone());

        if idx % 2 == 0 {
            modules.insert(canon.clone(), stem.clone());
            let include_all = (idx as u64 ^ seed) % 5 != 0;
            if include_all {
                for suffix in [".lora_a", ".lora_b", ".lora_magnitude"] {
                    let key = if (idx + suffix.len()) % 4 == 0 {
                        format!("model.{stem}{suffix}")
                    } else {
                        format!("{stem}{suffix}")
                    };
                    ours.insert(key);
                }
            }
        }

        // Exercise all 6 PEFT PARTS against model., model.language_model., unprefixed, and gemma names.
        let part = ALL_PARTS[idx % ALL_PARTS.len()];
        peft_and_legacy_keys.push(format!("{PEFT_PREFIX}{hf}{part}"));
        if idx % 3 == 0 {
            peft_and_legacy_keys.push(format!("{PEFT_PREFIX}{canon}{part}"));
        }
        if idx % 5 == 0 {
            peft_and_legacy_keys.push(format!("{PEFT_PREFIX}{path}.lora_C.weight"));
            peft_and_legacy_keys.push(format!("{PEFT_PREFIX}{path}.weight"));
            peft_and_legacy_keys.push(format!("{PEFT_PREFIX}{path}"));
            peft_and_legacy_keys.push(format!("{PEFT_PREFIX}{path}.lora_A.bias"));
        }

        // Exercise legacy adapter keys (direct match, trunk-stripped match, miss) and non-adapter keys.
        let legacy_suffix = match idx % 4 {
            0 => ".lora_a",
            1 => ".lora_b",
            2 => ".lora_magnitude",
            _ => ".weight",
        };
        let legacy = format!("{path}{legacy_suffix}");
        adapter_inputs.push(legacy.clone());
        peft_and_legacy_keys.push(legacy);
        if idx % 7 == 0 {
            let bad = format!("{path}.lora_a.weight");
            adapter_inputs.push(bad.clone());
            peft_and_legacy_keys.push(bad);
        }
    }

    // Explicitly guarantee every one of the 6 PARTS appears as a valid hit AND a miss.
    let probe_mod = format!("model.layers.{l0}.self_attn.q_proj");
    let probe_stem = ref_adapter_key(&probe_mod);
    let probe_canon = ref_canonical_module(&probe_mod);
    modules.insert(probe_canon, probe_stem.clone());
    for suffix in [".lora_a", ".lora_b", ".lora_magnitude"] {
        ours.insert(format!("{probe_stem}{suffix}"));
    }
    for part in ALL_PARTS {
        peft_and_legacy_keys.push(format!("{PEFT_PREFIX}{probe_mod}{part}"));
        peft_and_legacy_keys.push(format!("{PEFT_PREFIX}model.layers.999.missing{part}"));
    }
    // Present in `modules` but absent from `ours` (has_key returns false).
    let absent_mod = format!("model.layers.{}.self_attn.k_proj", layer_offset + 99);
    modules.insert(
        ref_canonical_module(&absent_mod),
        ref_adapter_key(&absent_mod),
    );
    for part in ALL_PARTS {
        peft_and_legacy_keys.push(format!("{PEFT_PREFIX}{absent_mod}{part}"));
    }
    // Legacy direct-hit with `model.` prefix and legacy stripped-hit.
    ours.insert(format!("model.layers.{l0}.direct_only.lora_a"));
    peft_and_legacy_keys.push(format!("model.layers.{l0}.direct_only.lora_a"));
    ours.insert(format!("layers.{l0}.stripped_only.lora_b"));
    peft_and_legacy_keys.push(format!("model.layers.{l0}.stripped_only.lora_b"));
    peft_and_legacy_keys.push(format!("model.layers.{l0}.nowhere.lora_magnitude"));

    Fixtures {
        paths,
        target_sets,
        modules,
        ours,
        peft_and_legacy_keys,
        canonical_inputs,
        adapter_inputs,
        hf_inputs,
    }
}

fn run_pass(fx: &Fixtures) -> usize {
    // Pre-compute oracle outputs outside the counted window.
    let scope_flags = [
        (true, true, true),
        (false, true, true),
        (true, false, true),
        (true, true, false),
        (false, false, false),
    ];

    let mut exp_scope = Vec::with_capacity(fx.paths.len() * scope_flags.len());
    for &(tv, tp, tl) in &scope_flags {
        for path in &fx.paths {
            exp_scope.push(ref_is_scope_targeted_flags(path, tv, tp, tl));
        }
    }

    let mut exp_moe = Vec::with_capacity(fx.paths.len());
    for path in &fx.paths {
        exp_moe.push(ref_moe_role_with(path, ref_is_router_path));
    }

    let mut exp_targeted = Vec::with_capacity(fx.paths.len() * fx.target_sets.len());
    for (targets, output) in &fx.target_sets {
        for path in &fx.paths {
            exp_targeted.push(ref_is_targeted_path(
                path,
                targets,
                output.as_deref(),
                ref_is_router_path,
            ));
        }
    }

    let mut exp_hf = Vec::with_capacity(fx.hf_inputs.len());
    for s in &fx.hf_inputs {
        exp_hf.push(ref_hf_module_name(s));
    }

    let mut exp_canon = Vec::with_capacity(fx.canonical_inputs.len());
    for s in &fx.canonical_inputs {
        exp_canon.push(ref_canonical_module(s));
    }

    let mut exp_is_adapter = Vec::with_capacity(fx.adapter_inputs.len());
    for s in &fx.adapter_inputs {
        exp_is_adapter.push(ref_is_adapter_key(s));
    }

    let mut exp_adapter = Vec::with_capacity(fx.adapter_inputs.len());
    for s in &fx.adapter_inputs {
        exp_adapter.push(ref_adapter_key(s));
    }

    let mut exp_native = Vec::with_capacity(fx.peft_and_legacy_keys.len());
    for name in &fx.peft_and_legacy_keys {
        exp_native.push(ref_native_key_from_map(name, &fx.modules, |k| {
            fx.ours.contains(k)
        }));
    }

    // Reserve verification counters outside the counted window.
    let mut scope_idx = 0usize;
    let mut target_idx = 0usize;

    let before = LIVE.load(Relaxed);
    let start = BYTES.load(Relaxed);

    for &(tv, tp, tl) in &scope_flags {
        for path in &fx.paths {
            let got = is_scope_targeted_flags(
                black_box(path.as_str()),
                black_box(tv),
                black_box(tp),
                black_box(tl),
            );
            assert_eq!(
                black_box(got),
                exp_scope[scope_idx],
                "scope mismatch for {path}"
            );
            scope_idx += 1;
        }
    }

    for (i, path) in fx.paths.iter().enumerate() {
        let got = moe_role_with(black_box(path.as_str()), ref_is_router_path);
        assert_eq!(black_box(got), exp_moe[i], "moe_role mismatch for {path}");
    }

    for (targets, output) in &fx.target_sets {
        for path in &fx.paths {
            let got = is_targeted_path(
                black_box(path.as_str()),
                black_box(targets.as_slice()),
                black_box(output.as_deref()),
                ref_is_router_path,
            );
            assert_eq!(
                black_box(got),
                exp_targeted[target_idx],
                "is_targeted mismatch for {path} with {targets:?} output={output:?}"
            );
            target_idx += 1;
        }
    }

    for (i, s) in fx.hf_inputs.iter().enumerate() {
        let got = hf_module_name(black_box(s.as_str()));
        assert_eq!(
            black_box(&got),
            &exp_hf[i],
            "hf_module_name mismatch for {s}"
        );
    }

    for (i, s) in fx.canonical_inputs.iter().enumerate() {
        let got = canonical_module(black_box(s.as_str()));
        assert_eq!(
            black_box(&got),
            &exp_canon[i],
            "canonical_module mismatch for {s}"
        );
    }

    for (i, s) in fx.adapter_inputs.iter().enumerate() {
        let got = is_adapter_key(black_box(s.as_str()));
        assert_eq!(
            black_box(got),
            exp_is_adapter[i],
            "is_adapter_key mismatch for {s}"
        );
    }

    for (i, s) in fx.adapter_inputs.iter().enumerate() {
        let got = adapter_key(black_box(s.as_str()));
        assert_eq!(
            black_box(&got),
            &exp_adapter[i],
            "adapter_key mismatch for {s}"
        );
    }

    for (i, name) in fx.peft_and_legacy_keys.iter().enumerate() {
        let got = native_key_from_map(black_box(name.as_str()), black_box(&fx.modules), |k| {
            fx.ours.contains(k)
        });
        assert_eq!(
            black_box(&got),
            &exp_native[i],
            "native_key mismatch for {name}"
        );
    }

    let score = BYTES.load(Relaxed) - start;
    assert_eq!(before, LIVE.load(Relaxed), "live heap bytes leaked");
    score
}

fn main() {
    assert_eq!(TRUNK_PREFIX, "model.");
    assert_eq!(PEFT_PREFIX, "base_model.model.");

    // Quick sanity checks on subtle rules.
    assert!(!is_targeted_path(
        "model.layers.0.self_attn.xq_proj",
        &["q_proj".to_string()],
        None,
        ref_is_router_path
    ));
    assert!(!is_targeted_path(
        "model.layers.0.mlp.experts.0.gate_proj",
        &["gate_proj".to_string()],
        None,
        ref_is_router_path
    ));
    assert_eq!(
        moe_role_with("model.layers.0.mlp.experts.0.gate", ref_is_router_path),
        Some("a router picks experts by argmax")
    );
    assert_eq!(
        moe_role_with("model.layers.0.mlp.experts.0.down_proj", ref_is_router_path),
        Some("routed experts are read by the stacked expert kernels")
    );

    // Two independent runs with distinct layer ranges and seeds to catch static caching.
    let fx_a = build_fixtures(0, 16, 0x9e37_79b9_7f4a_7c15);
    let fx_b = build_fixtures(16, 12, 0xbf58_476d_1ce4_e5b9);
    let score_a = run_pass(&fx_a);
    let score_b = run_pass(&fx_b);
    let score = score_a + score_b;
    println!("{{\"score\":{score}}}");
}
