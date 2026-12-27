//! Allocation counts for the pure-std GGUF <-> Hugging Face tensor-name maps.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-models/src/gguf_key_map.rs"]
mod gguf_key_map;

use gguf_key_map::{
    gguf_to_hf_name, gguf_to_hf_name_gemma, hf_to_gguf_name, hf_to_gguf_name_gemma,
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

// ---------------------------------------------------------------------------
// Deterministic PRNG (splitmix64).
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

// ---------------------------------------------------------------------------
// Independent reference oracle, table driven (no code shared with the target).
// ---------------------------------------------------------------------------

/// Generic (Llama-family / Qwen / DeepSeek / MoE) GGUF block suffix -> HF suffix.
const GGUF_TO_HF: &[(&str, &str)] = &[
    ("attn_norm.weight", "input_layernorm.weight"),
    ("attn_q.weight", "self_attn.q_proj.weight"),
    ("attn_k.weight", "self_attn.k_proj.weight"),
    ("attn_v.weight", "self_attn.v_proj.weight"),
    ("attn_output.weight", "self_attn.o_proj.weight"),
    ("ffn_norm.weight", "post_attention_layernorm.weight"),
    ("ffn_gate.weight", "mlp.gate_proj.weight"),
    ("ffn_up.weight", "mlp.up_proj.weight"),
    ("ffn_down.weight", "mlp.down_proj.weight"),
    ("ffn_gate_inp.weight", "mlp.gate.weight"),
    ("ffn_gate_exps.weight", "mlp.experts.gate_proj.weight"),
    ("ffn_up_exps.weight", "mlp.experts.up_proj.weight"),
    ("ffn_down_exps.weight", "mlp.experts.down_proj.weight"),
    (
        "ffn_gate_shexp.weight",
        "mlp.shared_expert.gate_proj.weight",
    ),
    ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
    (
        "ffn_down_shexp.weight",
        "mlp.shared_expert.down_proj.weight",
    ),
    ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight"),
    ("attn_q_norm.weight", "self_attn.q_norm.weight"),
    ("attn_k_norm.weight", "self_attn.k_norm.weight"),
    ("attn_q_a.weight", "self_attn.q_a_proj.weight"),
    ("attn_q_b.weight", "self_attn.q_b_proj.weight"),
    ("attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight"),
    (
        "attn_kv_a_mqa.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
    ),
    ("attn_kv_b.weight", "self_attn.kv_b_proj.weight"),
    ("attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight"),
    ("attn_post_norm.weight", "post_attention_layernorm.weight"),
    (
        "post_attention_norm.weight",
        "post_attention_layernorm.weight",
    ),
];

/// Gemma 2 / 3 / 4 GGUF block suffix -> HF suffix.
const GGUF_TO_HF_GEMMA: &[(&str, &str)] = &[
    ("attn_norm.weight", "input_layernorm.weight"),
    (
        "post_attention_norm.weight",
        "post_attention_layernorm.weight",
    ),
    ("attn_q.weight", "self_attn.q_proj.weight"),
    ("attn_k.weight", "self_attn.k_proj.weight"),
    ("attn_v.weight", "self_attn.v_proj.weight"),
    ("attn_output.weight", "self_attn.o_proj.weight"),
    ("attn_q_norm.weight", "self_attn.q_norm.weight"),
    ("attn_k_norm.weight", "self_attn.k_norm.weight"),
    ("ffn_norm.weight", "pre_feedforward_layernorm.weight"),
    ("post_ffw_norm.weight", "post_feedforward_layernorm.weight"),
    ("ffn_gate.weight", "mlp.gate_proj.weight"),
    ("ffn_up.weight", "mlp.up_proj.weight"),
    ("ffn_down.weight", "mlp.down_proj.weight"),
    ("layer_output_scale.weight", "layer_scalar"),
];

/// Generic HF block suffix -> GGUF suffix (including router / MLX aliases).
const HF_TO_GGUF: &[(&str, &str)] = &[
    ("input_layernorm.weight", "attn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.router.weight", "ffn_gate_inp.weight"),
    ("block_sparse_moe.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("mlp.experts.gate_proj.weight", "ffn_gate_exps.weight"),
    ("mlp.experts.up_proj.weight", "ffn_up_exps.weight"),
    ("mlp.experts.down_proj.weight", "ffn_down_exps.weight"),
    ("mlp.switch_mlp.gate_proj.weight", "ffn_gate_exps.weight"),
    ("mlp.switch_mlp.up_proj.weight", "ffn_up_exps.weight"),
    ("mlp.switch_mlp.down_proj.weight", "ffn_down_exps.weight"),
    (
        "mlp.shared_expert.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_expert.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    (
        "mlp.shared_experts.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_experts.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_experts.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
];

/// Gemma-only HF suffix -> GGUF suffix overrides.
const HF_TO_GGUF_GEMMA: &[(&str, &str)] = &[
    (
        "post_attention_layernorm.weight",
        "post_attention_norm.weight",
    ),
    ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
    ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
    ("layer_scalar", "layer_output_scale.weight"),
];

fn lookup<'a>(table: &[(&str, &'a str)], key: &str) -> Option<&'a str> {
    table.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// What `str::parse::<usize>()` accepts on a 64-bit host: an optional `+`, then
/// one or more ASCII digits whose value fits in 64 bits.
fn oracle_is_usize(text: &str) -> bool {
    let bytes = text.as_bytes();
    let digits = match bytes.first() {
        Some(b'+') => &bytes[1..],
        _ => bytes,
    };
    if digits.is_empty() || !digits.iter().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut value: u128 = 0;
    for &digit in digits {
        value = value * 10 + u128::from(digit - b'0');
        if value > u128::from(u64::MAX) {
            return false;
        }
    }
    true
}

/// A bias is named as the weight beside it, when that weight maps at all.
fn oracle_with_bias(name: &str, core: &dyn Fn(&str) -> String) -> String {
    if name.len() >= 5 && name.ends_with(".bias") {
        let weight = format!("{}.weight", &name[..name.len() - 5]);
        let mapped = core(&weight);
        if mapped != weight && mapped.ends_with(".weight") {
            return format!("{}.bias", &mapped[..mapped.len() - 7]);
        }
        return name.to_owned();
    }
    core(name)
}

fn oracle_gguf_block(name: &str, table: &[(&str, &str)]) -> Option<String> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let (layer, tail) = (&rest[..dot], &rest[dot + 1..]);
    let mapped = lookup(table, tail).unwrap_or(tail);
    Some(["model.layers.", layer, ".", mapped].concat())
}

fn oracle_gguf_to_hf(name: &str) -> String {
    let core = |n: &str| -> String {
        match n {
            "token_embd.weight" => return "model.embed_tokens.weight".to_owned(),
            "output_norm.weight" => return "model.norm.weight".to_owned(),
            "output.weight" => return "lm_head.weight".to_owned(),
            _ => {}
        }
        oracle_gguf_block(n, GGUF_TO_HF).unwrap_or_else(|| n.to_owned())
    };
    oracle_with_bias(name, &core)
}

fn oracle_gguf_to_hf_gemma(name: &str) -> String {
    match name {
        "token_embd.weight" => return "model.embed_tokens.weight".to_owned(),
        "output_norm.weight" => return "model.norm.weight".to_owned(),
        "output.weight" => return "lm_head.weight".to_owned(),
        _ => {}
    }
    oracle_gguf_block(name, GGUF_TO_HF_GEMMA).unwrap_or_else(|| name.to_owned())
}

fn oracle_hf_block(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix("model.layers.")?;
    let dot = rest.find('.')?;
    let (layer, suffix) = (&rest[..dot], &rest[dot + 1..]);
    oracle_is_usize(layer).then_some((layer, suffix))
}

fn oracle_hf_to_gguf(name: &str) -> String {
    let core = |n: &str| -> String {
        match n {
            "model.embed_tokens.weight" => return "token_embd.weight".to_owned(),
            "model.norm.weight" => return "output_norm.weight".to_owned(),
            "lm_head.weight" => return "output.weight".to_owned(),
            _ => {}
        }
        match oracle_hf_block(n) {
            Some((layer, suffix)) => {
                let mapped = lookup(HF_TO_GGUF, suffix).unwrap_or(suffix);
                ["blk.", layer, ".", mapped].concat()
            }
            None => n.to_owned(),
        }
    };
    oracle_with_bias(name, &core)
}

fn oracle_hf_to_gguf_gemma(name: &str) -> String {
    if let Some((layer, suffix)) = oracle_hf_block(name)
        && let Some(mapped) = lookup(HF_TO_GGUF_GEMMA, suffix)
    {
        return ["blk.", layer, ".", mapped].concat();
    }
    oracle_hf_to_gguf(name)
}

// ---------------------------------------------------------------------------
// Corpus: names of every architecture family, plus PRNG-driven edge cases.
// ---------------------------------------------------------------------------

fn push_block(names: &mut Vec<String>, prefix: &str, layers: usize, suffixes: &[&str]) {
    for layer in 0..layers {
        for suffix in suffixes {
            names.push(format!("{prefix}{layer}.{suffix}"));
        }
    }
}

fn gguf_family(names: &mut Vec<String>, layers: usize) {
    let llama = [
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "ffn_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "rope_freqs.weight",
    ];
    // Llama 3 / Mistral.
    push_block(names, "blk.", layers, &llama);
    // Qwen2: biases on q/k/v.
    push_block(
        names,
        "blk.",
        layers,
        &[
            "attn_q.bias",
            "attn_k.bias",
            "attn_v.bias",
            "attn_output.bias",
        ],
    );
    // Qwen3 / Qwen3.5 hybrid: q/k norm, post norm, gated delta-net parts.
    push_block(
        names,
        "blk.",
        layers,
        &[
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "attn_post_norm.weight",
            "post_attention_norm.weight",
            "ssm_a",
            "ssm_conv1d.weight",
            "ssm_in.weight",
            "attn_qkv.weight",
            "attn_gate.weight",
        ],
    );
    // Gemma 2 / 3 / 4.
    push_block(
        names,
        "blk.",
        layers,
        &[
            "post_ffw_norm.weight",
            "layer_output_scale.weight",
            "layer_output_scale.bias",
            "post_attention_norm.bias",
            "ffn_norm.bias",
            "inp_gate.weight",
            "proj.weight",
            "post_norm.weight",
        ],
    );
    // DeepSeek V2 / V3 MLA + MoE with shared experts.
    push_block(
        names,
        "blk.",
        layers,
        &[
            "attn_q_a.weight",
            "attn_q_b.weight",
            "attn_q_a_norm.weight",
            "attn_kv_a_mqa.weight",
            "attn_kv_b.weight",
            "attn_kv_a_norm.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "ffn_gate_inp.weight",
            "exp_probs_b.bias",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_inp.bias",
            "ffn_up_exps.bias",
        ],
    );
    // Per-expert tensors of older Mixtral-style GGUFs.
    for layer in 0..layers.min(6) {
        for expert in 0..16 {
            for part in ["ffn_gate", "ffn_up", "ffn_down"] {
                names.push(format!("blk.{layer}.{part}.{expert}.weight"));
            }
        }
    }
    // Vision / audio towers and projectors.
    push_block(
        names,
        "v.blk.",
        layers.min(32),
        &[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_out.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "ln1.weight",
            "ln2.weight",
            "attn_q.bias",
        ],
    );
    push_block(
        names,
        "a.blk.",
        layers.min(24),
        &[
            "attn_q.weight",
            "attn_out.weight",
            "conv_dw.weight",
            "ffn_norm.weight",
            "ffn_up.bias",
        ],
    );
    for fixed in [
        "token_embd.weight",
        "token_embd.bias",
        "output_norm.weight",
        "output_norm.bias",
        "output.weight",
        "output.bias",
        "rope_freqs.weight",
        "v.patch_embd.weight",
        "v.position_embd.weight",
        "v.post_ln.weight",
        "mm.input_projection.weight",
        "mm.0.weight",
        "mm.2.bias",
        "a.conv1d.1.weight",
        "a.position_embd.weight",
        "per_layer_token_embd.weight",
        "blk.0",
        "blk.0.",
        "blk..attn_q.weight",
        "blk.x.attn_q.weight",
        "blk.0.attn_q.weight.extra",
        "blk",
        "blk.",
        ".bias",
        ".weight",
        "",
    ] {
        names.push(fixed.to_owned());
    }
}

fn hf_family(names: &mut Vec<String>, layers: usize) {
    let llama = [
        "input_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "post_attention_layernorm.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "self_attn.rotary_emb.inv_freq",
    ];
    push_block(names, "model.layers.", layers, &llama);
    // Qwen2 biases, Qwen3 q/k norm.
    push_block(
        names,
        "model.layers.",
        layers,
        &[
            "self_attn.q_proj.bias",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.bias",
            "self_attn.o_proj.bias",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "mlp.gate_proj.bias",
        ],
    );
    // Gemma 2 / 3 / 4.
    push_block(
        names,
        "model.layers.",
        layers,
        &[
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "layer_scalar",
            "post_attention_layernorm.bias",
            "pre_feedforward_layernorm.bias",
            "post_feedforward_layernorm.bias",
        ],
    );
    // Mixtral / Qwen-MoE / DeepSeek / MLX stacked experts.
    push_block(
        names,
        "model.layers.",
        layers,
        &[
            "block_sparse_moe.gate.weight",
            "mlp.router.weight",
            "mlp.gate.weight",
            "mlp.gate.bias",
            "mlp.gate.e_score_correction_bias",
            "mlp.experts.gate_proj.weight",
            "mlp.experts.up_proj.weight",
            "mlp.experts.down_proj.weight",
            "mlp.switch_mlp.gate_proj.weight",
            "mlp.switch_mlp.up_proj.weight",
            "mlp.switch_mlp.down_proj.weight",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert.down_proj.weight",
            "mlp.shared_experts.gate_proj.weight",
            "mlp.shared_experts.up_proj.weight",
            "mlp.shared_experts.down_proj.weight",
            "mlp.shared_expert_gate.weight",
            "mlp.shared_expert_gate.bias",
            "self_attn.q_a_proj.weight",
            "self_attn.q_b_proj.weight",
            "self_attn.q_a_layernorm.weight",
            "self_attn.kv_a_proj_with_mqa.weight",
            "self_attn.kv_b_proj.weight",
            "self_attn.kv_a_layernorm.weight",
        ],
    );
    for layer in 0..layers.min(6) {
        for expert in 0..16 {
            for part in ["w1", "w2", "w3"] {
                names.push(format!(
                    "model.layers.{layer}.block_sparse_moe.experts.{expert}.{part}.weight"
                ));
            }
            for part in ["gate_proj", "up_proj", "down_proj"] {
                names.push(format!(
                    "model.layers.{layer}.mlp.experts.{expert}.{part}.weight"
                ));
            }
        }
    }
    // Vision / audio towers and multimodal projectors.
    push_block(
        names,
        "model.vision_tower.vision_model.encoder.layers.",
        layers.min(32),
        &[
            "self_attn.q_proj.weight",
            "self_attn.out_proj.bias",
            "mlp.fc1.weight",
            "layer_norm1.weight",
        ],
    );
    push_block(
        names,
        "model.audio_tower.layers.",
        layers.min(24),
        &[
            "self_attn.q_proj.weight",
            "fc1.bias",
            "final_layer_norm.weight",
        ],
    );
    push_block(
        names,
        "model.language_model.layers.",
        layers.min(40),
        &["self_attn.q_proj.weight", "mlp.down_proj.bias"],
    );
    push_block(
        names,
        "visual.blocks.",
        layers.min(32),
        &["attn.qkv.weight", "attn.proj.bias", "mlp.fc1.weight"],
    );
    for fixed in [
        "model.embed_tokens.weight",
        "model.embed_tokens.bias",
        "model.norm.weight",
        "model.norm.bias",
        "lm_head.weight",
        "lm_head.bias",
        "model.layers.",
        "model.layers.0",
        "model.layers.0.",
        "model.layers..self_attn.q_proj.weight",
        "model.layers.x.self_attn.q_proj.weight",
        "model.layers.-1.self_attn.q_proj.weight",
        "model.layers.+3.self_attn.q_proj.weight",
        "model.layers.007.mlp.up_proj.weight",
        "model.layers.18446744073709551615.self_attn.q_proj.weight",
        "model.layers.18446744073709551616.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.weight.extra",
        "model.multi_modal_projector.linear_1.weight",
        "multi_modal_projector.mm_input_projection_weight",
        "model.vision_tower.patch_embedder.input_proj.weight",
        "model.audio_tower.subsample_conv_projection.conv_0.weight",
        "model.embed_vision.embedding_projection.weight",
    ] {
        names.push(fixed.to_owned());
    }
}

const WEIRD_LAYERS: &[&str] = &[
    "",
    "x",
    "+7",
    "007",
    "-1",
    " 1",
    "1 ",
    "0x10",
    "99999999999999999999",
    "٣",
    "1_0",
];

const MUTATION_TAILS: &[&str] = &[
    ".bias",
    ".weight",
    ".weight.bias",
    ".bias.weight",
    ".extra",
    "..",
    ".",
    "é.weight",
];

fn mutate(rng: &mut Rng, base: &str) -> String {
    let mut name = base.to_owned();
    for _ in 0..1 + rng.below(3) {
        match rng.below(9) {
            0 => {
                // Truncate at an ASCII boundary (names are ASCII unless mutated below).
                if name.is_ascii() && !name.is_empty() {
                    let cut = rng.below(name.len() + 1);
                    name.truncate(cut);
                }
            }
            1 => name.push_str(rng.pick(MUTATION_TAILS)),
            2 => {
                // Replace the layer index of a `.N.` segment.
                let weird = *rng.pick(WEIRD_LAYERS);
                let parts: Vec<&str> = name.splitn(4, '.').collect();
                if parts.len() == 4 && parts[0] == "blk" {
                    name = format!("blk.{weird}.{}.{}", parts[2], parts[3]);
                } else if let Some(rest) = name.strip_prefix("model.layers.")
                    && let Some((_, tail)) = rest.split_once('.')
                {
                    name = format!("model.layers.{weird}.{tail}");
                }
            }
            3 => {
                if let Some(stem) = name.strip_suffix(".weight") {
                    name = format!("{stem}.bias");
                } else if let Some(stem) = name.strip_suffix(".bias") {
                    name = format!("{stem}.weight");
                }
            }
            4 => {
                name = format!(
                    "{}{name}",
                    rng.pick(&["model.", "module.", "language_model.", "_"])
                )
            }
            5 => name = name.replacen('.', "..", 1),
            6 => name = name.to_uppercase(),
            7 => {
                let long = "layer_".repeat(1 + rng.below(40));
                name = format!("blk.{}.{long}.weight", rng.below(500));
            }
            _ => {
                let long = "sub.".repeat(1 + rng.below(30));
                name = format!("model.layers.{}.{long}weight", rng.below(500));
            }
        }
    }
    name
}

fn build_corpus(round: usize) -> Vec<String> {
    let mut rng = Rng(0x6b65_796d_6170_0000 ^ (round as u64).wrapping_mul(0x9e37_79b9));
    // Different depth regimes per round so the two passes are independent.
    let layers = [32, 61][round % 2] + rng.below(8);
    let mut base = Vec::new();
    gguf_family(&mut base, layers);
    hf_family(&mut base, layers);
    let mut names = base.clone();
    for _ in 0..2500 {
        let pick = rng.pick(&base).clone();
        names.push(mutate(&mut rng, &pick));
    }
    // Shuffle deterministically.
    for i in (1..names.len()).rev() {
        let j = rng.below(i + 1);
        names.swap(i, j);
    }
    names
}

fn run_round(round: usize) -> usize {
    let names = build_corpus(round);
    assert!(
        names.len() >= 5000,
        "corpus too small: {} names in round {round}",
        names.len()
    );

    // Expected values come from the independent oracle, outside the measured section.
    let expected: Vec<[String; 4]> = names
        .iter()
        .map(|n| {
            [
                oracle_gguf_to_hf(n),
                oracle_gguf_to_hf_gemma(n),
                oracle_hf_to_gguf(n),
                oracle_hf_to_gguf_gemma(n),
            ]
        })
        .collect();
    let changed: usize = expected
        .iter()
        .zip(&names)
        .map(|(e, n)| e.iter().filter(|m| *m != n).count())
        .sum();
    assert!(
        changed >= names.len(),
        "oracle exercised too few renames: {changed}"
    );

    let before = LIVE.load(Relaxed);
    let mut outputs: Vec<[String; 4]> = Vec::with_capacity(names.len());
    let start = BYTES.load(Relaxed);
    for name in &names {
        let name = black_box(name.as_str());
        outputs.push([
            black_box(gguf_to_hf_name(black_box(name))),
            black_box(gguf_to_hf_name_gemma(black_box(name))),
            black_box(hf_to_gguf_name(black_box(name))),
            black_box(hf_to_gguf_name_gemma(black_box(name))),
        ]);
    }
    let score = BYTES.load(Relaxed) - start;

    for ((name, want), got) in names.iter().zip(&expected).zip(&outputs) {
        let labels = [
            "gguf_to_hf_name",
            "gguf_to_hf_name_gemma",
            "hf_to_gguf_name",
            "hf_to_gguf_name_gemma",
        ];
        for k in 0..4 {
            assert_eq!(got[k], want[k], "{} mismatch for {name:?}", labels[k]);
        }
    }
    drop(outputs);
    assert_eq!(
        before,
        LIVE.load(Relaxed),
        "heap leak detected (round {round})"
    );
    score
}

fn main() {
    // Guard the oracle's own tables against accidental drift in size.
    assert_eq!(GGUF_TO_HF.len(), 27);
    assert_eq!(GGUF_TO_HF_GEMMA.len(), 14);
    assert_eq!(HF_TO_GGUF.len(), 27);
    assert_eq!(HF_TO_GGUF_GEMMA.len(), 4);
    let mut score = 0usize;
    score += run_round(0);
    score += run_round(1);
    println!("{{\"score\":{score}}}");
}
