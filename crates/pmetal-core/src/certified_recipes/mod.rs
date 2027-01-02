//! Certified Apple Silicon out-of-core & resident LoRA recipe registry.
//!
//! Covers every Apple Silicon memory tier from `M1 8G` through `M5 Max 128G`,
//! targeting `Qwen3-0.6B`, `Qwen3-4B`, `Qwen3-8B`, `Qwen3-30B-A3B` (MoE), and
//! `Qwen2.5-72B` (dense), with honest machine matching (`Certified`,
//! `SameMemoryClass`, `Derived`, `NotCertified`) and strict hardware-class
//! qualification without fabricating unmeasured throughput numbers.

use serde::{Deserialize, Serialize};

/// Versioned schema tag for certified Apple Silicon recipe listings.
pub const CERTIFIED_RECIPES_SCHEMA: &str = "pmetal.certified.v1";

/// Canonical Apple Silicon machine classes supported by the certified recipe registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AppleSiliconClass {
    /// Apple M1 with 8 GiB unified memory.
    #[serde(rename = "apple-m1-8gb")]
    M1_8G,
    /// Apple M4 with 16 GiB unified memory.
    #[serde(rename = "apple-m4-16gb")]
    M4_16G,
    /// Apple M4 Pro with 24 GiB unified memory.
    #[serde(rename = "apple-m4-pro-24gb")]
    M4Pro24G,
    /// Apple M4 Pro with 48 GiB unified memory.
    #[serde(rename = "apple-m4-pro-48gb")]
    M4Pro48G,
    /// Apple M4 Max with 64 GiB unified memory.
    #[serde(rename = "apple-m4-max-64gb")]
    M4Max64G,
    /// Apple M4 Max with 128 GiB unified memory.
    #[serde(rename = "apple-m4-max-128gb")]
    M4Max128G,
    /// Apple M5 Max with 64 GiB unified memory (Apple10 NAX).
    #[serde(rename = "apple-m5-max-64gb")]
    M5Max64G,
    /// Apple M5 Max with 128 GiB unified memory (Apple10 NAX).
    #[serde(rename = "apple-m5-max-128gb")]
    M5Max128G,
}

impl AppleSiliconClass {
    /// Human-readable display label (e.g. `"Apple M4 16G"`).
    pub const fn label(self) -> &'static str {
        match self {
            Self::M1_8G => "Apple M1 8G",
            Self::M4_16G => "Apple M4 16G",
            Self::M4Pro24G => "Apple M4 Pro 24G",
            Self::M4Pro48G => "Apple M4 Pro 48G",
            Self::M4Max64G => "Apple M4 Max 64G",
            Self::M4Max128G => "Apple M4 Max 128G",
            Self::M5Max64G => "Apple M5 Max 64G",
            Self::M5Max128G => "Apple M5 Max 128G",
        }
    }

    /// Stable machine-class identifier string.
    pub const fn id(self) -> &'static str {
        match self {
            Self::M1_8G => "apple-m1-8gb",
            Self::M4_16G => "apple-m4-16gb",
            Self::M4Pro24G => "apple-m4-pro-24gb",
            Self::M4Pro48G => "apple-m4-pro-48gb",
            Self::M4Max64G => "apple-m4-max-64gb",
            Self::M4Max128G => "apple-m4-max-128gb",
            Self::M5Max64G => "apple-m5-max-64gb",
            Self::M5Max128G => "apple-m5-max-128gb",
        }
    }

    /// Physical unified memory in GiB for this class.
    pub const fn unified_memory_gib(self) -> u32 {
        match self {
            Self::M1_8G => 8,
            Self::M4_16G => 16,
            Self::M4Pro24G => 24,
            Self::M4Pro48G => 48,
            Self::M4Max64G | Self::M5Max64G => 64,
            Self::M4Max128G | Self::M5Max128G => 128,
        }
    }

    /// Whether this chip exposes Apple10 Neural Accelerators (Metal 4.1 NAX).
    pub const fn has_nax(self) -> bool {
        matches!(self, Self::M5Max64G | Self::M5Max128G)
    }

    /// Chip family token used for exact-class comparison (e.g. `"m4 max"`).
    pub const fn chip_family_key(self) -> &'static str {
        match self {
            Self::M1_8G => "m1",
            Self::M4_16G => "m4",
            Self::M4Pro24G | Self::M4Pro48G => "m4 pro",
            Self::M4Max64G | Self::M4Max128G => "m4 max",
            Self::M5Max64G | Self::M5Max128G => "m5 max",
        }
    }

    /// All canonical Apple Silicon tiers in ascending memory order.
    pub const ALL: &'static [Self] = &[
        Self::M1_8G,
        Self::M4_16G,
        Self::M4Pro24G,
        Self::M4Pro48G,
        Self::M4Max64G,
        Self::M4Max128G,
        Self::M5Max64G,
        Self::M5Max128G,
    ];
}

/// How the active Mac relates to a certified recipe's target machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MachineMatchStatus {
    /// Exact Apple Silicon chip tier and unified memory class match.
    Certified,
    /// Different Apple Silicon chip with at least the required unified memory.
    SameMemoryClass,
    /// Settings derived from a smaller memory class; verify with `pmetal verify --prove-streamed`.
    Derived,
    /// Insufficient unified memory for this recipe.
    NotCertified,
}

/// Training settings for a certified Apple Silicon recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CertifiedMacSettings {
    /// Target Hugging Face model ID (e.g. `"Qwen/Qwen3-30B-A3B-Instruct-2507"`).
    pub model_id: String,
    /// Short model family key for matching (e.g. `"qwen3-30b-a3b"`, `"qwen2.5-72b"`).
    pub model_key: String,
    /// True for Mixture-of-Experts checkpoints.
    pub is_moe: bool,
    /// Execution strategy: `"resident"`, `"qlora"`, or `"streamed_ssd"`.
    pub path: String,
    /// Frozen weight residency: `"ram"` or `"ssd"`.
    pub store: String,
    /// Base quantization (`"none"`, `"nf4"`, `"fp4"`, `"mxfp4"`).
    pub quantization: String,
    /// Whether NF4 double quantization is enabled.
    pub double_quant: bool,
    /// Whether out-of-core layer streaming (`--stream-layers`) is enabled.
    pub stream_layers: bool,
    /// Whether Cut Cross-Entropy (`--cut-cross-entropy`) is enabled.
    pub cut_cross_entropy: bool,
    /// Whether activation gradient checkpointing is enabled.
    pub gradient_checkpointing: bool,
    /// Whether the macOS swap/pressure memory guard is enabled.
    pub memory_guard: bool,
    /// LoRA rank.
    pub lora_r: usize,
    /// LoRA alpha.
    pub lora_alpha: f32,
    /// Sequence length in tokens per micro-batch.
    pub max_seq_len: usize,
    /// Micro-batch size.
    pub batch_size: usize,
    /// Gradient accumulation steps.
    pub gradient_accumulation_steps: usize,
    /// Optimizer name (`"adamw"` or `"adamw_8bit"`).
    pub optimizer: String,
    /// Peak learning rate.
    pub learning_rate: f64,
}

/// One certified Apple Silicon training recipe entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CertifiedMacRecipe {
    /// Stable kebab-case identifier (e.g. `"mac-m4-16g-qwen2.5-72b-ssd"`).
    pub id: String,
    /// Target Apple Silicon machine class.
    pub machine_class: AppleSiliconClass,
    /// Short human-readable summary.
    pub summary: String,
    /// Training hyperparameters and streaming placement.
    pub settings: CertifiedMacSettings,
    /// Expected peak unified memory footprint in GiB (within safe UMA ceiling).
    pub expected_peak_gib: f64,
    /// Minimum free local APFS / USB4 SSD space required (including 10% headroom) in GB.
    pub min_disk_gb: u32,
    /// True when bit-exact streamed equivalence (`pmetal verify --prove-streamed`) applies.
    pub prove_streamed: bool,
}

impl CertifiedMacRecipe {
    /// Evaluate how the current host matches this recipe's certified hardware class.
    pub fn match_host(&self, device_name: &str, unified_memory_gib: f64) -> MachineMatchStatus {
        let required = f64::from(self.machine_class.unified_memory_gib());
        if unified_memory_gib + 1.0 < required {
            return MachineMatchStatus::NotCertified;
        }
        let normalized_chip = normalize_chip_family(device_name);
        let exact_mem = (unified_memory_gib - required).abs() <= 2.0;
        if normalized_chip == self.machine_class.chip_family_key() && exact_mem {
            MachineMatchStatus::Certified
        } else if unified_memory_gib + 1.0 >= required {
            MachineMatchStatus::SameMemoryClass
        } else {
            MachineMatchStatus::Derived
        }
    }

    /// Render a reproducible `pmetal train ...` command implementing this recipe.
    pub fn to_train_command(&self, dataset_placeholder: &str) -> String {
        let s = &self.settings;
        let mut parts = vec![
            "pmetal train".to_owned(),
            format!("--model {}", s.model_id),
            format!("--dataset {dataset_placeholder}"),
            format!("--lora-r {}", s.lora_r),
            format!("--lora-alpha {}", s.lora_alpha),
            format!("--max-seq-len {}", s.max_seq_len),
            format!("--batch-size {}", s.batch_size),
            format!(
                "--gradient-accumulation-steps {}",
                s.gradient_accumulation_steps
            ),
            format!("--optimizer {}", s.optimizer),
            format!("--learning-rate {}", s.learning_rate),
        ];
        if s.stream_layers {
            parts.push("--stream-layers".to_owned());
        } else if s.quantization != "none" {
            parts.push(format!("--quantization {}", s.quantization));
            if s.double_quant {
                parts.push("--double-quant".to_owned());
            }
        }
        if s.cut_cross_entropy {
            parts.push("--cut-cross-entropy".to_owned());
        }
        if !s.memory_guard {
            parts.push("--no-memory-guard".to_owned());
        }
        parts.join(" ")
    }
}

/// Result of matching a [`CertifiedMacRecipe`] against the current host Mac.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CertifiedRecipeMatch {
    /// Recipe identifier.
    pub id: String,
    /// Target model identifier.
    pub model_id: String,
    /// Certified machine class label.
    pub machine_class: AppleSiliconClass,
    /// Host match status (`certified`, `same_memory_class`, `derived`, `not_certified`).
    pub status: MachineMatchStatus,
    /// Execution path (`resident`, `qlora`, `streamed_ssd`).
    pub path: String,
    /// Expected peak unified memory in GiB.
    pub expected_peak_gib: f64,
    /// Minimum free disk space in GB.
    pub min_disk_gb: u32,
    /// Reproducible `pmetal train ...` command.
    pub train_command: String,
}

/// Normalize a Metal device name (e.g. `"Apple M4 Max"`) into a canonical chip family key.
pub fn normalize_chip_family(device_name: &str) -> String {
    let lower = device_name.to_ascii_lowercase();
    for family in [
        "m5 ultra", "m5 max", "m5 pro", "m5", "m4 ultra", "m4 max", "m4 pro", "m4", "m3 ultra",
        "m3 max", "m3 pro", "m3", "m2 ultra", "m2 max", "m2 pro", "m2", "m1 ultra", "m1 max",
        "m1 pro", "m1",
    ] {
        if lower.contains(family) {
            return family.to_owned();
        }
    }
    lower.trim().to_owned()
}

/// Infer total unified memory GiB from a Metal recommended working set size.
pub fn infer_unified_memory_gib(working_set_bytes: u64) -> f64 {
    let ws_gib = working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let est = if ws_gib <= 12.0 {
        ws_gib / 0.70
    } else {
        ws_gib / 0.76
    };
    const TIERS: &[f64] = &[
        8.0, 16.0, 24.0, 32.0, 36.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 512.0,
    ];
    TIERS
        .iter()
        .copied()
        .min_by(|a, b| (a - est).abs().total_cmp(&(b - est).abs()))
        .unwrap_or(est)
}

mod catalog;
pub use catalog::certified_mac_recipes;

/// Find certified recipes matching an optional model query and current Mac hardware.
pub fn match_certified_mac_recipes(
    model_query: Option<&str>,
    device_name: &str,
    unified_memory_gib: f64,
) -> Vec<CertifiedRecipeMatch> {
    let query_norm = model_query.map(normalize_model_token);
    let mut matches: Vec<CertifiedRecipeMatch> = certified_mac_recipes()
        .into_iter()
        .filter(|r| {
            let Some(ref q) = query_norm else {
                return true;
            };
            let key = normalize_model_token(&r.settings.model_key);
            let id = normalize_model_token(&r.settings.model_id);
            q.contains(&key) || id.contains(q.as_str()) || key.contains(q.as_str())
        })
        .filter_map(|r| {
            let status = r.match_host(device_name, unified_memory_gib);
            if status == MachineMatchStatus::NotCertified {
                return None;
            }
            let train_command = r.to_train_command("<data.jsonl>");
            Some(CertifiedRecipeMatch {
                id: r.id,
                model_id: r.settings.model_id,
                machine_class: r.machine_class,
                status,
                path: r.settings.path,
                expected_peak_gib: r.expected_peak_gib,
                min_disk_gb: r.min_disk_gb,
                train_command,
            })
        })
        .collect();

    matches.sort_by(|a, b| {
        let rank = |s: MachineMatchStatus| match s {
            MachineMatchStatus::Certified => 0u8,
            MachineMatchStatus::SameMemoryClass => 1,
            MachineMatchStatus::Derived => 2,
            MachineMatchStatus::NotCertified => 3,
        };
        rank(a.status)
            .cmp(&rank(b.status))
            .then_with(|| {
                b.machine_class
                    .unified_memory_gib()
                    .cmp(&a.machine_class.unified_memory_gib())
            })
            .then_with(|| a.id.cmp(&b.id))
    });
    matches
}

/// Look up a single certified Apple Silicon recipe by exact ID.
pub fn find_certified_mac_recipe(id: &str) -> Option<CertifiedMacRecipe> {
    certified_mac_recipes().into_iter().find(|r| r.id == id)
}

fn normalize_model_token(raw: &str) -> String {
    raw.to_ascii_lowercase()
        .replace(['_', ' '], "-")
        .replace('/', "-")
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn covers_all_required_tiers_and_target_models() {
        let recipes = certified_mac_recipes();
        let mut seen = HashSet::new();
        for r in &recipes {
            assert!(seen.insert(r.id.as_str()), "duplicate id {}", r.id);
            assert!(
                r.expected_peak_gib < f64::from(r.machine_class.unified_memory_gib()),
                "recipe {} peak {:.1} >= class {} GiB",
                r.id,
                r.expected_peak_gib,
                r.machine_class.unified_memory_gib()
            );
            let cmd = r.to_train_command("chats.jsonl");
            assert!(cmd.starts_with("pmetal train --model "));
            if r.settings.stream_layers {
                assert!(cmd.contains("--stream-layers"));
            }
        }
        for tier in AppleSiliconClass::ALL {
            assert!(
                recipes.iter().any(|r| r.machine_class == *tier),
                "missing certified recipe for {tier:?}"
            );
        }
        for key in [
            "qwen3-0.6b",
            "qwen3-4b",
            "qwen3-8b",
            "qwen3-30b-a3b",
            "qwen2.5-72b",
        ] {
            assert!(
                recipes.iter().any(|r| r.settings.model_key == key),
                "missing certified recipe for {key}"
            );
        }
    }

    #[test]
    fn honest_machine_matching_distinguishes_certified_vs_same_memory_class() {
        let r72 = find_certified_mac_recipe("mac-m4-16g-qwen2.5-72b-ssd").unwrap();
        assert_eq!(
            r72.match_host("Apple M4", 16.0),
            MachineMatchStatus::Certified
        );
        assert_eq!(
            r72.match_host("Apple M4 Max", 128.0),
            MachineMatchStatus::SameMemoryClass
        );
        assert_eq!(
            r72.match_host("Apple M1", 8.0),
            MachineMatchStatus::NotCertified
        );

        let m4_max =
            match_certified_mac_recipes(Some("Qwen/Qwen2.5-72B-Instruct"), "Apple M4 Max", 128.0);
        assert!(!m4_max.is_empty());
        assert_eq!(m4_max[0].status, MachineMatchStatus::Certified);
        assert_eq!(m4_max[0].id, "mac-m4-max-128g-qwen2.5-72b");
    }

    #[test]
    fn infers_unified_memory_tiers_from_working_set() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(infer_unified_memory_gib((5.6 * GIB as f64) as u64), 8.0);
        assert_eq!(infer_unified_memory_gib((11.2 * GIB as f64) as u64), 16.0);
        assert_eq!(infer_unified_memory_gib(96 * GIB), 128.0);
    }
}
