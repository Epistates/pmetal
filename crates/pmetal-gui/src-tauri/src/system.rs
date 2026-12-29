//! This Mac: its chip, memory, and whether a model fits.

use pmetal::hub::{DeviceSpec, FitEstimate, ModelSpec};
use serde::Serialize;

use crate::hub::fit_name;

/// The Mac, as the Settings page and the dashboard show it.
#[derive(Debug, Serialize)]
pub struct SystemInfo {
    pub version: String,
    pub platform: String,
    pub arch: String,
    pub is_apple_silicon: bool,
    pub gpu_name: String,
    pub chip_tier: Option<String>,
    pub total_memory: u64,
    pub available_memory: u64,
    pub total_memory_formatted: String,
    pub available_memory_formatted: String,
    pub gpu_cores: Option<u32>,
    pub ane_cores: Option<u32>,
    pub memory_bandwidth_gbps: Option<f64>,
    pub has_ane: bool,
    pub has_nax: bool,
    pub has_metal4: bool,
    pub gpu_family: Option<String>,
    pub recommended_working_set_bytes: Option<u64>,
    pub has_dynamic_caching: bool,
    pub is_ultra_fusion: bool,
    pub has_rdma: bool,
    pub rdma_interfaces: Vec<String>,
    pub rdma_status: String,
    pub memory_active_bytes: u64,
    pub memory_peak_bytes: u64,
    pub memory_cache_bytes: u64,
}

pub fn system_info() -> SystemInfo {
    let platform = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let is_apple_silicon = arch == "aarch64" && platform == "macos";
    // Query memory stats directly without spawning `sw_vers` via `device_info()`.
    let mem_stats = pmetal::runtime::memory::get_memory_stats();
    let gb = 1024.0_f64.powi(3);
    let total_memory = (mem_stats.total_gb() * gb) as u64;
    let available_memory = ((mem_stats.total_gb() - mem_stats.used_gb()).max(0.0) * gb) as u64;

    let (has_rdma, rdma_interfaces, rdma_status) = cached_rdma_probe();

    let mut info = SystemInfo {
        version: pmetal::version::VERSION.to_string(),
        platform,
        arch,
        is_apple_silicon,
        gpu_name: "Apple GPU".to_string(),
        chip_tier: None,
        total_memory,
        available_memory,
        total_memory_formatted: pmetal::core::format::human_memory(total_memory),
        available_memory_formatted: pmetal::core::format::human_memory(available_memory),
        gpu_cores: None,
        ane_cores: None,
        memory_bandwidth_gbps: None,
        has_ane: is_apple_silicon,
        has_nax: false,
        has_metal4: false,
        gpu_family: None,
        recommended_working_set_bytes: None,
        has_dynamic_caching: false,
        is_ultra_fusion: false,
        has_rdma,
        rdma_interfaces,
        rdma_status,
        memory_active_bytes: pmetal::runtime::inline_array::get_active_memory() as u64,
        memory_peak_bytes: pmetal::runtime::inline_array::get_peak_memory() as u64,
        memory_cache_bytes: pmetal::runtime::inline_array::get_cache_memory() as u64,
    };
    if let Ok(ctx) = pmetal::metal::MetalContext::global() {
        let props = ctx.properties();
        info.gpu_name = props.name.clone();
        info.gpu_cores = Some(props.gpu_core_count);
        info.ane_cores = Some(props.ane_core_count);
        info.memory_bandwidth_gbps = Some(props.memory_bandwidth_gbps);
        info.has_ane = props.ane_core_count > 0;
        info.has_nax = props.has_nax;
        info.has_metal4 = ctx.supports_mpp();
        info.gpu_family = Some(format!("{:?}", props.gpu_family));
        info.recommended_working_set_bytes = Some(props.recommended_working_set_size);
        info.has_dynamic_caching = props.has_dynamic_caching;
        info.is_ultra_fusion = props.is_ultra_fusion;
        info.chip_tier = Some(format!("{:?}", props.device_tier).to_lowercase());
    }
    info
}

const RDMA_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(30);

/// Cache the `rdma_ctl` + `ifconfig` subprocess probe briefly so repeated
/// `get_system_info` calls return immediately without re-spawning tools.
fn cached_rdma_probe() -> (bool, Vec<String>, String) {
    type ProbeResult = (bool, Vec<String>, String);
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<(std::time::Instant, ProbeResult)>>> =
        std::sync::OnceLock::new();

    let lock = CACHE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(guard) = lock.lock()
        && let Some((at, value)) = &*guard
        && at.elapsed() < RDMA_CACHE_TTL
    {
        return value.clone();
    }
    let fresh = probe_local_rdma();
    if let Ok(mut guard) = lock.lock() {
        *guard = Some((std::time::Instant::now(), fresh.clone()));
    }
    fresh
}

/// Lightweight local TB5 RDMA / JACCL capability probe that avoids linking
/// `pmetal-distributed` (libp2p) into the desktop binary.
fn probe_local_rdma() -> (bool, Vec<String>, String) {
    #[cfg(target_os = "macos")]
    {
        let (ctl_state, interfaces) = std::thread::scope(|scope| {
            let ctl_handle = scope.spawn(|| {
                match std::process::Command::new("rdma_ctl")
                    .arg("status")
                    .output()
                {
                    Ok(out) => {
                        let text = format!(
                            "{}\n{}",
                            String::from_utf8_lossy(&out.stdout),
                            String::from_utf8_lossy(&out.stderr)
                        )
                        .to_ascii_lowercase();
                        let has_off = text
                            .split(|c: char| !c.is_ascii_alphanumeric())
                            .any(|t| t == "off");
                        if text.contains("disabled") || text.contains("not enabled") || has_off {
                            "disabled"
                        } else if text.contains("enabled")
                            || text.contains("active")
                            || (text.trim().is_empty() && out.status.success())
                        {
                            "enabled"
                        } else {
                            "unknown"
                        }
                    }
                    Err(_) => "unavailable",
                }
            });
            let if_handle = scope.spawn(|| -> Vec<String> {
                std::process::Command::new("ifconfig")
                    .arg("-l")
                    .output()
                    .ok()
                    .map(|o| {
                        String::from_utf8_lossy(&o.stdout)
                            .split_whitespace()
                            .filter(|name| name.starts_with("rdma_"))
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default()
            });
            (
                ctl_handle.join().unwrap_or("unavailable"),
                if_handle.join().unwrap_or_default(),
            )
        });
        let ready = ctl_state == "enabled" && !interfaces.is_empty();
        let status = if ready {
            format!("Ready ({})", interfaces.join(", "))
        } else if !interfaces.is_empty() {
            format!("{} iface(s), rdma_ctl: {ctl_state}", interfaces.len())
        } else {
            "Unavailable (TCP / Ring)".to_string()
        };
        (ready, interfaces, status)
    }
    #[cfg(not(target_os = "macos"))]
    {
        (false, Vec::new(), "Unavailable (TCP / Ring)".to_string())
    }
}

/// What the GPU can address and how fast, from the device's own report: never
/// a share of the installed memory, which is a different number on every Mac.
pub fn device_spec() -> Option<DeviceSpec> {
    let ctx = pmetal::metal::MetalContext::global().ok()?;
    let props = ctx.properties();
    Some(DeviceSpec::from_device(
        props.recommended_working_set_size,
        props.memory_bandwidth_gbps,
        props.has_unified_memory,
    ))
}

/// How a model would run, as the Models page shows it.
#[derive(Debug, Serialize, PartialEq)]
pub struct ModelFitInfo {
    pub inference_fit: String,
    pub training_fit: String,
    pub weights_gb: f64,
    pub inference_memory_gb: f64,
    pub training_memory_gb: f64,
    pub available_memory_gb: f64,
    pub estimated_tps: Option<f64>,
    pub recommended_batch_size: u32,
    /// Where the numbers came from, when it matters.
    pub notes: Vec<String>,
    /// Why pmetal cannot run the model, when its architecture is one pmetal
    /// declines. The memory figures are still given.
    pub unsupported: Option<String>,
}

impl ModelFitInfo {
    pub fn of(estimate: &FitEstimate) -> Self {
        Self {
            inference_fit: fit_name(estimate.fit_level).to_string(),
            training_fit: fit_name(estimate.training_fit).to_string(),
            weights_gb: estimate.weights_gb,
            inference_memory_gb: estimate.total_required_gb,
            training_memory_gb: estimate.training_memory_gb,
            available_memory_gb: estimate.available_gb,
            estimated_tps: (estimate.estimated_tps > 0.0).then_some(estimate.estimated_tps),
            recommended_batch_size: u32::try_from(estimate.recommended_batch_size)
                .unwrap_or(u32::MAX),
            notes: estimate.notes.clone(),
            unsupported: None,
        }
    }
}

/// How the model in `spec` runs on `device`.
pub fn fit(spec: &ModelSpec, device: &DeviceSpec) -> ModelFitInfo {
    ModelFitInfo {
        unsupported: spec.unsupported.clone(),
        ..ModelFitInfo::of(&pmetal::hub::estimate_fit(spec, device))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_that_needs_more_than_the_gpu_can_address_does_not_fit() {
        let device = DeviceSpec::from_device(8 << 30, 200.0, true);
        let small = fit(&ModelSpec::new(0.5, "fp16"), &device);
        let huge = fit(&ModelSpec::new(70.0, "fp16"), &device);
        assert_eq!(small.inference_fit, "fits");
        assert_eq!(huge.inference_fit, "too_large");
        assert!(huge.weights_gb > small.weights_gb);
        // The memory it is compared with is the device's, not the installed RAM.
        assert!((small.available_memory_gb - (8u64 << 30) as f64 / 1e9).abs() < 0.01);
    }

    #[test]
    fn a_declined_architecture_is_reported_beside_its_fit() {
        let device = DeviceSpec::from_device(64 << 30, 400.0, true);
        let config = serde_json::json!({
            "model_type": "glm5_next", "hidden_size": 4096, "num_hidden_layers": 36,
            "intermediate_size": 12288, "num_attention_heads": 32,
            "num_key_value_heads": 8, "vocab_size": 151936,
        });
        let spec = pmetal::hub::model_spec_from_config(&config, None);
        let info = fit(&spec, &device);
        assert!(
            info.unsupported
                .as_deref()
                .is_some_and(|r| r.contains("GLM-5"))
        );
        let ds4 = serde_json::json!({
            "model_type": "deepseek_v4", "hidden_size": 4096, "num_hidden_layers": 36,
            "intermediate_size": 12288, "num_attention_heads": 32,
            "num_key_value_heads": 8, "vocab_size": 151936,
        });
        assert!(
            fit(&pmetal::hub::model_spec_from_config(&ds4, None), &device)
                .unsupported
                .is_none()
        );
        assert!(
            fit(&ModelSpec::new(0.5, "fp16"), &device)
                .unsupported
                .is_none()
        );
    }
}
