//! Apple Silicon hardware & live GPU memory telemetry for Python callers.

use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Probe through the bridge's guarded entry point before an MLX allocation
/// can abort the interpreter. Keep imports, tokenization and Hub jobs usable
/// without a device. Failed probes can be retried after configuring MLX.
pub(crate) fn init_device(py: Python<'_>) -> PyResult<()> {
    py.detach(pmetal_runtime::inline_array::init_device)
        .map_err(crate::error::backend_err)
}

/// Return a dictionary describing the Apple Silicon GPU, ANE, Metal 4 / NAX
/// capabilities, and live MLX memory counters.
#[pyfunction]
pub(crate) fn system_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("version", env!("CARGO_PKG_VERSION"))?;
    dict.set_item("platform", std::env::consts::OS)?;
    dict.set_item("arch", std::env::consts::ARCH)?;
    dict.set_item("has_metal4", false)?;
    dict.set_item(
        "total_memory_bytes",
        pmetal_metal::context::system_memory_bytes(),
    )?;
    if let Err(error) = init_device(py) {
        dict.set_item("metal_available", false)?;
        dict.set_item("error", error.to_string())?;
        // No MLX device was initialized, so there are no MLX allocations.
        for key in [
            "memory_active_bytes",
            "memory_peak_bytes",
            "memory_cache_bytes",
        ] {
            dict.set_item(key, 0)?;
        }
        return Ok(dict.unbind());
    }
    let context = pmetal_metal::MetalContext::global();
    dict.set_item("metal_available", context.is_ok())?;
    dict.set_item(
        "memory_active_bytes",
        pmetal_runtime::inline_array::get_active_memory(),
    )?;
    dict.set_item(
        "memory_peak_bytes",
        pmetal_runtime::inline_array::get_peak_memory(),
    )?;
    dict.set_item(
        "memory_cache_bytes",
        pmetal_runtime::inline_array::get_cache_memory(),
    )?;

    if let Ok(ctx) = context {
        let props = ctx.properties();
        dict.set_item("gpu_name", &props.name)?;
        dict.set_item("gpu_family", format!("{:?}", props.gpu_family))?;
        dict.set_item(
            "device_tier",
            format!("{:?}", props.device_tier).to_lowercase(),
        )?;
        dict.set_item("gpu_cores", props.gpu_core_count)?;
        dict.set_item("ane_cores", props.ane_core_count)?;
        dict.set_item("has_ane", ctx.supports_neural_engine())?;
        dict.set_item("has_nax", props.has_nax)?;
        dict.set_item("supports_mpp", ctx.supports_mpp())?;
        dict.set_item("has_metal4", ctx.supports_mpp())?;
        dict.set_item(
            "has_metal4_shaders",
            ctx.pipeline_cache().metal4_library().is_some(),
        )?;
        dict.set_item("has_unified_memory", props.has_unified_memory)?;
        dict.set_item("memory_bandwidth_gbps", props.memory_bandwidth_gbps)?;
        dict.set_item(
            "recommended_working_set_bytes",
            props.recommended_working_set_size,
        )?;
    }

    Ok(dict.unbind())
}
