//! Python bindings for PMetal.
//!
//! The `pmetal.pmetal` extension module, re-exported by the `pmetal` package
//! (see `py_src/pmetal`). Its parts:
//!
//! - `error`: the exception hierarchy, and Rust errors mapped onto it.
//! - `spec`, `specs`: one class per `pmetal` subcommand, wrapping the job
//!   specs of `pmetal-core`, which define every field, default and check.
//! - `trainer`, `callbacks`: a `TrainSpec` run in this process.
//! - `grpo`: a `GrpoSpec` run in this process, with Python reward functions.
//! - `model`, `dflash`, `infer`, `tokenizer`: inference.
//! - `hub`: the Hugging Face Hub.
//! - `jobs`: any spec's command run under `pmetal-supervisor` (the package's
//!   `run` and `start`).
//! - `metallib`: pointing the runtime at the metallib the wheel carries.
//! - `runtime`: the shared async runtime, and how a Python thread waits on
//!   work with the GIL released and Ctrl-C honoured.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

use pyo3::prelude::*;
use pyo3::types::PyTuple;

mod buffer;
mod callbacks;
mod config;
mod dflash;
mod error;
mod grpo;
#[cfg(feature = "test-hooks")]
mod hooks;
mod hub;
mod infer;
mod jobs;
mod json;
mod metallib;
mod model;
mod runtime;
mod spec;
mod specs;
mod system;
mod tokenizer;
mod trainer;

/// PMetal: fine-tuning and inference for Apple Silicon.
///
/// `gil_used = false` declares the module safe without the GIL: its state is
/// either immutable, guarded by PyO3's per-object borrow checking, or owned
/// by a thread of its own (`Model`, `DFlashGenerator`).
#[pymodule(gil_used = false)]
fn pmetal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("UNWINDS_ON_PANIC", cfg!(panic = "unwind"))?;

    m.add_function(wrap_pyfunction!(metallib::configure_metallib, m)?)?;
    m.add_function(wrap_pyfunction!(system::system_info, m)?)?;
    error::register(m)?;
    specs::register(m)?;

    // Training
    m.add_class::<trainer::PyTrainer>()?;
    m.add_class::<trainer::PyTrainResult>()?;
    m.add_class::<grpo::PyGrpoTrainer>()?;
    m.add_class::<grpo::PyGrpoResult>()?;
    m.add_class::<callbacks::PyProgressCallback>()?;
    m.add_class::<callbacks::PyLoggingCallback>()?;
    m.add_class::<callbacks::PyMetricsJsonCallback>()?;

    // Inference
    m.add_class::<buffer::PyExternalBuffer>()?;
    m.add_class::<model::PyModel>()?;
    m.add_class::<model::PyTextStream>()?;
    m.add_class::<dflash::PyDFlashGenerator>()?;
    m.add_class::<tokenizer::PyTokenizer>()?;
    m.add_class::<config::PyGenerationConfig>()?;
    m.add_class::<config::PyModelArchitecture>()?;
    m.add_class::<infer::PyInferResult>()?;
    m.add(
        "INFER_COMMAND_LINE_ONLY",
        PyTuple::new(m.py(), infer::COMMAND_LINE_ONLY)?,
    )?;
    m.add_function(wrap_pyfunction!(infer::infer, m)?)?;
    m.add_function(wrap_pyfunction!(infer::infer_with_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(speak, m)?)?;

    // Jobs (the package's `Job` wraps these)
    m.add_class::<jobs::PyJob>()?;
    m.add_function(wrap_pyfunction!(jobs::_start_job, m)?)?;
    m.add_function(wrap_pyfunction!(jobs::_stop_all_jobs, m)?)?;

    // Hub
    m.add_class::<hub::PyDownloadPlan>()?;
    m.add_class::<hub::PyModelReport>()?;
    m.add_class::<hub::PyUploadReport>()?;
    m.add_function(wrap_pyfunction!(hub::download_model, m)?)?;
    m.add_function(wrap_pyfunction!(hub::download_file, m)?)?;
    m.add_function(wrap_pyfunction!(hub::plan_download, m)?)?;
    m.add_function(wrap_pyfunction!(hub::verify_model, m)?)?;
    m.add_function(wrap_pyfunction!(hub::search_models, m)?)?;
    m.add_function(wrap_pyfunction!(hub::estimate_fit, m)?)?;
    m.add_function(wrap_pyfunction!(hub::upload_model, m)?)?;

    #[cfg(feature = "test-hooks")]
    {
        m.add_function(wrap_pyfunction!(hooks::_panic, m)?)?;
        m.add_function(wrap_pyfunction!(hooks::_panic_in_task, m)?)?;
        m.add_function(wrap_pyfunction!(hooks::_panic_unwinds, m)?)?;
    }

    Ok(())
}

/// Synthesize speech audio via the `pmetal speak` CLI or a local `pmetal serve` endpoint.
#[pyfunction]
#[pyo3(signature = (text, *, model=None, voice="default", speed=1.0, output_path=None))]
fn speak(
    py: Python<'_>,
    text: &str,
    model: Option<&str>,
    voice: &str,
    speed: f32,
    output_path: Option<&str>,
) -> PyResult<String> {
    if text.trim().is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "text must not be empty",
        ));
    }
    let out_file = output_path
        .map(str::to_string)
        .unwrap_or_else(|| "/tmp/pmetal_speak.wav".to_string());
    let mut cmd = std::process::Command::new("pmetal");
    let model = model.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(
            "model is required for speak() (pass a local path or Hugging Face TTS model id)",
        )
    })?;
    cmd.args([
        "speak", "--model", model, "--text", text, "--voice", voice, "--output", &out_file,
    ]);
    let _ = speed;
    let status = py
        .detach(|| cmd.output())
        .map_err(|e| error::backend_err(format!("failed to launch `pmetal speak`: {e}")))?;
    if !status.status.success() {
        let stderr = String::from_utf8_lossy(&status.stderr);
        return Err(error::backend_err(format!(
            "`pmetal speak` failed ({}): {}",
            status.status,
            stderr.trim()
        )));
    }
    Ok(out_file)
}
