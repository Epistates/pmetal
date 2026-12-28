//! Job lifecycle, forms, logs, step history, and trained adapter commands.

#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

/// Why a job did not start.
#[derive(Debug, Serialize)]
pub struct StartFailure {
    pub message: String,
    /// The fields of the form that are wrong, each with what is wrong.
    pub issues: Vec<FieldIssue>,
}

impl From<StartError> for StartFailure {
    fn from(e: StartError) -> Self {
        match e {
            StartError::Message(m) => Self {
                message: m.message().to_string(),
                issues: Vec::new(),
            },
            StartError::Invalid(issues) => Self {
                message: issues
                    .iter()
                    .take(3)
                    .map(|i| {
                        if i.field.is_empty() {
                            i.message.clone()
                        } else {
                            format!("{}: {}", i.field.replace('_', " "), i.message)
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("; "),
                issues,
            },
        }
    }
}

/// The form of every job the app can start.
#[tauri::command]
pub async fn list_job_forms() -> Result<Vec<FormInfo>> {
    Ok(kinds::all().iter().map(|k| k.form()).collect())
}

#[tauri::command]
pub async fn start_job(
    state: State<'_, AppState>,
    kind: String,
    values: BTreeMap<String, String>,
) -> std::result::Result<JobView, StartFailure> {
    let token = state.token_for_hub().await;
    let jobs = state.jobs.clone();
    tokio::task::spawn_blocking(move || jobs.start(&kind, &values, token.as_ref()))
        .await
        .map_err(|e| StartFailure::from(StartError::Message(AppError::new(e.to_string()))))?
        .map_err(StartFailure::from)
}

#[tauri::command]
pub async fn stop_job(state: State<'_, AppState>, job_id: String) -> Result<()> {
    state.jobs.stop(&job_id)
}

#[tauri::command]
pub async fn set_job_lr(
    state: State<'_, AppState>,
    job_id: String,
    command: pmetal::core::LrControlCommand,
) -> Result<()> {
    state.jobs.steer(&job_id, &command)
}

#[tauri::command]
pub async fn forget_job(state: State<'_, AppState>, job_id: String) -> Result<()> {
    state.jobs.forget(&job_id)
}

#[tauri::command]
pub async fn list_jobs(state: State<'_, AppState>) -> Result<Vec<JobView>> {
    Ok(state.jobs.list())
}

#[tauri::command]
pub async fn job_output(
    state: State<'_, AppState>,
    job_id: String,
    tail: Option<usize>,
    since: Option<u64>,
) -> Result<OutputPage> {
    state
        .jobs
        .output(&job_id, tail.unwrap_or(500).min(5000), since)
}

#[tauri::command]
pub async fn job_steps(
    state: State<'_, AppState>,
    job_id: String,
    since: Option<u64>,
) -> Result<StepPage> {
    state.jobs.steps(&job_id, since.unwrap_or(0))
}

#[tauri::command]
pub async fn list_trained_adapters(state: State<'_, AppState>) -> Result<Vec<TrainedAdapter>> {
    let root = state.paths.output_root.clone();
    tokio::task::spawn_blocking(move || adapters::scan(&root))
        .await
        .map_err(|e| AppError::new(e.to_string()))
}
