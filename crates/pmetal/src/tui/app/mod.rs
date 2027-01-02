//! Main application state, the event loop and drawing.
//!
//! The pieces live beside this file: `input` turns keys into actions, `runs`
//! starts and follows jobs, `modals` handles what dialogs answer, `forms` holds
//! the tabs that run a job from a form.

mod forms;
mod input;
mod modals;
mod runs;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_sota;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Widget};

use crate::tui::event::{AppMsg, Event, EventHandler};
use crate::tui::jobs::JobHub;
use crate::tui::modal::Modal;
use crate::tui::mouse::{HitRegistry, SplitRatios, with_hits};
use crate::tui::tabs::{
    ClusterTab, DashboardTab, DatasetsTab, DeviceTab, InferenceTab, JobsTab, ModelsTab, PluginsTab,
    Tab,
};
use crate::tui::terminal::{TerminalSession, guard_jobs};
use crate::tui::theme::{ColorDepth, Theme, ThemeId, load_saved_theme_id, theme, with_theme};
use crate::tui::widgets::{Footer, Header};

pub use forms::Forms;

/// Below this size the interface asks for a bigger terminal instead of
/// drawing into a space its layouts do not fit.
pub const MIN_SIZE: (u16, u16) = (60, 14);
/// The fastest the screen is redrawn, however much is happening.
const FRAME: Duration = Duration::from_millis(33);
/// How long a note in the footer stays.
const NOTICE_FOR: Duration = Duration::from_secs(5);
/// Events handled between two draws at most, so a flood of output cannot
/// keep the screen from updating.
const EVENTS_PER_FRAME: usize = 512;

/// Optional directory overrides for isolated testing of background scans.
#[derive(Debug, Clone)]
pub struct ScanRoots {
    pub hub_cache: PathBuf,
    pub output_root: PathBuf,
    pub local_dirs: Vec<PathBuf>,
    pub history_roots: Vec<PathBuf>,
}

/// What the interface needs from the machine and the command line.
pub struct Environment {
    /// The Metal device's report, if there is a device.
    pub device: Option<crate::tui::tabs::DeviceInfo>,
    /// What the GPU can address, for the fit estimates.
    pub device_spec: Option<pmetal_hub::DeviceSpec>,
    /// Installed memory in bytes.
    pub installed_memory: u64,
    /// The `pmetal` binary jobs run.
    pub binary: PathBuf,
    /// A metrics file for the monitor to follow.
    pub metrics_file: Option<PathBuf>,
    /// The tab to open on.
    pub start_tab: Tab,
    /// Optional scan root overrides (used by tests to avoid scanning real caches).
    pub scan_roots: Option<ScanRoots>,
}

/// What a dialog is about, so its answer reaches the right place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Pending {
    /// Choosing a model for a field of a form.
    PickModel {
        tab: Tab,
        field: String,
    },
    /// Choosing a dataset for a field of a form.
    PickDataset {
        tab: Tab,
        field: String,
    },
    /// "Start this job?" for a form tab.
    Start(Tab),
    /// Choosing the model to chat with.
    InferenceModel,
    /// Choosing the base model of a LoRA adapter to chat with.
    InferenceBase(String),
    /// Choosing the base model of a LoRA adapter to fuse.
    FuseBase(String),
    /// "Fuse this adapter?"
    FuseStart,
    /// "Chat with what the run wrote to this directory?"
    TestInference(PathBuf),
    DownloadModel,
    HfSearch,
    AddModelDir,
    AddDatasetDir,
    ConvertDataset,
    /// Editing the chat session system prompt.
    EditSystemPrompt,
    /// Editing a text-modal setting in the Inference sidebar.
    EditChatSetting(crate::tui::tabs::InferenceSetting),
    /// Changing the learning rate of the job writing to this directory.
    SetLearningRate(PathBuf),
    /// Choosing a local model to run `pmetal cluster preview` against.
    ClusterPreviewModel,
    /// "Quit and stop the running jobs?"
    Quit,
}

/// Top-level application state.
pub struct App {
    /// The event loop should end.
    pub(crate) should_quit: bool,
    /// Jobs are being stopped on the way out.
    pub(crate) stopping: bool,
    pub(crate) active_tab: Tab,
    /// Whether mouse capture is wanted (F2 toggles it).
    pub(crate) mouse_wanted: bool,

    pub(crate) dashboard: DashboardTab,
    pub(crate) device: DeviceTab,
    pub(crate) models: ModelsTab,
    pub(crate) datasets: DatasetsTab,
    pub(crate) inference: InferenceTab,
    pub(crate) jobs: JobsTab,
    pub(crate) cluster: ClusterTab,
    pub(crate) plugins: PluginsTab,
    pub(crate) forms: Forms,

    /// Live theme state.
    pub(crate) theme_id: ThemeId,
    pub(crate) theme_depth: ColorDepth,
    pub(crate) persist_theme: bool,
    /// Frame-published mouse hit-testing registry + drag state.
    pub(crate) hits: HitRegistry,
    /// User-adjustable split ratios (updated by divider drag).
    pub(crate) splits: SplitRatios,
    /// Last rendered content rect (used for divider drag geometry).
    pub(crate) content_area: Rect,

    /// Modal dialog stack (topmost is rendered last / receives keys first).
    pub(crate) modal_stack: Vec<Modal>,
    /// What the topmost dialog is about.
    pub(crate) pending: Option<Pending>,
    /// Pending actions for underlying modals while a nested modal sits on top.
    pub(crate) pending_backup: Vec<Option<Pending>>,

    /// The jobs; present once the event loop is running (or a test attaches).
    pub(crate) hub: Option<JobHub>,
    pub(crate) tx: Option<tokio::sync::mpsc::Sender<AppMsg>>,
    binary: PathBuf,

    /// Cancels the Hugging Face search in flight.
    pub(crate) hf_search_cancel: Option<tokio_util::sync::CancellationToken>,
    /// A note for the footer and when it was made.
    pub(crate) notice: Option<(String, Instant)>,
    /// The numbers of the newest scans started, so a late one is ignored.
    scan_seq: ScanSeq,
    pub(crate) tick_count: u64,
    /// The screen needs drawing.
    dirty: bool,
    /// The width the header was last drawn at, for mouse hit-testing.
    pub(crate) header_width: u16,
    metrics_file: Option<PathBuf>,
    history_roots: Option<Vec<PathBuf>>,
    /// Tracked task following `--metrics-file`, aborted on restart or exit.
    pub(crate) metrics_task: Option<tokio::task::JoinHandle<()>>,
    /// Persistent warm loopback `pmetal serve` session for TUI chat.
    pub(crate) warm_chat: Option<crate::tui::warm_chat::WarmChatSession>,
    pub(crate) warm_chat_seq: u64,
    /// Whether chat turns should use the warm loopback `pmetal serve` session
    /// (always `true` in production; disabled in one-shot `infer` unit tests).
    pub(crate) warm_chat_enabled: bool,
}

impl Drop for App {
    fn drop(&mut self) {
        if let Some(handle) = self.metrics_task.take() {
            handle.abort();
        }
        if let Some(mut warm) = self.warm_chat.take() {
            warm.abort_stream();
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct ScanSeq {
    models: u64,
    datasets: u64,
    history: u64,
}

impl App {
    /// An app for this machine (hardware info is queried off-thread so startup stays non-blocking).
    pub fn new(metrics_file: Option<PathBuf>, start_tab: Tab) -> Self {
        let mut app = Self::with_environment(Environment {
            device: None,
            device_spec: None,
            installed_memory: pmetal_runtime::memory::get_system_memory().unwrap_or(0),
            binary: pmetal_supervisor::resolve_pmetal_binary(),
            metrics_file,
            start_tab,
            scan_roots: None,
        });
        app.theme_id = load_saved_theme_id();
        app.persist_theme = true;
        app
    }

    /// An app for the machine `env` describes.
    pub fn with_environment(env: Environment) -> Self {
        let (models, datasets, history_roots) = match env.scan_roots {
            Some(roots) => (
                ModelsTab::with_scan_roots(
                    env.device_spec,
                    roots.output_root,
                    roots.hub_cache.clone(),
                ),
                DatasetsTab::with_scan_roots(roots.local_dirs, roots.hub_cache),
                Some(roots.history_roots),
            ),
            None => (
                ModelsTab::with_device(env.device_spec),
                DatasetsTab::new(),
                None,
            ),
        };
        Self {
            should_quit: false,
            stopping: false,
            active_tab: env.start_tab,
            mouse_wanted: true,
            dashboard: DashboardTab::new(),
            device: DeviceTab::with(env.device, env.installed_memory),
            models,
            datasets,
            inference: InferenceTab::new(),
            jobs: JobsTab::new(),
            cluster: ClusterTab::new(),
            plugins: PluginsTab::new(),
            forms: Forms::new(),
            theme_id: ThemeId::default(),
            theme_depth: ColorDepth::detect(),
            persist_theme: false,
            hits: HitRegistry::new(),
            splits: SplitRatios::default(),
            content_area: Rect::default(),
            modal_stack: Vec::new(),
            pending: None,
            pending_backup: Vec::new(),
            hub: None,
            tx: None,
            binary: env.binary,
            hf_search_cancel: None,
            notice: None,
            scan_seq: ScanSeq::default(),
            tick_count: 0,
            dirty: true,
            header_width: 0,
            metrics_file: env.metrics_file,
            history_roots,
            metrics_task: None,
            warm_chat: None,
            warm_chat_seq: 0,
            warm_chat_enabled: true,
        }
    }

    /// Give the app its jobs: they report to `tx`.
    pub(crate) fn attach(&mut self, tx: tokio::sync::mpsc::Sender<AppMsg>) {
        self.hub = Some(JobHub::new(self.binary.clone(), tx.clone()));
        self.tx = Some(tx);
    }

    /// Run the interface until the person quits. Must be called from within a
    /// tokio runtime.
    ///
    /// The terminal is given back however this ends: [`TerminalSession`]
    /// restores it when dropped, on a normal return, an error from the loop or
    /// an unwinding panic.
    pub async fn run(mut self) -> anyhow::Result<()> {
        let mut session = TerminalSession::start(self.mouse_wanted)?;
        let mut events = EventHandler::new(Duration::from_millis(200));
        self.attach(events.app_tx());
        guard_jobs(self.hub.as_ref().map(|hub| hub.supervisor().clone()));
        self.start_background_work();

        let mut last_draw = Instant::now() - FRAME;
        let outcome = loop {
            if self.dirty {
                // Hold the frame rate: events that arrive meanwhile are
                // handled together on the next one.
                let since = last_draw.elapsed();
                if since < FRAME {
                    tokio::time::sleep(FRAME - since).await;
                }
                if let Err(e) = session.terminal().draw(|frame| self.draw(frame)) {
                    break Err(e.into());
                }
                last_draw = Instant::now();
                self.dirty = false;
            }
            if self.should_quit {
                break Ok(());
            }
            let Some(event) = events.next().await else {
                break Ok(());
            };
            self.handle_event(event);
            let mut handled = 1;
            while handled < EVENTS_PER_FRAME {
                match events.try_next() {
                    Some(event) => self.handle_event(event),
                    None => break,
                }
                handled += 1;
            }
            session.set_mouse(self.mouse_wanted);
        };

        // Nothing started here outlives the interface: stop the jobs, with the
        // screen saying so, then give the terminal back.
        if self.running_jobs() > 0 {
            self.stopping = true;
            self.dirty = true;
            let _ = session.terminal().draw(|frame| self.draw(frame));
        }
        if let Some(handle) = self.metrics_task.take() {
            handle.abort();
        }
        if let Some(mut warm) = self.warm_chat.take() {
            warm.abort_stream();
        }
        if let Some(hub) = &self.hub {
            hub.supervisor().shutdown().await;
        }
        guard_jobs(None);
        drop(events);
        drop(session);
        outcome
    }

    /// Kick off the work the first screen needs, off the interface's thread.
    pub(crate) fn start_background_work(&mut self) {
        if self.device.device.is_none() || self.models.device_spec.is_none() {
            self.query_device();
        }
        self.rescan_models();
        self.rescan_datasets();
        self.rescan_history();
        self.follow_metrics_file();
    }

    /// Push a prompt modal that expects an answer in `pending`, preserving any
    /// underlying modal's `pending` state.
    pub(crate) fn push_prompt(&mut self, modal: Modal, pending: Pending) {
        if !self.modal_stack.is_empty() {
            self.pending_backup.push(self.pending.take());
        }
        self.pending = Some(pending);
        self.modal_stack.push(modal);
    }

    /// Push an informational/progress overlay without clobbering an underlying
    /// modal's `pending` state.
    pub(crate) fn push_overlay(&mut self, modal: Modal) {
        if !self.modal_stack.is_empty() {
            self.pending_backup.push(self.pending.take());
        }
        self.modal_stack.push(modal);
    }

    /// Dismiss the topmost progress overlay, restoring any saved `pending` action.
    pub(crate) fn pop_progress(&mut self) {
        if matches!(self.modal_stack.last(), Some(Modal::Progress { .. })) {
            self.modal_stack.pop();
            if self.modal_stack.is_empty() {
                self.pending_backup.clear();
            } else if self.pending.is_none() {
                self.pending = self.pending_backup.pop().flatten();
            }
        }
    }

    /// Handle one event.
    pub(crate) fn handle_event(&mut self, event: Event) {
        let needs_draw = match event {
            Event::Key(key) => {
                self.handle_key(key);
                true
            }
            Event::Mouse(mouse) => {
                self.handle_mouse(mouse);
                true
            }
            Event::Paste(text) => {
                self.handle_paste(&text);
                true
            }
            Event::Resize => true,
            Event::Tick => self.on_tick(),
            Event::Terminate => {
                self.begin_quit();
                true
            }
            Event::App(msg) => {
                self.handle_app_msg(msg);
                true
            }
        };
        if needs_draw {
            self.dirty = true;
        }
    }

    /// Called on each tick (200 ms).
    fn on_tick(&mut self) -> bool {
        self.tick_count += 1;
        let mut changed = false;
        if self
            .notice
            .as_ref()
            .is_some_and(|(_, since)| since.elapsed() > NOTICE_FOR)
        {
            self.notice = None;
            changed = true;
        }
        // A job's last event may have been lost; its state has not.
        if self.reconcile_jobs() {
            changed = true;
        }
        if self.running_jobs() > 0 || self.inference.generating {
            changed = true;
        }
        // Memory use is read every two seconds while the System tab is open.
        if self.active_tab == Tab::Device && self.tick_count % 10 == 0 {
            self.sample_memory();
        }
        changed
    }

    /// Show a note in the footer for a few seconds.
    pub(crate) fn notify(&mut self, text: impl Into<String>) {
        self.notice = Some((text.into(), Instant::now()));
    }

    pub(crate) fn next_scan(&mut self, which: fn(&mut ScanSeq) -> &mut u64) -> u64 {
        let n = which(&mut self.scan_seq);
        *n += 1;
        *n
    }

    pub(crate) fn scan_is_current(
        &mut self,
        which: fn(&mut ScanSeq) -> &mut u64,
        seq: u64,
    ) -> bool {
        *which(&mut self.scan_seq) == seq
    }
}

pub(crate) fn models_seq(s: &mut ScanSeq) -> &mut u64 {
    &mut s.models
}
pub(crate) fn datasets_seq(s: &mut ScanSeq) -> &mut u64 {
    &mut s.datasets
}
pub(crate) fn history_seq(s: &mut ScanSeq) -> &mut u64 {
    &mut s.history
}

impl App {
    /// Draw the full UI to a frame under the active (or live-previewed) theme
    /// while publishing mouse hit-target rectangles.
    pub(crate) fn draw(&mut self, frame: &mut ratatui::Frame<'_>) {
        let active_id = self
            .modal_stack
            .last()
            .and_then(Modal::preview_theme)
            .unwrap_or(self.theme_id);
        let active_theme = Theme::for_id(active_id, self.theme_depth);
        let area = frame.area();
        let buf = frame.buffer_mut();
        let mut hits = std::mem::take(&mut self.hits);
        with_theme(active_theme, || {
            with_hits(&mut hits, || {
                let t = theme();
                buf.set_style(area, t.root);

                if area.width < MIN_SIZE.0 || area.height < MIN_SIZE.1 {
                    let message = format!(
                        "Terminal too small: {}x{} (need {}x{})",
                        area.width, area.height, MIN_SIZE.0, MIN_SIZE.1
                    );
                    let y = area.y + area.height / 2;
                    if area.height > 0 {
                        Paragraph::new(Line::from(Span::styled(message, t.text_warning)))
                            .centered()
                            .render(Rect::new(area.x, y, area.width, 1), buf);
                    }
                    return;
                }

                // Layout: header (2) | content (fill) | footer (1)
                let [header_area, content_area, footer_area] = Layout::vertical([
                    Constraint::Length(2),
                    Constraint::Fill(1),
                    Constraint::Length(1),
                ])
                .areas(area);
                self.header_width = header_area.width;
                self.content_area = content_area;

                let active_jobs = self.running_jobs();
                Header {
                    active_tab: self.active_tab,
                    active_jobs,
                }
                .render(header_area, buf);

                let telemetry = self.dashboard.telemetry();
                match self.active_tab {
                    Tab::Dashboard => self.dashboard.render(content_area, buf),
                    Tab::Device => (&self.device).render(content_area, buf),
                    Tab::Models => {
                        self.models
                            .render_with_split(content_area, buf, self.splits.models);
                    }
                    Tab::Datasets => {
                        self.datasets
                            .render_with_split(content_area, buf, self.splits.datasets);
                    }
                    Tab::Inference => {
                        self.inference.render_with_sidebar_width(
                            content_area,
                            buf,
                            self.splits.chat_sidebar,
                        );
                    }
                    Tab::Jobs => {
                        self.jobs
                            .render_with_split(content_area, buf, self.splits.jobs);
                    }
                    Tab::Cluster => {
                        self.cluster.render_with_host(
                            content_area,
                            buf,
                            self.device.memory.total_bytes,
                            self.device.device.is_some(),
                        );
                    }
                    Tab::Plugins => (&self.plugins).render(content_area, buf),
                    form => {
                        if let Some(tab) = self.forms.get_mut(form) {
                            tab.panel_mut().form.split_pct = self.splits.form;
                        }
                        if let Some(feat) = form.feature_requirement() {
                            let [banner, body] =
                                Layout::vertical([Constraint::Length(1), Constraint::Fill(1)])
                                    .areas(content_area);
                            Paragraph::new(Line::from(Span::styled(
                                format!(
                                    " Feature disabled in this build — rebuild with --features {feat} "
                                ),
                                t.text_warning,
                            )))
                            .render(banner, buf);
                            if let Some(tab) = self.forms.get_mut(form) {
                                tab.render(body, buf, &telemetry);
                            }
                        } else if let Some(tab) = self.forms.get_mut(form) {
                            tab.render(content_area, buf, &telemetry);
                        }
                    }
                }

                use crate::tui::tabs::InferenceFocus;
                use crate::tui::widgets::controls::{key, strip};
                let editing = self.captures_text() && self.active_tab != Tab::Inference;
                let context: &[(&str, crate::tui::mouse::HitTarget)] = if editing {
                    &[("Apply", key("Enter")), ("Cancel", key("Esc"))]
                } else if self.active_tab == Tab::Datasets && self.datasets.op_form.is_some() {
                    &[
                        ("Run operation", key("S")),
                        ("Edit", key("Enter")),
                        ("Filter", key("/")),
                        ("Back", key("Esc")),
                    ]
                } else if self.active_tab == Tab::Inference
                    && self.inference.focus == InferenceFocus::Settings
                {
                    &[
                        ("Input", key("Esc")),
                        ("−", key("Left")),
                        ("+", key("Right")),
                        ("Edit", key("Enter")),
                        ("Reset", key("d")),
                        ("Model", key("Ctrl+P")),
                        ("System", key("Ctrl+E")),
                    ]
                } else if self.active_tab == Tab::Inference
                    && self.inference.focus == InferenceFocus::Browse
                {
                    &[
                        ("Input", key("Esc")),
                        ("Previous", key("k")),
                        ("Next", key("j")),
                        ("Copy", key("y")),
                    ]
                } else {
                    &[]
                };
                if !context.is_empty() && self.notice.is_none() {
                    strip(footer_area, buf, context);
                } else {
                    Footer {
                        tab: self.active_tab,
                        active_jobs,
                        notice: self.notice.as_ref().map(|(text, _)| text.clone()),
                    }
                    .render(footer_area, buf);
                }
                if self.stopping {
                    let mut stopping = Modal::progress(
                        "Stopping",
                        "Stopping the jobs that are running before the interface closes...",
                    );
                    stopping.render(area, buf);
                } else if let Some(modal) = self.modal_stack.last_mut() {
                    modal.render(area, buf);
                }
            });
        });
        self.hits = hits;
    }
}
