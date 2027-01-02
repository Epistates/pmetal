//! The key bindings, written down once.
//!
//! The footer, the help overlay, and tests all read these tables, so every
//! documented key stays aligned with the handlers in `app`.

use crate::tui::tabs::Tab;

/// One key binding.
#[derive(Debug, Clone, Copy)]
pub struct Binding {
    /// The key as shown (`j / k`, `Ctrl+P`).
    pub keys: &'static str,
    /// What it does, for the help overlay.
    pub help: &'static str,
    /// A word or two for the footer, if the footer has room for it.
    pub footer: Option<&'static str>,
}

const fn bind(keys: &'static str, help: &'static str, footer: Option<&'static str>) -> Binding {
    Binding { keys, help, footer }
}

/// Bindings that work on every tab (unless a text field has the keyboard).
pub const GLOBAL: &[Binding] = &[
    bind("?", "Show / hide this help", Some("help")),
    bind("Tab / Shift+Tab", "Next / previous tab", Some("switch")),
    bind("[ / ]", "Previous / next category group", None),
    bind(
        "Ctrl+P",
        "Open command palette (tabs, models, recipes, actions)",
        Some("palette"),
    ),
    bind("T", "Switch theme (live preview)", Some("theme")),
    bind("Alt+1..9", "Jump to tab 1..9", None),
    bind(
        "Ctrl+C",
        "Stop this tab's running job; with none running, quit",
        None,
    ),
    bind(
        "q",
        "Quit (asks first when jobs are running; they are stopped)",
        Some("quit"),
    ),
    bind(
        "F2",
        "Toggle mouse capture (off lets you select text)",
        None,
    ),
    bind("Esc", "Close a dialog or cancel an edit", None),
];

/// The bindings of every tab that runs a job from a form.
const FORM: &[Binding] = &[
    bind("j / k", "Move between fields", Some("navigate")),
    bind(
        "Enter",
        "Edit, cycle or pick the field's value",
        Some("edit/pick"),
    ),
    bind("Left / Right", "Cycle an option backwards / forwards", None),
    bind("/", "Filter form options", Some("filter")),
    bind("S", "Review and start the job", Some("start")),
    bind("x", "Stop the running job", Some("stop")),
    bind("PgUp / PgDn", "Scroll the log", None),
    bind("End", "Follow the log again", None),
];

const TRAINING: &[Binding] = &[
    bind("j / k", "Move between fields", Some("navigate")),
    bind(
        "Enter",
        "Edit, cycle or pick the field's value",
        Some("edit/pick"),
    ),
    bind("Left / Right", "Cycle an option backwards / forwards", None),
    bind("/", "Filter form options", Some("filter")),
    bind("P", "Apply a recipe preset", Some("recipes")),
    bind("S", "Review and start the job", Some("start")),
    bind("x", "Stop the running job", Some("stop")),
    bind(
        "L",
        "Change the learning rate of the running job",
        Some("set LR"),
    ),
    bind("C", "Save checkpoint for the running job", None),
];

const SERVE: &[Binding] = &[
    bind("j / k", "Move between fields", Some("navigate")),
    bind(
        "Enter",
        "Edit, cycle or pick the field's value",
        Some("edit/pick"),
    ),
    bind("Left / Right", "Cycle an option backwards / forwards", None),
    bind("/", "Filter form options", Some("filter")),
    bind("P", "Apply a recipe preset", Some("recipes")),
    bind("S", "Review and start the job", Some("start")),
    bind("x", "Stop the running job", Some("stop")),
    bind("PgUp / PgDn", "Scroll the log", None),
    bind("End", "Follow the log again", None),
];

const DASHBOARD: &[Binding] = &[
    bind(
        "g",
        "Switch between throughput and gradient diagnostics",
        Some("plots"),
    ),
    bind("p", "Pause / resume metric updates", Some("pause")),
    bind(
        "Left / Right",
        "Inspect previous / next sample",
        Some("inspect"),
    ),
    bind("+", "Zoom in", Some("in")),
    bind("-", "Zoom out", Some("out")),
    bind("End", "Follow latest sample at full scale", Some("follow")),
    bind("r", "Clear the charts", Some("reset")),
];

const MODELS: &[Binding] = &[
    bind("j / k", "Move between models", Some("navigate")),
    bind("/", "Filter the list", Some("filter")),
    bind("R", "Rescan the model directories", Some("rescan")),
    bind("d", "Download a model by Hugging Face id", Some("download")),
    bind("S", "Search the Hugging Face Hub", Some("search")),
    bind("v", "Verify the selected model checkpoint", None),
    bind("a", "Add a directory of models", None),
    bind("t", "Train with the selected model", Some("train")),
    bind("s", "Distill with the selected model as the student", None),
    bind("i", "Chat with the selected model", Some("infer")),
    bind("f", "Fuse a LoRA adapter into its base model", None),
];

const DATASETS: &[Binding] = &[
    bind("j / k", "Move between datasets", Some("navigate")),
    bind("p", "Preview samples form", Some("preview")),
    bind("f", "Filter dataset form", Some("filter")),
    bind("s", "Split dataset form", Some("split")),
    bind("t", "Apply chat template form", Some("template")),
    bind("F", "Show supported formats & templates", None),
    bind("c", "Convert to pmetal JSONL", Some("convert")),
    bind("I", "Analyze selected dataset statistics", None),
    bind("V", "Validate selected dataset format", None),
    bind("a", "Add a directory of datasets", Some("add dir")),
    bind("R", "Rescan the dataset directories", Some("rescan")),
];

const INFERENCE: &[Binding] = &[
    bind("Enter", "Send the prompt", Some("send")),
    bind("Ctrl+P", "Pick a model", Some("model")),
    bind("Ctrl+S", "Focus the settings sidebar", Some("settings")),
    bind("Ctrl+H", "Show / hide the settings sidebar", None),
    bind("Ctrl+B", "Browse messages (y copies one)", Some("browse")),
    bind("Ctrl+E", "Edit system prompt", None),
    bind("Esc", "Stop the generation", Some("stop")),
    bind("PgUp / PgDn", "Scroll the conversation", None),
    bind("Ctrl+L", "Clear conversation", Some("clear")),
    bind("Ctrl+Q", "Quit", None),
];

const JOBS: &[Binding] = &[
    bind("j / k", "Move between jobs", Some("navigate")),
    bind("x", "Stop the selected job", Some("stop")),
    bind(
        "PgUp / PgDn",
        "Scroll the selected job's log",
        Some("scroll"),
    ),
    bind("End", "Follow the log again", None),
    bind("R", "Rescan finished runs", Some("rescan")),
];

const CLUSTER: &[Binding] = &[
    bind("r", "Probe local RDMA / Thunderbolt 5", Some("probe")),
    bind("s", "Run cluster status report", Some("status")),
    bind("p", "Run placement preview", Some("preview")),
    bind("u", "Open ClusterUp form", Some("up")),
];

const PLUGINS: &[Binding] = &[
    bind("d", "Run doctor checks", Some("doctor")),
    bind("y", "Copy MCP JSON snippet", Some("copy MCP")),
    bind("R", "Refresh plugin & config status", Some("refresh")),
];

const NONE: &[Binding] = &[];

/// The bindings specific to `tab`.
pub fn tab_bindings(tab: Tab) -> &'static [Binding] {
    match tab {
        Tab::Dashboard => DASHBOARD,
        Tab::Device => NONE,
        Tab::Models => MODELS,
        Tab::Datasets => DATASETS,
        Tab::Training
        | Tab::Distillation
        | Tab::Grpo
        | Tab::Rlkd
        | Tab::Pretrain
        | Tab::Preference
        | Tab::EmbedTrain
        | Tab::TrainMtp
        | Tab::TrainDraft
        | Tab::TrainDiffusion
        | Tab::TrainTts
        | Tab::TrainAsr => TRAINING,
        Tab::Serve => SERVE,
        Tab::Inference => INFERENCE,
        Tab::Jobs => JOBS,
        Tab::Cluster => CLUSTER,
        Tab::Plugins => PLUGINS,
        Tab::Tokenize
        | Tab::Dflash
        | Tab::Decide
        | Tab::Speak
        | Tab::Transcribe
        | Tab::Image
        | Tab::Upscale
        | Tab::Compose
        | Tab::Video
        | Tab::Vocode
        | Tab::Fuse
        | Tab::Quantize
        | Tab::Imatrix
        | Tab::PackExperts
        | Tab::Merge
        | Tab::Verify
        | Tab::Upload
        | Tab::Bench
        | Tab::BenchWorkload
        | Tab::BenchCorpus
        | Tab::BenchGen
        | Tab::BenchGdn
        | Tab::Eval
        | Tab::Ollama
        | Tab::ClusterUp => FORM,
    }
}

/// The footer's `(key, label)` pairs for `tab`: its own, then the global ones
/// that have a footer label. The inference tab owns printable keys (`q`, `T`, `[`, `]`).
pub fn footer_items(tab: Tab) -> Vec<(&'static str, &'static str)> {
    let own = tab_bindings(tab).iter();
    let global = GLOBAL
        .iter()
        .filter(|b| !(tab == Tab::Inference && matches!(b.keys, "q" | "Ctrl+P" | "T")));
    own.chain(global)
        .filter_map(|b| b.footer.map(|label| (footer_key(b.keys), label)))
        .collect()
}

fn footer_key(keys: &'static str) -> &'static str {
    match keys {
        "j / k" => "jk",
        "Tab / Shift+Tab" => "Tab",
        other => other,
    }
}

/// Single-key controls exposed in the footer and context menu. Paired
/// shortcuts have separate hit regions, so both directions work by mouse.
pub fn pointer_key(label: &str) -> Option<crossterm::event::KeyEvent> {
    use crossterm::event::{KeyCode as K, KeyEvent, KeyModifiers};
    let code = match label {
        "Enter" => K::Enter,
        "Tab" => K::Tab,
        "Shift+Tab" => K::BackTab,
        "Esc" => K::Esc,
        "End" => K::End,
        "Left" => K::Left,
        "Right" => K::Right,
        "PgUp" => K::PageUp,
        "PgDn" => K::PageDown,
        key if key.starts_with("Ctrl+") && key.len() == 6 => {
            return Some(KeyEvent::new(
                K::Char(key.as_bytes()[5].to_ascii_lowercase() as char),
                KeyModifiers::CONTROL,
            ));
        }
        key if key.len() == 1 => K::Char(key.as_bytes()[0] as char),
        _ => return None,
    };
    Some(KeyEvent::from(code))
}
