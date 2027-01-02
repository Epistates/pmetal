//! Focused integration tests for frame-published mouse hit-testing, live theme
//! preview, manual-edit profile resolution, recipes, and Command Palette.

use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Terminal;
use ratatui::backend::TestBackend;

use super::*;
use crate::tui::event::Event;
use crate::tui::mouse::HitTarget;
use crate::tui::tabs::{FormTab, TabCategory};
use crate::tui::theme::ThemeId;

fn test_app(start_tab: Tab) -> App {
    let empty_root = std::env::temp_dir().join("pmetal-tui-sota-test-empty");
    App::with_environment(Environment {
        device: None,
        device_spec: None,
        installed_memory: 32 << 30,
        binary: PathBuf::from("/bin/true"),
        metrics_file: None,
        start_tab,
        scan_roots: Some(ScanRoots {
            hub_cache: empty_root.join("hub"),
            output_root: empty_root.join("output"),
            local_dirs: Vec::new(),
            history_roots: Vec::new(),
        }),
    })
}

fn draw_frame(app: &mut App, w: u16, h: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
    terminal.draw(|frame| app.draw(frame)).unwrap();
    let buf = terminal.backend().buffer().clone();
    (0..h)
        .map(|y| (0..w).map(|x| buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n")
}

fn mouse_click(app: &mut App, col: u16, row: u16) {
    app.handle_event(Event::Mouse(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: col,
        row,
        modifiers: KeyModifiers::NONE,
    }));
    app.handle_event(Event::Mouse(MouseEvent {
        kind: MouseEventKind::Up(MouseButton::Left),
        column: col,
        row,
        modifiers: KeyModifiers::NONE,
    }));
}

fn key(app: &mut App, code: KeyCode) {
    app.handle_event(Event::Key(KeyEvent::new(code, KeyModifiers::NONE)));
}

#[test]
fn clicking_header_categories_tabs_and_buttons_routes_cleanly() {
    let mut app = test_app(Tab::Device);
    let screen = draw_frame(&mut app, 130, 32);
    let row0 = screen.lines().next().unwrap();

    // Click Infra category pill -> switches to Cluster tab.
    let infra_col = row0.find("Infra").unwrap() as u16;
    mouse_click(&mut app, infra_col, 0);
    assert_eq!(app.active_tab.category(), TabCategory::Infra);

    // Re-render and click Theme button -> opens ThemePicker.
    let screen = draw_frame(&mut app, 130, 32);
    let row0 = screen.lines().next().unwrap();
    let theme_col = row0.find("Theme").unwrap() as u16;
    mouse_click(&mut app, theme_col, 0);
    assert!(matches!(
        app.modal_stack.last(),
        Some(Modal::ThemePicker { .. })
    ));

    // Render modal and click backdrop (0, 0) -> dismisses modal.
    draw_frame(&mut app, 130, 32);
    assert_eq!(app.hits.target_at(0, 0), Some(&HitTarget::ModalBackdrop));
    mouse_click(&mut app, 0, 0);
    assert!(app.modal_stack.is_empty());

    // Click Palette button -> opens CommandPalette.
    let screen = draw_frame(&mut app, 130, 32);
    let row0 = screen.lines().next().unwrap();
    let pal_col = row0.find("Palette").unwrap() as u16;
    mouse_click(&mut app, pal_col, 0);
    assert!(matches!(
        app.modal_stack.last(),
        Some(Modal::CommandPalette { .. })
    ));
}

#[test]
fn theme_picker_live_previews_reverts_on_esc_and_commits_on_enter() {
    let mut app = test_app(Tab::Device);
    assert_eq!(app.theme_id, ThemeId::Obsidian);

    key(&mut app, KeyCode::Char('T'));
    key(&mut app, KeyCode::Down);
    assert_eq!(
        app.modal_stack.last().and_then(Modal::preview_theme),
        Some(ThemeId::WarmPaper)
    );
    // Live preview renders without mutating saved theme_id yet.
    draw_frame(&mut app, 120, 32);
    assert_eq!(app.theme_id, ThemeId::Obsidian);

    // Esc reverts cleanly.
    key(&mut app, KeyCode::Esc);
    assert!(app.modal_stack.is_empty());
    assert_eq!(app.theme_id, ThemeId::Obsidian);

    // Re-open, move to WarmPaper, Enter commits.
    key(&mut app, KeyCode::Char('T'));
    key(&mut app, KeyCode::Down);
    key(&mut app, KeyCode::Enter);
    assert_eq!(app.theme_id, ThemeId::WarmPaper);
}

#[test]
fn divider_drag_resizes_models_split_ratio() {
    let mut app = test_app(Tab::Models);
    draw_frame(&mut app, 120, 32);
    let initial = app.splits.models;
    let divider_x = (120 * initial as u32 / 100) as u16;
    app.handle_event(Event::Mouse(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: divider_x,
        row: 10,
        modifiers: KeyModifiers::NONE,
    }));
    app.handle_event(Event::Mouse(MouseEvent {
        kind: MouseEventKind::Drag(MouseButton::Left),
        column: 84,
        row: 10,
        modifiers: KeyModifiers::NONE,
    }));
    app.handle_event(Event::Mouse(MouseEvent {
        kind: MouseEventKind::Up(MouseButton::Left),
        column: 84,
        row: 10,
        modifiers: KeyModifiers::NONE,
    }));
    assert_eq!(app.splits.models, 70);
}

#[test]
fn manual_model_edit_resolves_profile_and_p_opens_recipes() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"qwen3","hidden_size":1024,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"vocab_size":151936}"#,
    )
    .unwrap();
    let model_path = dir.path().display().to_string();

    let mut app = test_app(Tab::Training);
    // Resolve profile for a manually entered local checkpoint directory.
    app.forms
        .training
        .panel_mut()
        .form
        .set_value("Model", &model_path);
    let resolved = app.resolve_profile_for_value(&model_path);
    assert!(
        resolved.is_some(),
        "expected resolved profile for {model_path}"
    );
    app.forms
        .training
        .panel_mut()
        .form
        .set_model_profile(resolved);
    let screen = draw_frame(&mut app, 120, 32);
    assert!(screen.contains("Qwen"), "profile strip missing: {screen}");

    // `P` opens RecipePicker on Training and applying a recipe updates fields.
    key(&mut app, KeyCode::Char('P'));
    assert!(matches!(
        app.modal_stack.last(),
        Some(Modal::RecipePicker { .. })
    ));
    key(&mut app, KeyCode::Down); // low-vram-qlora
    key(&mut app, KeyCode::Enter);
    assert_eq!(app.forms.training.panel().form.value("Quantization"), "nf4");
}

#[test]
fn cluster_preview_key_opens_picker_when_models_exist() {
    let mut app = test_app(Tab::Cluster);
    let dir = tempfile::tempdir().unwrap();
    let model = crate::tui::tabs::ModelEntry {
        id: "org/test-causal".to_string(),
        path: dir.path().to_path_buf(),
        size_bytes: 1_000_000,
        architecture: Some("Qwen3ForCausalLM".to_string()),
        params: None,
        quantization: None,
        modified: String::new(),
        source: crate::tui::tabs::ModelSource::Custom(dir.path().to_path_buf()),
        base_model: None,
        fit_estimate: None,
        profile: pmetal_core::inspect_model_id("org/test-causal"),
    };
    app.models.models = vec![model];
    key(&mut app, KeyCode::Char('p'));
    assert!(matches!(
        app.modal_stack.last(),
        Some(Modal::ModelPicker { .. })
    ));
    assert!(matches!(app.pending, Some(Pending::ClusterPreviewModel)));
}
