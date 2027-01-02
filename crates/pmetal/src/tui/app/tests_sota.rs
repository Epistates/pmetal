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

fn point(app: &mut App, kind: MouseEventKind, x: u16, y: u16) {
    app.handle_mouse(MouseEvent {
        kind,
        column: x,
        row: y,
        modifiers: KeyModifiers::NONE,
    });
}

fn target(app: &App, find: impl Fn(&HitTarget) -> bool) -> (u16, u16) {
    for row in 0..32 {
        for col in 0..120 {
            if app.hits.target_at(col, row).is_some_and(&find) {
                return (col, row);
            }
        }
    }
    panic!("missing control on {}", app.active_tab)
}

#[test]
fn linked_traces_inspect_pin_zoom_and_follow() {
    let mut app = test_app(Tab::Dashboard);
    point(&mut app, MouseEventKind::Moved, 15, 5);
    assert!(draw_frame(&mut app, 120, 32).contains("No run to show"));
    for i in 1..=64 {
        let mut step = pmetal_core::StepMetrics::default();
        step.step = i;
        step.total_steps = 128;
        step.loss = 10.0 / (i as f64);
        step.lr = 1e-5 * i as f64;
        step.tok_sec = 400. + i as f64;
        step.grad_norm = Some(i as f64);
        app.dashboard.push_step(step);
    }
    let screen = draw_frame(&mut app, 120, 32);
    assert!(screen.contains("Learning rate") && screen.contains("Throughput"));
    let (x, y) = target(&app, |t| matches!(t, HitTarget::Trace(_)));
    point(&mut app, MouseEventKind::Moved, x, y);
    let first = draw_frame(&mut app, 120, 32);
    assert!(
        first.contains("1/128") && first.contains("10.0000") && first.contains("401"),
        "{first}"
    );
    point(&mut app, MouseEventKind::Down(MouseButton::Left), x, y);
    point(&mut app, MouseEventKind::Drag(MouseButton::Left), 119, y);
    point(&mut app, MouseEventKind::Up(MouseButton::Left), 119, y);
    point(&mut app, MouseEventKind::Moved, 0, 0);
    let last = draw_frame(&mut app, 120, 32);
    assert!(
        last.contains("Pinned") && last.contains("64/128") && last.contains("464"),
        "{last}"
    );
    key(&mut app, KeyCode::Left);
    assert!(draw_frame(&mut app, 120, 32).contains("63/128"));
    point(&mut app, MouseEventKind::ScrollUp, x, y);
    assert_eq!(app.dashboard.visible().len(), 32);
    key(&mut app, KeyCode::Char('g'));
    let screen = draw_frame(&mut app, 120, 32);
    assert!(screen.contains("Gradient norm") && screen.contains("Step time"));
    key(&mut app, KeyCode::End);
    assert_eq!(app.dashboard.visible(), 0..64);
    assert!(draw_frame(&mut app, 120, 32).contains("Latest"));
}

#[test]
fn form_dividers_reposition_the_next_frame_and_scrollbars_keep_focus() {
    use crate::tui::mouse::{DividerId, ScrollTarget};
    for tab in [Tab::Training, Tab::Quantize, Tab::Serve] {
        let mut app = test_app(tab);
        draw_frame(&mut app, 120, 32);
        let divider = |t: &HitTarget| {
            matches!(
                t,
                HitTarget::Divider {
                    id: DividerId::FormSplit,
                    ..
                }
            )
        };
        let (x, y) = target(&app, divider);
        point(&mut app, MouseEventKind::Down(MouseButton::Left), x, y);
        point(&mut app, MouseEventKind::Drag(MouseButton::Left), 84, y);
        point(&mut app, MouseEventKind::Up(MouseButton::Left), 84, y);
        draw_frame(&mut app, 120, 32);
        assert_eq!(target(&app, divider).0, 83, "{tab}");
        if tab == Tab::Training {
            let (x, y) = target(&app, |t| {
                matches!(
                    t,
                    HitTarget::Scrollbar {
                        target: ScrollTarget::FormList,
                        ..
                    }
                )
            });
            point(&mut app, MouseEventKind::Down(MouseButton::Left), x, y);
            point(&mut app, MouseEventKind::Drag(MouseButton::Left), x, 31);
            point(&mut app, MouseEventKind::Up(MouseButton::Left), x, 31);
            draw_frame(&mut app, 120, 32);
            let form = &app.forms.training.panel().form;
            assert!(form.list_state.offset() > 0 && form.current_index() > 0);
        }
    }
}

#[test]
fn right_click_actions_use_the_tab_shortcuts_and_block_background_hits() {
    let mut app = test_app(Tab::Models);
    draw_frame(&mut app, 120, 32);
    point(&mut app, MouseEventKind::Down(MouseButton::Right), 25, 10);
    draw_frame(&mut app, 120, 32);
    assert_eq!(app.hits.target_at(0, 0), Some(&HitTarget::ModalBackdrop));
    let (x, y) = target(
        &app,
        |t| matches!(t,HitTarget::ModalKey(k) if k.code==KeyCode::Char('/')),
    );
    mouse_click(&mut app, x, y);
    assert!(app.models.searching && app.modal_stack.is_empty());
    let screen = draw_frame(&mut app, 120, 32);
    assert!(screen.contains("Cancel"));
    let (x, y) = target(
        &app,
        |t| matches!(t,HitTarget::Key(k) if k.code==KeyCode::Esc),
    );
    mouse_click(&mut app, x, y);
    assert!(!app.models.searching);
}

#[test]
fn reports_scroll_independently_and_clamp_to_the_final_page() {
    let mut app = test_app(Tab::Cluster);
    app.cluster.set_report(
        "Report",
        (0..100)
            .map(|i| format!("Record {i:03}\n"))
            .collect::<String>(),
    );
    let first = draw_frame(&mut app, 120, 32);
    assert!(first.contains("Record 000"));
    for _ in 0..50 {
        point(&mut app, MouseEventKind::ScrollDown, 105, 12);
    }
    let last = draw_frame(&mut app, 120, 32);
    assert!(last.contains("Record 099") && !last.contains("Record 000"));
    point(&mut app, MouseEventKind::ScrollUp, 105, 12);
    assert!(!draw_frame(&mut app, 120, 32).contains("Record 099"));
}

#[test]
fn every_footer_key_has_a_mouse_target() {
    for &tab in Tab::ALL {
        let mut app = test_app(tab);
        draw_frame(&mut app, 240, 32);
        let mut x = 1;
        for (shortcut, caption) in crate::tui::keys::footer_items(tab) {
            assert!(app.hits.target_at(x, 31).is_some(), "{tab} {shortcut}");
            x += (shortcut.chars().count() + caption.chars().count() + 3) as u16;
        }
    }
}

#[test]
fn command_review_scrolls_without_confirming_or_changing_the_form() {
    let mut app = test_app(Tab::Training);
    app.modal_stack.push(Modal::confirm(
        "Review",
        (1..=80).map(|i| format!("option {i:02}")).collect(),
    ));
    let first = draw_frame(&mut app, 120, 32);
    assert!(first.contains("option 01") && !first.contains("option 80"));
    let (x, y) = target(&app, |t| matches!(t, HitTarget::Scrollbar { .. }));
    point(&mut app, MouseEventKind::Down(MouseButton::Left), x, y);
    point(&mut app, MouseEventKind::Drag(MouseButton::Left), x, 31);
    point(&mut app, MouseEventKind::Up(MouseButton::Left), x, 31);
    assert!(draw_frame(&mut app, 120, 32).contains("option 80"));
    assert_eq!(app.modal_stack.len(), 1);
    assert_eq!(app.splits.form, 55);
}

#[test]
fn models_and_datasets_scrollbars_clear_dividers_and_move_selection_persistently() {
    use crate::tui::mouse::{DividerId, ScrollTarget};
    use crate::tui::tabs::{
        DatasetEntry, DatasetReadiness, DatasetSource, ModelEntry, ModelSource,
    };

    // Models tab: 40 entries force a scrollbar inside the table, disjoint from ModelsSplit.
    let mut app = test_app(Tab::Models);
    app.models.set_models(
        (0..40)
            .map(|i| ModelEntry {
                id: format!("org/model-{i:02}"),
                path: PathBuf::from(format!("/models/m-{i:02}")),
                size_bytes: 1_000_000,
                architecture: Some("qwen3".into()),
                params: None,
                quantization: None,
                modified: String::new(),
                source: ModelSource::HfCache,
                base_model: None,
                fit_estimate: None,
                profile: pmetal_core::ModelProfile::default(),
            })
            .collect(),
    );
    draw_frame(&mut app, 120, 32);
    let (sb_x, sb_y) = target(&app, |t| {
        matches!(
            t,
            HitTarget::Scrollbar {
                target: ScrollTarget::ModelsTable,
                ..
            }
        )
    });
    let (div_x, _) = target(&app, |t| {
        matches!(
            t,
            HitTarget::Divider {
                id: DividerId::ModelsSplit,
                ..
            }
        )
    });
    assert!(
        sb_x < div_x,
        "Models scrollbar ({sb_x}) must sit strictly inside table before divider ({div_x})"
    );
    point(
        &mut app,
        MouseEventKind::Down(MouseButton::Left),
        sb_x,
        sb_y,
    );
    point(&mut app, MouseEventKind::Drag(MouseButton::Left), sb_x, 30);
    point(&mut app, MouseEventKind::Up(MouseButton::Left), sb_x, 30);
    let screen = draw_frame(&mut app, 120, 32);
    assert_eq!(app.models.table_state.selected(), Some(39));
    assert!(app.models.table_state.offset() > 0);
    assert!(screen.contains("org/model-39"), "{screen}");

    // Datasets tab: 40 entries force a scrollbar inside the table, disjoint from DatasetsSplit.
    let mut app = test_app(Tab::Datasets);
    app.datasets.set_datasets(
        (0..40)
            .map(|i| DatasetEntry {
                name: format!("dataset-{i:02}.jsonl"),
                path: PathBuf::from(format!("/data/dataset-{i:02}.jsonl")),
                size_bytes: 2048,
                format: "jsonl".into(),
                sample_count: Some(10),
                sample_count_estimated: false,
                readiness: DatasetReadiness::Ready("text"),
                source: DatasetSource::Local,
                columns: vec!["text".into()],
                preview: None,
            })
            .collect(),
    );
    draw_frame(&mut app, 120, 32);
    let (sb_x, sb_y) = target(&app, |t| {
        matches!(
            t,
            HitTarget::Scrollbar {
                target: ScrollTarget::DatasetsTable,
                ..
            }
        )
    });
    let (div_x, _) = target(&app, |t| {
        matches!(
            t,
            HitTarget::Divider {
                id: DividerId::DatasetsSplit,
                ..
            }
        )
    });
    assert!(
        sb_x < div_x,
        "Datasets scrollbar ({sb_x}) must sit strictly inside table before divider ({div_x})"
    );
    point(
        &mut app,
        MouseEventKind::Down(MouseButton::Left),
        sb_x,
        sb_y,
    );
    point(&mut app, MouseEventKind::Drag(MouseButton::Left), sb_x, 30);
    point(&mut app, MouseEventKind::Up(MouseButton::Left), sb_x, 30);
    let screen = draw_frame(&mut app, 120, 32);
    assert_eq!(app.datasets.table_state.selected(), Some(39));
    assert!(app.datasets.table_state.offset() > 0);
    assert!(screen.contains("dataset-39.jsonl"), "{screen}");
}

#[test]
fn active_field_edit_survives_clicks_and_wheels_until_applied_or_cancelled() {
    use crate::tui::mouse::ScrollTarget;
    use crate::tui::tabs::{DatasetEntry, DatasetOp, DatasetReadiness, DatasetSource};

    let mut app = test_app(Tab::Training);
    app.forms.training.panel_mut().form.focus_field("Epochs");
    let epochs_idx = app.forms.training.panel().form.current_index();
    key(&mut app, KeyCode::Enter);
    key(&mut app, KeyCode::Char('7'));
    assert!(app.forms.training.panel().form.is_editing());
    let edited_text = app
        .forms
        .training
        .panel()
        .form
        .current()
        .unwrap()
        .editor()
        .0
        .to_string();
    draw_frame(&mut app, 120, 32);

    // Clicking another form row must not move focus or orphan edit mode.
    let (other_x, other_y) = target(
        &app,
        |t| matches!(t, HitTarget::FormRow(i) if *i != epochs_idx),
    );
    mouse_click(&mut app, other_x, other_y);
    assert_eq!(app.forms.training.panel().form.current_index(), epochs_idx);
    assert!(app.forms.training.panel().form.is_editing());

    // Wheeling over the form list, right-hand status/setup panel, and header must not move focus.
    point(&mut app, MouseEventKind::ScrollDown, other_x, other_y);
    point(&mut app, MouseEventKind::ScrollDown, 95, 10);
    point(&mut app, MouseEventKind::ScrollUp, 95, 10);
    point(&mut app, MouseEventKind::ScrollDown, 10, 0);
    point(&mut app, MouseEventKind::ScrollDown, 10, 1);
    assert_eq!(app.active_tab, Tab::Training);
    assert_eq!(app.forms.training.panel().form.current_index(), epochs_idx);
    assert!(app.forms.training.panel().form.is_editing());

    // Dragging the form scrollbar while editing must not shift selection or orphan edit mode.
    let (sb_x, sb_y) = target(&app, |t| {
        matches!(
            t,
            HitTarget::Scrollbar {
                target: ScrollTarget::FormList,
                ..
            }
        )
    });
    point(
        &mut app,
        MouseEventKind::Down(MouseButton::Left),
        sb_x,
        sb_y,
    );
    point(&mut app, MouseEventKind::Drag(MouseButton::Left), sb_x, 30);
    point(&mut app, MouseEventKind::Up(MouseButton::Left), sb_x, 30);
    assert_eq!(app.forms.training.panel().form.current_index(), epochs_idx);
    assert!(app.forms.training.panel().form.is_editing());

    // Clicking header tabs / palette / theme buttons while editing must keep the edit active.
    let (tab_x, tab_y) = target(
        &app,
        |t| matches!(t, HitTarget::Tab(t) if *t != Tab::Training),
    );
    mouse_click(&mut app, tab_x, tab_y);
    let (pal_x, pal_y) = target(&app, |t| matches!(t, HitTarget::PaletteButton));
    mouse_click(&mut app, pal_x, pal_y);
    assert_eq!(app.active_tab, Tab::Training);
    assert!(app.modal_stack.is_empty());
    assert!(app.forms.training.panel().form.is_editing());
    assert_eq!(
        app.forms
            .training
            .panel()
            .form
            .fields
            .iter()
            .filter(|f| f.editing)
            .count(),
        1
    );
    assert_eq!(
        app.forms
            .training
            .panel()
            .form
            .current()
            .unwrap()
            .editor()
            .0,
        edited_text
    );

    // Clicking Apply (Enter) confirms the edit cleanly.
    let (apply_x, apply_y) = target(
        &app,
        |t| matches!(t, HitTarget::Key(k) if k.code == KeyCode::Enter),
    );
    mouse_click(&mut app, apply_x, apply_y);
    assert!(!app.forms.training.panel().form.is_editing());
    assert_eq!(app.forms.training.panel().form.value("Epochs"), edited_text);

    // Clicking Cancel (Esc) reverts an unfinished edit cleanly.
    key(&mut app, KeyCode::Enter);
    key(&mut app, KeyCode::Char('9'));
    draw_frame(&mut app, 120, 32);
    let (cancel_x, cancel_y) = target(
        &app,
        |t| matches!(t, HitTarget::Key(k) if k.code == KeyCode::Esc),
    );
    mouse_click(&mut app, cancel_x, cancel_y);
    assert!(!app.forms.training.panel().form.is_editing());
    assert_eq!(app.forms.training.panel().form.value("Epochs"), edited_text);

    // Datasets operation form enjoys the same protection against wheel & click focus steal.
    let mut app = test_app(Tab::Datasets);
    app.datasets.set_datasets(vec![DatasetEntry {
        name: "train.jsonl".into(),
        path: PathBuf::from("/data/train.jsonl"),
        size_bytes: 1024,
        format: "jsonl".into(),
        sample_count: Some(4),
        sample_count_estimated: false,
        readiness: DatasetReadiness::Ready("text"),
        source: DatasetSource::Local,
        columns: vec!["text".into()],
        preview: None,
    }]);
    assert!(app.datasets.open_op(DatasetOp::Split));
    key(&mut app, KeyCode::Enter);
    let op_idx = app.datasets.op_form.as_ref().unwrap().1.current_index();
    assert!(app.datasets.op_form.as_ref().unwrap().1.is_editing());
    draw_frame(&mut app, 120, 32);
    point(&mut app, MouseEventKind::ScrollDown, 10, 10);
    point(&mut app, MouseEventKind::ScrollDown, 90, 10);
    point(&mut app, MouseEventKind::ScrollDown, 10, 0);
    assert_eq!(app.active_tab, Tab::Datasets);
    let (_, op_form) = app.datasets.op_form.as_ref().unwrap();
    assert_eq!(op_form.current_index(), op_idx);
    assert!(op_form.is_editing());
    assert_eq!(op_form.fields.iter().filter(|f| f.editing).count(), 1);
}

#[test]
fn monitor_100_columns_preserves_rolling_average_and_stats_spacing() {
    let mut app = test_app(Tab::Dashboard);
    for i in 1..=10 {
        let mut s = pmetal_core::StepMetrics::default();
        s.step = i;
        s.total_steps = 100;
        s.total_epochs = 3;
        s.loss = 2.0 - 0.1 * i as f64;
        s.lr = 1e-4;
        s.tok_sec = 900.0 + i as f64;
        s.grad_norm = Some(1.234);
        s.total_ms = 200.0;
        s.gpu_fwd_bwd_ms = 110.0;
        s.ane_fwd_ms = 20.0;
        s.ane_bwd_ms = 20.0;
        s.rmsnorm_ms = 10.0;
        s.cblas_ms = 10.0;
        s.adam_ms = 10.0;
        s.optimizer_ms = 10.0;
        s.io_staging_ms = 5.0;
        s.overhead_ms = 5.0;
        app.dashboard.push_step(s);
    }

    for height in [30u16, 24u16] {
        let screen = draw_frame(&mut app, 100, height);
        assert!(
            screen.contains("Grad norm:  1.234"),
            "Grad norm label must leave space before its value at 100x{height}:\n{screen}"
        );
        assert!(
            screen.contains("Step  200.0ms"),
            "Step timing row missing at 100x{height}:\n{screen}"
        );
        assert!(
            screen.contains("Mean  200.0ms  (last 10 steps)"),
            "Rolling average row was clipped at 100x{height}:\n{screen}"
        );
        assert!(
            screen.contains("Learning rate") && screen.contains("Throughput · tok/s"),
            "Shared-history LR and throughput plots missing at 100x{height}:\n{screen}"
        );
    }
}
