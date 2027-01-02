//! Custom widgets for the PMetal TUI.

pub mod controls;
mod footer;
mod form_tab;
mod header;
pub mod input_field;
pub mod key_value;
mod log_view;
mod log_wrap;
pub mod profile_strip;
pub mod report;
mod status;
pub mod trace;

pub use footer::Footer;
pub use form_tab::{FormAction, FormIssue, FormTabState};
pub use header::Header;
#[cfg(test)]
pub use header::tab_slots;
pub use input_field::{FieldKind, FormField};
pub use key_value::KeyValueList;
pub use log_view::{DEFAULT_CAP as DEFAULT_LOG_CAP, LogView};
pub use profile_strip::{capability_chips, profile_strip_line};
pub use status::{StatusTone, format_duration, status_line};
