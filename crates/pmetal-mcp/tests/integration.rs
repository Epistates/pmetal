//! Consolidated integration test harness.
//!
//! Compiling every integration test module into one binary avoids linking
//! static MLX / Metal libraries dozens of times per crate.

mod common;

mod cli_tools;
mod docs_tool_list;
mod jobs;
mod paths;
mod protocol;
mod serve;
mod spec_tools;
