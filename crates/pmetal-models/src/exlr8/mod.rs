//! EXLR8 v2/v4 Trellis Quantization SafeTensors reader, fail-closed integrity
//! validation, and [`Exlr8Linear`] inference wrapper.
//!
//! ## SafeTensors Schema
//!
//! An EXLR8 SafeTensors checkpoint carries strict `__metadata__` entries:
//! - `"exlr8.format"`: must be `"exlr8"`
//! - `"exlr8.version"`: `"2"` / `"v2"` (2-bit trellis) or `"4"` / `"v4"` (4-bit trellis)
//! - `"exlr8.manifest"`: JSON map of `layer_name -> Exlr8LayerMeta` declaring
//!   `version`, `out_features`, `in_features`, `group_size`, `has_bias`, and a
//!   64-character lowercase hex SHA-256 checksum over metadata + raw tensor bytes.
//!
//! Each layer stores:
//! - `"{layer}.packed"` (`U32`, `[out_features, words_per_row]`)
//! - `"{layer}.scales"` (`F32` / `F16` / `BF16`, `[out_features, in_features / group_size]`)
//! - `"{layer}.codebook"` (`F32` / `F16` / `BF16`, `[64]` for v2 or `[256]` for v4)
//! - Optional `"{layer}.bias"` (`F32` / `F16` / `BF16`, `[out_features]`)
//!
//! Every load path is **fail-closed**: bad format tags, unsupported versions,
//! missing tensors, mismatched dtypes/shapes, non-finite payloads, or corrupted
//! checksums fail immediately before any GPU kernel executes.

mod format;
mod io;
mod linear;

pub use format::{Exlr8Error, Exlr8Header, Exlr8LayerMeta};
pub use io::{
    Exlr8Checkpoint, Exlr8LayerPayload, serialize_exlr8_safetensors, write_exlr8_safetensors,
};
pub use linear::Exlr8Linear;

/// SafeTensors `__metadata__` key identifying the EXLR8 container format.
pub const EXLR8_META_FORMAT_KEY: &str = "exlr8.format";
/// Required value of [`EXLR8_META_FORMAT_KEY`].
pub const EXLR8_META_FORMAT_VALUE: &str = "exlr8";
/// SafeTensors `__metadata__` key identifying the EXLR8 trellis version (`"2"` or `"4"`).
pub const EXLR8_META_VERSION_KEY: &str = "exlr8.version";
/// SafeTensors `__metadata__` key holding the JSON layer manifest.
pub const EXLR8_META_MANIFEST_KEY: &str = "exlr8.manifest";

#[cfg(test)]
mod tests;
