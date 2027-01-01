//! Expert weight packing tool for SSD-offloaded MoE inference.
//!
//! Reads safetensors model files and writes per-layer packed expert binary files
//! for use with the expert offloading system.  Each layer produces a single
//! `layer_XX.bin` file where expert `E` starts at byte `E * expert_size`, and a
//! `layout.json` describes the binary layout for the reader.
//!
//! Supports both pre-quantized models (safetensors already contains `.scales`
//! and `.biases` alongside `.weight`) and full-precision models where
//! affine per-group quantization is performed on the fly.
//!
//! # Usage
//!
//! ```text
//! pmetal pack-experts --model <path> --output <dir> [--bits 4]
//! ```

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::expert_layout::{ExpertComponent, ExpertPackKind, ExpertPackLayout, PackedBits};
use anyhow::{Context, Result, bail};

pub mod archive;
mod layout;
pub(crate) use layout::ShardReader;
mod pack;
mod quantize;
pub mod rans;
pub(crate) mod stream;
mod util;

pub use archive::{
    ArchiveEntry, ArchiveFixedHeader, ArchiveManifest, ExpertArchiveReader, ExpertArchiveWriter,
    PMEX_ENTRY_ALIGNMENT, PMEX_FIXED_HEADER_LEN, PMEX_FLAG_PAGE_ALIGNED_64K, PMEX_FLAG_SHA256,
    PMEX_MAGIC, PMEX_PAYLOAD_ALIGNMENT, PMEX_VERSION,
};
#[allow(unused_imports)]
use layout::*;
pub use pack::pack_experts;
#[allow(unused_imports)]
use quantize::*;
pub use quantize::{EncodedExpertMatrix, PackFormat, decode_expert_matrix, encode_expert_matrix};
pub use rans::{
    RANS_ALPHABET, RANS_FORMAT_NAME, RANS_L, RANS_M, RANS_METADATA_KEY, RANS_NSTREAMS,
    RANS_SCALE_BITS, RANS_SCALE_BITS_MAX, RANS_SLACK, RANS_TABLE_ID, RANS_TABLE_KEY, RansError,
    RansRecord, RansTable, RepackManifest, ShardManifestEntry, decode_record_batched,
    decode_record_checked, decode_stream_checked, encode_nibbles, encode_packed, parse_record,
    record_header_bytes,
};
#[allow(unused_imports)]
use util::*;

#[cfg(test)]
mod tests;
