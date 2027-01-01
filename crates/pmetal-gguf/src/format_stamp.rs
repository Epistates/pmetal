//! TRUST-VERIFY-REFUSE GGUF / safetensors format stamp validator.
//!
//! Format-stamp validation rules:
//! - Reads `__metadata__["pmetal.fmt"]` JSON objects mapping tensor names to
//!   canonical format **name** strings (never private numeric ordinals).
//! - Caps combined ingested stamp entries at [`MAX_FMT_STAMP_ENTRIES`] (4096).
//! - Tolerates agreeing duplicate claims across shards; loudly refuses
//!   conflicting claims naming the tensor and both claimed formats.
//! - **Mandatory stamp ordering**: when a tensor is stamped `"int4-rans256-g0"`,
//!   resolution returns [`ResolvedFormat::StampGatedRans`] **ahead of** any
//!   byte-arithmetic inference (which is structurally impossible for
//!   entropy-coded tensors). An unstamped `U8` blob is never presumed rANS.
//! - Recognizes `fp8-e4m3-b128` with both `f32` (`ceil(O/128)*ceil(I/128)*4`
//!   scale bytes) and `ue8m0` (`ceil(O/128)*ceil(I/128)` scale bytes) scale
//!   encodings, loudly refusing `ue8m0` as recognized-but-unimplemented even
//!   when stamped.
//! - Handles the `fmt=1` (`int8-row`) vs `fmt=8` (`fp8-e4m3-b128`) shape
//!   collision safely (unstamped -> `int8-row`; stamped `fp8-e4m3-b128` ->
//!   `fp8-e4m3-b128`), and the `fmt=6` (`e8-iq3-lattice`) vs `fmt=8` collision
//!   (unstamped -> refused; matching stamp -> resolved).

use std::collections::BTreeMap;

/// PMetal per-tensor format stamp metadata key.
pub const PMETAL_FMT_KEY: &str = "pmetal.fmt";
/// Optional container-level declared format array key.
pub const PMETAL_CONTAINER_FORMATS_KEY: &str = "pmetal.container.formats";
/// Canonical format name for lossless 256-stream rANS int4 experts.
pub const RANS_FORMAT_NAME: &str = "int4-rans256-g0";
/// Canonical format name for 128x128 block-scaled FP8 E4M3 weights.
pub const FP8_E4M3_B128_NAME: &str = "fp8-e4m3-b128";
/// Maximum combined stamped tensor entries accepted across a container's shards.
pub const MAX_FMT_STAMP_ENTRIES: usize = 4096;

/// Physical encoding of a format's secondary scale array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleEncoding {
    /// 32-bit IEEE float scales (4 bytes per block/row/group).
    F32,
    /// Unsigned 8-bit power-of-two exponent scales (1 byte per block/group).
    Ue8m0,
}

/// Resolved format identity returned by [`FormatStampRegistry::resolve_tensor_format`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedFormat {
    /// Stamp-gated entropy-coded `int4-rans256-g0` record (dispatched ahead of inference).
    StampGatedRans {
        /// Canonical format name (`"int4-rans256-g0"`).
        format_name: String,
    },
    /// Plain `f32` tensor (no scale sidecar).
    F32,
    /// Signed per-row `int8` tensor with `f32` row scales.
    Int8Row,
    /// Packed per-row `int4` tensor with `f32` row scales.
    Int4Row,
    /// Packed per-row `int2` tensor with `f32` row scales.
    Int2Row,
    /// Grouped `int3-g64` tensor (24B per 64-element group + `f32` group scales).
    Int3G64,
    /// E8/IQ3 lattice super-block tensor (98B per 256 elements + 4-byte `.qs` tag).
    E8Iq3Lattice,
    /// Block-scaled FP8 E4M3 tensor (`128x128` blocks) with declared scale encoding.
    Fp8E4m3B128 {
        /// Physical encoding of the block scale array.
        scale_encoding: ScaleEncoding,
    },
}

impl ResolvedFormat {
    /// Canonical registry name string for this format.
    pub fn name(&self) -> &str {
        match self {
            Self::StampGatedRans { format_name } => format_name.as_str(),
            Self::F32 => "f32",
            Self::Int8Row => "int8-row",
            Self::Int4Row => "int4-row",
            Self::Int2Row => "int2-row",
            Self::Int3G64 => "int3-g64",
            Self::E8Iq3Lattice => "e8-iq3-lattice",
            Self::Fp8E4m3B128 { .. } => FP8_E4M3_B128_NAME,
        }
    }
}

/// Errors produced by [`FormatStampRegistry`] under TRUST-VERIFY-REFUSE rules.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FormatStampError {
    /// Stamp metadata blob failed JSON parsing.
    #[error("shard '{source_name}' key '{key}': invalid JSON: {detail}")]
    InvalidJson {
        /// Shard filename or logical source identifier.
        source_name: String,
        /// Metadata key (`pmetal.fmt`).
        key: String,
        /// Underlying parse error message.
        detail: String,
    },
    /// Stamp metadata value is not a JSON object.
    #[error("shard '{source_name}' key '{key}': expected JSON object mapping tensor -> format")]
    NotObject {
        /// Shard filename or logical source identifier.
        source_name: String,
        /// Metadata key.
        key: String,
    },
    /// An entry inside the stamp map is not a JSON string.
    #[error("shard '{source_name}' key '{key}' tensor '{tensor}': format stamp must be a string")]
    NonStringValue {
        /// Shard filename or logical source identifier.
        source_name: String,
        /// Metadata key.
        key: String,
        /// Offending tensor name.
        tensor: String,
    },
    /// Combined stamp map exceeded [`MAX_FMT_STAMP_ENTRIES`] (4096).
    #[error("format stamp entry count {count} exceeds maximum {max}")]
    TooManyEntries {
        /// Attempted total entry count.
        count: usize,
        /// Hard entry limit.
        max: usize,
    },
    /// Two shards or metadata keys claimed different formats for the same tensor.
    #[error("conflicting format stamp for tensor '{tensor}': '{first}' vs '{second}'")]
    ConflictingClaim {
        /// Tensor name with disagreeing stamps.
        tensor: String,
        /// Previously recorded format claim.
        first: String,
        /// Conflicting newly ingested format claim.
        second: String,
    },
    /// Stamp names a format string unrecognized by this build.
    #[error("tensor '{tensor}': unrecognized format stamp '{stamped}'")]
    UnknownFormat {
        /// Tensor name.
        tensor: String,
        /// Unrecognized stamped format string.
        stamped: String,
    },
    /// Stamped format disagrees with byte-arithmetic inference.
    #[error("tensor '{tensor}': format stamp '{stamped}' disagrees with inferred '{inferred}'")]
    StampMismatch {
        /// Tensor name.
        tensor: String,
        /// Format declared by metadata stamp.
        stamped: String,
        /// Format inferred from tensor byte counts.
        inferred: String,
    },
    /// Tensor uses a recognized scale encoding that this build refuses to decode.
    #[error(
        "tensor '{tensor}': {format} with {encoding} scales recognized but not implemented; \
         only f32 block scales are supported in this build"
    )]
    UnsupportedScaleEncoding {
        /// Tensor name.
        tensor: String,
        /// Recognized weight format name.
        format: String,
        /// Recognized unimplemented scale encoding name.
        encoding: String,
    },
    /// Byte geometry matches multiple formats and no valid stamp disambiguated it.
    #[error("tensor '{tensor}': ambiguous byte geometry matches [{candidates}]; stamp required")]
    UnresolvedCollision {
        /// Tensor name.
        tensor: String,
        /// Comma-separated candidate format names.
        candidates: String,
    },
    /// Stamped `int4-rans256-g0` tensor lacks the mandatory shard decode table.
    #[error("tensor '{tensor}': stamped int4-rans256-g0 but shard lacks decode table metadata")]
    MissingRansTable {
        /// Tensor name.
        tensor: String,
    },
    /// Byte counts do not match any known fixed-ratio format.
    #[error(
        "tensor '{tensor}': unrecognized byte geometry (O={out_dim}, I={in_dim}, \
         weight_bytes={weight_bytes}, scale_bytes={scale_bytes})"
    )]
    UnknownGeometry {
        /// Tensor name.
        tensor: String,
        /// Output rows (`O`).
        out_dim: usize,
        /// Input columns (`I`).
        in_dim: usize,
        /// Weight tensor byte length.
        weight_bytes: u64,
        /// Companion scale tensor byte length.
        scale_bytes: u64,
    },
}

/// Container-wide validated format stamp table ingested from shard metadata.
#[derive(Debug, Default, Clone)]
pub struct FormatStampRegistry {
    entries: BTreeMap<String, String>,
}

impl FormatStampRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of unique stamped tensor names stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no format stamps have been ingested yet.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up the stamped format name for `tensor`, if present.
    pub fn get(&self, tensor: &str) -> Option<&str> {
        self.entries.get(tensor).map(String::as_str)
    }

    /// Ingest `__metadata__["pmetal.fmt"]` from one shard's metadata dictionary.
    pub fn ingest_shard_metadata(
        &mut self,
        shard_name: &str,
        metadata: &BTreeMap<String, String>,
    ) -> Result<(), FormatStampError> {
        if let Some(raw) = metadata.get(PMETAL_FMT_KEY) {
            self.ingest_json_blob(shard_name, PMETAL_FMT_KEY, raw)?;
        }
        Ok(())
    }

    /// Parse and merge one JSON stamp object into the registry, enforcing the
    /// 4096-entry cap and refusing conflicting multi-shard claims.
    pub fn ingest_json_blob(
        &mut self,
        source_name: &str,
        key: &str,
        raw: &str,
    ) -> Result<(), FormatStampError> {
        let value: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| FormatStampError::InvalidJson {
                source_name: source_name.to_string(),
                key: key.to_string(),
                detail: e.to_string(),
            })?;
        let Some(obj) = value.as_object() else {
            return Err(FormatStampError::NotObject {
                source_name: source_name.to_string(),
                key: key.to_string(),
            });
        };
        for (tensor, val) in obj {
            let Some(fmt_name) = val.as_str() else {
                return Err(FormatStampError::NonStringValue {
                    source_name: source_name.to_string(),
                    key: key.to_string(),
                    tensor: tensor.clone(),
                });
            };
            if let Some(existing) = self.entries.get(tensor) {
                if existing != fmt_name {
                    return Err(FormatStampError::ConflictingClaim {
                        tensor: tensor.clone(),
                        first: existing.clone(),
                        second: fmt_name.to_string(),
                    });
                }
                continue;
            }
            if self.entries.len() >= MAX_FMT_STAMP_ENTRIES {
                return Err(FormatStampError::TooManyEntries {
                    count: self.entries.len() + 1,
                    max: MAX_FMT_STAMP_ENTRIES,
                });
            }
            self.entries.insert(tensor.clone(), fmt_name.to_string());
        }
        Ok(())
    }

    /// Resolve a tensor's format using TRUST-VERIFY-REFUSE rules.
    ///
    /// Stamp-gated `int4-rans256-g0` dispatch runs **ahead of** byte-arithmetic
    /// inference because entropy-coded weight lengths are data-dependent.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_tensor_format(
        &self,
        tensor: &str,
        out_dim: usize,
        in_dim: usize,
        weight_bytes: u64,
        scale_bytes: u64,
        has_rans_table: bool,
    ) -> Result<ResolvedFormat, FormatStampError> {
        let stamped = self.get(tensor);

        // 1. MANDATORY STAMP-GATED DISPATCH AHEAD OF BYTE ARITHMETIC.
        if stamped == Some(RANS_FORMAT_NAME) {
            if !has_rans_table {
                return Err(FormatStampError::MissingRansTable {
                    tensor: tensor.to_string(),
                });
            }
            return Ok(ResolvedFormat::StampGatedRans {
                format_name: RANS_FORMAT_NAME.to_string(),
            });
        }

        // Validate recognized stamp strings early.
        if let Some(name) = stamped
            && !matches!(
                name,
                "f32"
                    | "int8-row"
                    | "int4-row"
                    | "int2-row"
                    | "int3-g64"
                    | "e8-iq3-lattice"
                    | FP8_E4M3_B128_NAME
            )
        {
            return Err(FormatStampError::UnknownFormat {
                tensor: tensor.to_string(),
                stamped: name.to_string(),
            });
        }

        let o = out_dim as u64;
        let i = in_dim as u64;
        let nblk_o = out_dim.div_ceil(128) as u64;
        let nblk_i = in_dim.div_ceil(128) as u64;
        let fp8_blocks = nblk_o.saturating_mul(nblk_i);
        let fp8_f32_ns = fp8_blocks.saturating_mul(4);
        let fp8_ue8m0_ns = fp8_blocks;

        // 2. Weight-byte == O * I branch: int8-row (fmt=1), fp8-e4m3-b128 (fmt=8),
        //    and small-shape fmt=6 (I == 98, ns == 4) collisions.
        if weight_bytes == o.saturating_mul(i) && out_dim > 0 && in_dim > 0 {
            let is_int8 = scale_bytes == o.saturating_mul(4);
            let is_fp8_f32 = scale_bytes == fp8_f32_ns;
            let is_fp8_ue8m0 = scale_bytes == fp8_ue8m0_ns;
            let is_e8_tag = in_dim == 98 && scale_bytes == 4;

            if is_e8_tag && (is_fp8_f32 || is_fp8_ue8m0) {
                return match stamped {
                    None => Err(FormatStampError::UnresolvedCollision {
                        tensor: tensor.to_string(),
                        candidates: "e8-iq3-lattice, fp8-e4m3-b128".to_string(),
                    }),
                    Some("e8-iq3-lattice") => Ok(ResolvedFormat::E8Iq3Lattice),
                    Some(FP8_E4M3_B128_NAME) => {
                        if is_fp8_ue8m0 && !is_fp8_f32 {
                            Err(FormatStampError::UnsupportedScaleEncoding {
                                tensor: tensor.to_string(),
                                format: FP8_E4M3_B128_NAME.to_string(),
                                encoding: "ue8m0".to_string(),
                            })
                        } else {
                            Ok(ResolvedFormat::Fp8E4m3B128 {
                                scale_encoding: ScaleEncoding::F32,
                            })
                        }
                    }
                    Some(other) => Err(FormatStampError::StampMismatch {
                        tensor: tensor.to_string(),
                        stamped: other.to_string(),
                        inferred: "e8-iq3-lattice|fp8-e4m3-b128".to_string(),
                    }),
                };
            }

            // fmt=1 vs fmt=8 collision: unstamped defaults
            // to `int8-row`; stamped `fp8-e4m3-b128` overrides (refusing UE8M0).
            if is_int8 && (is_fp8_f32 || is_fp8_ue8m0) {
                return match stamped {
                    None | Some("int8-row") => Ok(ResolvedFormat::Int8Row),
                    Some(FP8_E4M3_B128_NAME) => {
                        if is_fp8_ue8m0 && !is_fp8_f32 {
                            Err(FormatStampError::UnsupportedScaleEncoding {
                                tensor: tensor.to_string(),
                                format: FP8_E4M3_B128_NAME.to_string(),
                                encoding: "ue8m0".to_string(),
                            })
                        } else {
                            Ok(ResolvedFormat::Fp8E4m3B128 {
                                scale_encoding: ScaleEncoding::F32,
                            })
                        }
                    }
                    Some(other) => Err(FormatStampError::StampMismatch {
                        tensor: tensor.to_string(),
                        stamped: other.to_string(),
                        inferred: "int8-row|fp8-e4m3-b128".to_string(),
                    }),
                };
            }

            if is_fp8_ue8m0 {
                if let Some(name) = stamped
                    && name != FP8_E4M3_B128_NAME
                {
                    return Err(FormatStampError::StampMismatch {
                        tensor: tensor.to_string(),
                        stamped: name.to_string(),
                        inferred: FP8_E4M3_B128_NAME.to_string(),
                    });
                }
                return Err(FormatStampError::UnsupportedScaleEncoding {
                    tensor: tensor.to_string(),
                    format: FP8_E4M3_B128_NAME.to_string(),
                    encoding: "ue8m0".to_string(),
                });
            }

            if is_fp8_f32 {
                return verify_stamp(
                    tensor,
                    stamped,
                    ResolvedFormat::Fp8E4m3B128 {
                        scale_encoding: ScaleEncoding::F32,
                    },
                );
            }

            if is_int8 {
                return verify_stamp(tensor, stamped, ResolvedFormat::Int8Row);
            }
        }

        // 3. Remaining fixed-ratio byte arithmetic formats.
        let i4_bytes = o.saturating_mul(in_dim.div_ceil(2) as u64);
        let i2_bytes = o.saturating_mul(in_dim.div_ceil(4) as u64);
        let i3_groups = o.saturating_mul(in_dim.div_ceil(64) as u64);
        let e8_bytes = o
            .saturating_mul(in_dim.div_ceil(256) as u64)
            .saturating_mul(98);

        let inferred = if scale_bytes == 0 && weight_bytes == o.saturating_mul(i).saturating_mul(4)
        {
            ResolvedFormat::F32
        } else if scale_bytes == 4 && weight_bytes == e8_bytes {
            ResolvedFormat::E8Iq3Lattice
        } else if scale_bytes == o.saturating_mul(4) && weight_bytes == i4_bytes {
            ResolvedFormat::Int4Row
        } else if scale_bytes == o.saturating_mul(4) && weight_bytes == i2_bytes {
            ResolvedFormat::Int2Row
        } else if scale_bytes == i3_groups.saturating_mul(4)
            && weight_bytes == i3_groups.saturating_mul(24)
        {
            ResolvedFormat::Int3G64
        } else {
            return Err(FormatStampError::UnknownGeometry {
                tensor: tensor.to_string(),
                out_dim,
                in_dim,
                weight_bytes,
                scale_bytes,
            });
        };

        verify_stamp(tensor, stamped, inferred)
    }
}

fn verify_stamp(
    tensor: &str,
    stamped: Option<&str>,
    inferred: ResolvedFormat,
) -> Result<ResolvedFormat, FormatStampError> {
    if let Some(name) = stamped
        && name != inferred.name()
    {
        return Err(FormatStampError::StampMismatch {
            tensor: tensor.to_string(),
            stamped: name.to_string(),
            inferred: inferred.name().to_string(),
        });
    }
    Ok(inferred)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mandatory_rans_stamp_dispatches_ahead_of_byte_arithmetic() {
        let mut reg = FormatStampRegistry::new();
        let mut meta = BTreeMap::new();
        meta.insert(
            PMETAL_FMT_KEY.to_string(),
            serde_json::json!({ "blk.0.ffn_down.weight": RANS_FORMAT_NAME }).to_string(),
        );
        reg.ingest_shard_metadata("shard-00001.safetensors", &meta)
            .unwrap();

        // Arbitrary entropy-coded byte size resolves to StampGatedRans when table present.
        let resolved = reg
            .resolve_tensor_format("blk.0.ffn_down.weight", 4096, 14336, 12_345, 4096 * 4, true)
            .unwrap();
        assert_eq!(resolved.name(), RANS_FORMAT_NAME);

        // Missing table refuses loudly.
        assert!(matches!(
            reg.resolve_tensor_format(
                "blk.0.ffn_down.weight",
                4096,
                14336,
                12_345,
                4096 * 4,
                false
            ),
            Err(FormatStampError::MissingRansTable { .. })
        ));

        // Unstamped U8 blob with arbitrary size is NEVER presumed rANS.
        assert!(matches!(
            reg.resolve_tensor_format("blk.1.ffn_down.weight", 4096, 14336, 12_345, 4096 * 4, true),
            Err(FormatStampError::UnknownGeometry { .. })
        ));
    }

    #[test]
    fn refuses_conflicting_multi_shard_claims_and_caps_at_4096() {
        let mut reg = FormatStampRegistry::new();
        reg.ingest_json_blob("shard-1", PMETAL_FMT_KEY, r#"{"w.weight":"int8-row"}"#)
            .unwrap();
        // Agreeing duplicate is idempotent.
        reg.ingest_json_blob("shard-2", PMETAL_FMT_KEY, r#"{"w.weight":"int8-row"}"#)
            .unwrap();
        assert_eq!(reg.len(), 1);

        // Conflicting claim refuses loudly.
        let err = reg
            .ingest_json_blob("shard-3", PMETAL_FMT_KEY, r#"{"w.weight":"fp8-e4m3-b128"}"#)
            .unwrap_err();
        assert!(matches!(err, FormatStampError::ConflictingClaim { .. }));

        // Cap at MAX_FMT_STAMP_ENTRIES (4096).
        let mut capped = FormatStampRegistry::new();
        let mut map = serde_json::Map::new();
        for idx in 0..MAX_FMT_STAMP_ENTRIES {
            map.insert(format!("t.{idx}.weight"), serde_json::json!("int8-row"));
        }
        capped
            .ingest_json_blob(
                "shard-cap",
                PMETAL_FMT_KEY,
                &serde_json::Value::Object(map).to_string(),
            )
            .unwrap();
        assert_eq!(capped.len(), MAX_FMT_STAMP_ENTRIES);
        let overflow = capped
            .ingest_json_blob(
                "shard-cap",
                PMETAL_FMT_KEY,
                r#"{"t.4096.weight":"int8-row"}"#,
            )
            .unwrap_err();
        assert!(matches!(
            overflow,
            FormatStampError::TooManyEntries {
                count: 4097,
                max: 4096
            }
        ));
    }

    #[test]
    fn fp8_f32_vs_ue8m0_and_collision_rules() {
        let mut reg = FormatStampRegistry::new();
        // Non-colliding FP8 E4M3 128x128 blocks: O=512, I=512 -> 4*4 = 16 blocks.
        let ok_fp8 = reg
            .resolve_tensor_format("attn.o.weight", 512, 512, 512 * 512, 16 * 4, false)
            .unwrap();
        assert_eq!(
            ok_fp8,
            ResolvedFormat::Fp8E4m3B128 {
                scale_encoding: ScaleEncoding::F32
            }
        );

        // UE8M0 scale encoding (16 bytes = 1 byte/block) is recognized and refused by name.
        let err_ue8m0 = reg
            .resolve_tensor_format("attn.o.weight", 512, 512, 512 * 512, 16, false)
            .unwrap_err();
        assert!(matches!(
            err_ue8m0,
            FormatStampError::UnsupportedScaleEncoding { .. }
        ));

        // fmt=1 vs fmt=8 collision: O=128, I=16384 -> O*4 = 512 == ceil(O/128)*ceil(I/128)*4 = 1*128*4.
        let unstamped = reg
            .resolve_tensor_format("coll.weight", 128, 16_384, 128 * 16_384, 512, false)
            .unwrap();
        assert_eq!(unstamped, ResolvedFormat::Int8Row);

        reg.ingest_json_blob(
            "shard-1",
            PMETAL_FMT_KEY,
            r#"{"coll.weight":"fp8-e4m3-b128","e8coll.weight":"e8-iq3-lattice"}"#,
        )
        .unwrap();
        let stamped = reg
            .resolve_tensor_format("coll.weight", 128, 16_384, 128 * 16_384, 512, false)
            .unwrap();
        assert_eq!(
            stamped,
            ResolvedFormat::Fp8E4m3B128 {
                scale_encoding: ScaleEncoding::F32
            }
        );

        // fmt=6 vs fmt=8 collision: I=98, O=1, ns=4 (both e8 tag and 1x1 fp8 f32 block).
        assert!(matches!(
            reg.resolve_tensor_format("unstamped_e8.weight", 1, 98, 98, 4, false),
            Err(FormatStampError::UnresolvedCollision { .. })
        ));
        assert_eq!(
            reg.resolve_tensor_format("e8coll.weight", 1, 98, 98, 4, false)
                .unwrap(),
            ResolvedFormat::E8Iq3Lattice
        );

        // Mismatched stamp refuses loudly.
        reg.ingest_json_blob("shard-1", PMETAL_FMT_KEY, r#"{"bad.weight":"int4-row"}"#)
            .unwrap();
        assert!(matches!(
            reg.resolve_tensor_format("bad.weight", 512, 512, 512 * 512, 512 * 4, false),
            Err(FormatStampError::StampMismatch { .. })
        ));
    }
}
