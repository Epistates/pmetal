//! `pmetal pack-experts` — pack routed MoE expert weights into shard files.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "PackExperts", subcommand = "pack-experts")]
#[serde(rename_all = "snake_case")]
pub struct PackExpertsSpec {
    #[job(
        label = "Model",
        group = "Source",
        argv = "--model",
        kind = "model_picker",
        accepts = "moe",
        required
    )]
    #[serde(default)]
    pub model: String,

    #[job(
        label = "Output Dir",
        group = "Output",
        argv = "--output",
        kind = "path",
        default = "./packed_experts"
    )]
    #[serde(default = "default_output")]
    pub output: String,

    #[job(
        label = "Bits",
        group = "Quantization",
        help = "Quantization bit width for packed experts: 2, 4, or 8",
        argv = "--bits",
        kind = "enum",
        enum_options = ["2", "4", "8"]
    )]
    #[serde(default, deserialize_with = "deserialize_opt_u8_from_int_or_str")]
    pub bits: Option<u8>,
}

impl Default for PackExpertsSpec {
    fn default() -> Self {
        Self {
            model: String::new(),
            output: default_output(),
            bits: None,
        }
    }
}

impl PackExpertsSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_output() -> String {
    "./packed_experts".to_string()
}

/// Accept either a JSON integer (`2`) or a numeric string (`"2"`) for `Option<u8>`
/// enum fields produced by text-based form builders.
fn deserialize_opt_u8_from_int_or_str<'de, D>(deserializer: D) -> Result<Option<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Visitor;
    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = Option<u8>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a u8 integer, numeric string, empty string, or null")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
            u8::try_from(v)
                .map(Some)
                .map_err(|_| E::custom(format!("bit width {v} out of range for u8")))
        }

        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
            u8::try_from(v)
                .map(Some)
                .map_err(|_| E::custom(format!("bit width {v} out of range for u8")))
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            trimmed
                .parse::<u8>()
                .map(Some)
                .map_err(|e| E::custom(format!("invalid u8 `{trimmed}`: {e}")))
        }
    }
    deserializer.deserialize_any(Visitor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_only_allows_two_four_or_eight() {
        for bits in [None, Some(2), Some(4), Some(8)] {
            let mut spec = PackExpertsSpec {
                model: "m".into(),
                bits,
                ..Default::default()
            };
            assert!(spec.normalize().is_ok(), "bits={bits:?}");
        }
        for bits in [Some(3), Some(5), Some(6)] {
            let mut spec = PackExpertsSpec {
                model: "m".into(),
                bits,
                ..Default::default()
            };
            let errs = spec.normalize().expect_err("invalid bits must fail");
            assert!(errs.iter().any(|e| e.field == "bits"), "{errs:?}");
        }
    }

    #[test]
    fn bits_deserializes_from_int_or_string_enum_value() {
        let from_int: PackExpertsSpec = serde_json::from_str(r#"{"model":"m","bits":2}"#).unwrap();
        assert_eq!(from_int.bits, Some(2));
        let from_str: PackExpertsSpec =
            serde_json::from_str(r#"{"model":"m","bits":"4"}"#).unwrap();
        assert_eq!(from_str.bits, Some(4));
        let from_empty: PackExpertsSpec =
            serde_json::from_str(r#"{"model":"m","bits":""}"#).unwrap();
        assert_eq!(from_empty.bits, None);
        let from_null: PackExpertsSpec =
            serde_json::from_str(r#"{"model":"m","bits":null}"#).unwrap();
        assert_eq!(from_null.bits, None);
    }
}
