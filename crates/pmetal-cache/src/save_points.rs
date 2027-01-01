//! Interior grid save-point planning and canonical JSON serialization for
//! deterministic SSD prefix caching.
//!
//! When a harness appends or changes a tool near the end of a long system+tools
//! block, a save point placed only at the end of the block misses on the next
//! request. [`plan_system_tools_save_point`] picks an interior position on a
//! fixed token grid (default 4096) with at least `min_margin` tokens (default
//! 2048) remaining before the block boundary so prompts sharing the start of
//! the block share the persisted `.pmkv` file.
//!
//! [`canonical_json_bytes`] recursively sorts JSON object keys so `config.json`
//! and `KvConfigFingerprint` hashes are independent of object key insertion order.

use serde_json::Value;

/// Default token grid spacing for interior system+tools save points.
pub const DEFAULT_SAVE_POINT_GRID: usize = 4096;

/// Default minimum margin (in tokens) kept clear before `block_end_tokens`.
pub const DEFAULT_SAVE_POINT_MIN_MARGIN: usize = 2048;

/// Plan an interior prefix-cache save point inside a system+tools block.
///
/// Returns the largest multiple of `grid` that is
/// `<= block_end_tokens.saturating_sub(min_margin)` and `>= grid`, or `None`
/// if `grid == 0` or the block is too short to fit such a multiple.
#[must_use]
pub fn plan_system_tools_save_point(
    block_end_tokens: usize,
    grid: usize,
    min_margin: usize,
) -> Option<usize> {
    if grid == 0 {
        return None;
    }
    let ceiling = block_end_tokens.saturating_sub(min_margin);
    if ceiling < grid {
        return None;
    }
    let save_point = (ceiling / grid) * grid;
    (save_point >= grid).then_some(save_point)
}

/// Plan an interior save point using [`DEFAULT_SAVE_POINT_GRID`] (4096) and
/// [`DEFAULT_SAVE_POINT_MIN_MARGIN`] (2048).
#[must_use]
pub fn default_system_tools_save_point(block_end_tokens: usize) -> Option<usize> {
    plan_system_tools_save_point(
        block_end_tokens,
        DEFAULT_SAVE_POINT_GRID,
        DEFAULT_SAVE_POINT_MIN_MARGIN,
    )
}

/// Serialize `value` into deterministic compact JSON bytes with all object keys
/// recursively sorted in lexicographical order.
#[must_use]
pub fn canonical_json_bytes(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    write_canonical_json(value, &mut out);
    out
}

/// Append canonical JSON (recursively sorted object keys) for `value` to `out`.
pub fn write_canonical_json(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            out.push(b'{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                if let Ok(encoded_key) = serde_json::to_vec(key) {
                    out.extend_from_slice(&encoded_key);
                }
                out.push(b':');
                write_canonical_json(&map[*key], out);
            }
            out.push(b'}');
        }
        Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_canonical_json(item, out);
            }
            out.push(b']');
        }
        other => {
            if let Ok(encoded) = serde_json::to_vec(other) {
                out.extend_from_slice(&encoded);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn grid_save_point_respects_4096_grid_and_2048_margin() {
        assert_eq!(plan_system_tools_save_point(0, 4096, 2048), None);
        assert_eq!(plan_system_tools_save_point(4096, 4096, 2048), None);
        assert_eq!(plan_system_tools_save_point(6143, 4096, 2048), None);
        assert_eq!(plan_system_tools_save_point(6144, 4096, 2048), Some(4096));
        assert_eq!(
            plan_system_tools_save_point(28_820, 4096, 2048),
            Some(24_576)
        );
        // Slightly different tool-list endings share the exact same interior save point.
        assert_eq!(
            plan_system_tools_save_point(29_143, 4096, 2048),
            Some(24_576)
        );
        assert_eq!(plan_system_tools_save_point(10_240, 4096, 2048), Some(8192));
        assert_eq!(plan_system_tools_save_point(10_239, 4096, 2048), Some(4096));
        assert_eq!(plan_system_tools_save_point(14, 4, 2), Some(12));
        assert_eq!(plan_system_tools_save_point(14, 0, 2), None);
        assert_eq!(default_system_tools_save_point(28_820), Some(24_576));
    }

    #[test]
    fn canonical_json_sorts_nested_keys_deterministically() {
        let a: Value =
            serde_json::from_str(r#"{"z":1,"nested":{"b":[2,{"d":4,"c":3}],"a":true},"a":"hi"}"#)
                .unwrap();
        let b: Value =
            serde_json::from_str(r#"{"a":"hi","nested":{"a":true,"b":[2,{"c":3,"d":4}]},"z":1}"#)
                .unwrap();
        let ba = canonical_json_bytes(&a);
        let bb = canonical_json_bytes(&b);
        assert_eq!(ba, bb);
        assert_eq!(
            String::from_utf8(ba).unwrap(),
            r#"{"a":"hi","nested":{"a":true,"b":[2,{"c":3,"d":4}]},"z":1}"#
        );

        // Arrays preserve element order.
        let arr1 = json!([{"b": 1, "a": 2}, {"d": 3, "c": 4}]);
        let arr2 = json!([{"c": 4, "d": 3}, {"a": 2, "b": 1}]);
        assert_ne!(canonical_json_bytes(&arr1), canonical_json_bytes(&arr2));
    }
}
