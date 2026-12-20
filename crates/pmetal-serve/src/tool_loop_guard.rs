//! Opt-in sliding-window tool-call loop detection and canonical JSON helpers.
//!
//! Tracks SHA-256 digests of normalized `(tool_name, canonical_json_args)`
//! invocations over a bounded sliding window. When the same canonical call
//! repeats `max_repeats` or more times inside `window`, [`ToolLoopGuard`]
//! returns [`ToolLoopDecision::LoopDetected`] so serving code can halt cleanly
//! with [`FINISH_REASON_TOOL_LOOP`].

use std::collections::{BTreeMap, VecDeque};

use serde_json::Value;
use sha2::{Digest, Sha256};

/// Structured finish reason emitted when [`ToolLoopGuard`] halts a loop.
pub const FINISH_REASON_TOOL_LOOP: &str = "tool_loop_detected";

/// Configuration for [`ToolLoopGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolLoopGuardConfig {
    /// Sliding window length (number of most recent tool calls tracked).
    pub window: usize,
    /// Number of identical canonical calls within `window` that triggers a halt.
    pub max_repeats: usize,
}

impl Default for ToolLoopGuardConfig {
    fn default() -> Self {
        Self {
            window: 8,
            max_repeats: 3,
        }
    }
}

/// Outcome of recording a single tool invocation in [`ToolLoopGuard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolLoopDecision {
    /// Call is within repeat bounds; continue executing.
    Allow,
    /// Repetitive tool-call loop detected.
    LoopDetected {
        /// Tool name that repeated.
        tool_name: String,
        /// Lowercase hex SHA-256 digest of `(tool_name, canonical_json_args)`.
        hash_hex: String,
        /// Occurrences observed in the current sliding window (including this call).
        occurrences: usize,
        /// Configured sliding window size.
        window: usize,
    },
}

/// Canonicalize a JSON value recursively by sorting every object's keys in
/// lexicographic order.
fn canonicalize_value(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k, canonicalize_value(v));
            }
            let out = sorted.into_iter().collect();
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(canonicalize_value).collect()),
        scalar => scalar,
    }
}

/// Strictly parse and canonicalize a tool-call JSON arguments string.
///
/// Rejects malformed JSON or trailing garbage, sorts all object keys
/// recursively, and emits compact JSON with no insignificant whitespace.
pub fn canonical_json_args(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok("{}".to_string());
    }
    let value: Value =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid tool arguments JSON: {e}"))?;
    let canonical = canonicalize_value(value);
    serde_json::to_string(&canonical)
        .map_err(|e| format!("failed to serialize canonical tool arguments: {e}"))
}

/// Compute the SHA-256 digest of a normalized `(tool_name, canonical_json)` pair.
pub fn hash_tool_invocation(tool_name: &str, canonical_json: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    let name_trimmed = tool_name.trim();
    hasher.update((name_trimmed.len() as u64).to_le_bytes());
    hasher.update(name_trimmed.as_bytes());
    hasher.update((canonical_json.len() as u64).to_le_bytes());
    hasher.update(canonical_json.as_bytes());
    hasher.finalize().into()
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Sliding-window detector for repetitive tool-call loops.
#[derive(Debug, Clone)]
pub struct ToolLoopGuard {
    config: ToolLoopGuardConfig,
    recent: VecDeque<[u8; 32]>,
}

impl ToolLoopGuard {
    /// Create a new opt-in loop guard with `config`.
    ///
    /// Window and repeat thresholds are clamped to at least 1/2 respectively
    /// only when constructed via [`Self::new`] with invalid zeros disabled via
    /// [`Self::is_enabled`].
    pub fn new(config: ToolLoopGuardConfig) -> Self {
        Self {
            config,
            recent: VecDeque::with_capacity(config.window.min(256)),
        }
    }

    /// Whether loop detection is active (`window > 0 && max_repeats > 1`).
    pub fn is_enabled(&self) -> bool {
        self.config.window > 0 && self.config.max_repeats > 1
    }

    /// Clear recorded tool-call history.
    pub fn reset(&mut self) {
        self.recent.clear();
    }

    /// Record a tool call and return whether it trips the sliding-window loop limit.
    pub fn record(&mut self, tool_name: &str, raw_args: &str) -> Result<ToolLoopDecision, String> {
        let canonical = canonical_json_args(raw_args)?;
        if !self.is_enabled() {
            return Ok(ToolLoopDecision::Allow);
        }
        let digest = hash_tool_invocation(tool_name, &canonical);
        if self.recent.len() == self.config.window {
            self.recent.pop_front();
        }
        self.recent.push_back(digest);
        let occurrences = self.recent.iter().filter(|&&d| d == digest).count();
        if occurrences >= self.config.max_repeats {
            Ok(ToolLoopDecision::LoopDetected {
                tool_name: tool_name.trim().to_string(),
                hash_hex: hex_encode(&digest),
                occurrences,
                window: self.config.window,
            })
        } else {
            Ok(ToolLoopDecision::Allow)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_json_sorts_keys_recursively_and_rejects_bad_json() {
        let a = canonical_json_args(r#" { "b": 1, "a": { "z": true, "m": [2, 1] } } "#).unwrap();
        let b = canonical_json_args(r#"{"a":{"m":[2,1],"z":true},"b":1}"#).unwrap();
        assert_eq!(a, b);
        assert_eq!(a, r#"{"a":{"m":[2,1],"z":true},"b":1}"#);
        assert_eq!(canonical_json_args("   ").unwrap(), "{}");
        assert!(canonical_json_args(r#"{"a": 1} trailing"#).is_err());
        assert!(canonical_json_args("{bad").is_err());
    }

    #[test]
    fn tool_loop_guard_detects_equivalent_reordered_calls_and_slides() {
        let mut guard = ToolLoopGuard::new(ToolLoopGuardConfig {
            window: 4,
            max_repeats: 3,
        });
        assert_eq!(
            guard.record("search", r#"{"b":2,"a":1}"#).unwrap(),
            ToolLoopDecision::Allow
        );
        assert_eq!(
            guard.record("search", r#"{"a":1,"b":2}"#).unwrap(),
            ToolLoopDecision::Allow
        );
        match guard
            .record("search", r#" { "a" : 1 , "b" : 2 } "#)
            .unwrap()
        {
            ToolLoopDecision::LoopDetected {
                tool_name,
                hash_hex,
                occurrences,
                window,
            } => {
                assert_eq!(tool_name, "search");
                assert_eq!(hash_hex.len(), 64);
                assert_eq!(occurrences, 3);
                assert_eq!(window, 4);
            }
            other => panic!("expected loop detected, got {other:?}"),
        }

        // Different calls push old hashes out of the sliding window.
        guard.record("other", r#"{"x":1}"#).unwrap();
        guard.record("other", r#"{"x":2}"#).unwrap();
        guard.record("other", r#"{"x":3}"#).unwrap();
        assert_eq!(
            guard.record("search", r#"{"a":1,"b":2}"#).unwrap(),
            ToolLoopDecision::Allow
        );
    }

    #[test]
    fn disabled_guard_always_allows_valid_json() {
        let mut guard = ToolLoopGuard::new(ToolLoopGuardConfig {
            window: 0,
            max_repeats: 3,
        });
        assert!(!guard.is_enabled());
        for _ in 0..5 {
            assert_eq!(guard.record("ping", "{}").unwrap(), ToolLoopDecision::Allow);
        }
    }
}
