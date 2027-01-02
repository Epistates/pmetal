//! Formal serving contracts: exactness certificates, sticky provenance taint
//! bitflags, engine reporting, and fail-closed floor admission across PMetal's
//! multi-engine, speculative, and continuous-batching serving paths:
//!
//! - [`ExactnessClass`]: totally ordered exactness guarantee
//!   `Approximate < DistributionExact < SeedPathInvariant`.
//! - [`ProvenanceTaint`]: sticky derivation bitflags (`QUANTIZED_DEMOTION`,
//!   `SPLIT_PREFILL`, `FALLBACK_PATH`, `SPECULATIVE_OVERSHOOT`,
//!   `NON_DETERMINISTIC_BATCH`). Once a state or execution path acquires a taint
//!   bit, the bit propagates stickily along the derivation chain.
//! - [`ExactnessCertificate`]: per-request formal attestation surfaced in:
//!   - HTTP headers (`X-PMetal-Exactness`, `X-PMetal-Taint`, `X-PMetal-Engine`)
//!   - JSON response metadata (`pmetal_contract`)
//!   - Prometheus `/metrics` counters (`pmetal_exactness_certificates_total`,
//!     `pmetal_provenance_taint_total`, `pmetal_serving_engine_requests_total`)

use std::fmt;
use std::ops::{BitOr, BitOrAssign};
use std::str::FromStr;

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use axum::response::Response;
use serde::{Deserialize, Serialize};

use crate::error::ServeError;

/// HTTP response header naming the granted [`ExactnessClass`].
pub const X_PMETAL_EXACTNESS: &str = "x-pmetal-exactness";

/// HTTP response header naming active [`ProvenanceTaint`] flags (`"none"` when clean).
pub const X_PMETAL_TAINT: &str = "x-pmetal-taint";

/// HTTP response header naming the [`ServingEngineKind`] that served the request.
pub const X_PMETAL_ENGINE: &str = "x-pmetal-engine";

/// Optional HTTP request header demanding a minimum [`ExactnessClass`] floor
/// (`approximate`, `distribution_exact`, or `seed_path_invariant`).
/// Requests whose execution configuration cannot satisfy the floor fail closed
/// with `cert_unmatched`.
pub const X_PMETAL_MIN_EXACTNESS: &str = "x-pmetal-min-exactness";

/// Optional HTTP request header (`true`/`1`) granting explicit consent for
/// `Approximate` exactness when a caller requires a floor check.
pub const X_PMETAL_ALLOW_APPROXIMATE: &str = "x-pmetal-allow-approximate";

/// Optional HTTP request header (`true`/`1`) requesting the full structured
/// `pmetal_contract` metadata object in OpenAI JSON response bodies.
/// (Clients enforcing `X-PMetal-Min-Exactness` or setting
/// `"pmetal_contract": true` / `"include_contract": true` also receive it;
/// HTTP contract headers and `system_fingerprint` are always populated.)
pub const X_PMETAL_CONTRACT: &str = "x-pmetal-contract";

/// Ordered exactness hierarchy (`Approximate < DistributionExact < SeedPathInvariant`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum ExactnessClass {
    /// Output may differ from canonical single-lane reference (e.g. lossy KV
    /// demotion combined with unseeded sampling or tree-mask bf16 drift).
    Approximate = 0,
    /// Output is drawn from the target model's exact probability distribution
    /// (e.g. rejection-sampled speculation, quantized KV within distribution
    /// tolerance, or continuous-batched forwards).
    DistributionExact = 1,
    /// Bit- and path-invariant continuation given `(model, prompt, seed, schedule)`
    /// on a clean lossless single-lane or schedule-exact replay path.
    SeedPathInvariant = 2,
}

impl ExactnessClass {
    /// Canonical lowercase wire string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Approximate => "approximate",
            Self::DistributionExact => "distribution_exact",
            Self::SeedPathInvariant => "seed_path_invariant",
        }
    }

    /// Numeric wire rank (`0`, `1`, `2`).
    #[inline]
    #[must_use]
    pub const fn rank(self) -> u8 {
        self as u8
    }
}

impl fmt::Display for ExactnessClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ExactnessClass {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "approximate" | "approx" | "0" => Ok(Self::Approximate),
            "distribution_exact" | "distribution-exact" | "exact" | "1" => {
                Ok(Self::DistributionExact)
            }
            "seed_path_invariant" | "seed-path-invariant" | "path_invariant" | "strict" | "2" => {
                Ok(Self::SeedPathInvariant)
            }
            other => Err(format!(
                "unknown exactness class `{other}` (expected approximate, distribution_exact, or seed_path_invariant)"
            )),
        }
    }
}

/// Sticky provenance taint bitflags tracking numerical/scheduling deviations
/// along a request or cached prefix derivation chain.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ProvenanceTaint(u32);

impl ProvenanceTaint {
    /// Clean provenance — no taint bits set.
    pub const NONE: Self = Self(0);
    /// KV cache or weight/activation state passed through lossy quantization
    /// demotion (e.g. Q8/Q4/TurboQuant KV or quantized prefix snapshot).
    pub const QUANTIZED_DEMOTION: Self = Self(1 << 0);
    /// Prefill executed via disaggregated transfer, ANE+GPU+AMX split prefill,
    /// or decomposition-changing chunk boundary restoration.
    pub const SPLIT_PREFILL: Self = Self(1 << 1);
    /// Request fell back from its primary fast path (e.g. DirectMetal -> MLX,
    /// ANE -> GPU, or fused batch -> isolated per-slot retry).
    pub const FALLBACK_PATH: Self = Self(1 << 2);
    /// Speculative round overshot a stop-token / stop-sequence / `max_new_tokens`
    /// boundary and required clamping and KV tail rollback.
    pub const SPECULATIVE_OVERSHOOT: Self = Self(1 << 3);
    /// Continuous-batched or async-pipelined multi-lane execution where neighbor
    /// batching or fused reduction shape can break near-tie logits differently.
    pub const NON_DETERMINISTIC_BATCH: Self = Self(1 << 4);

    /// All defined taint flag `(flag, wire_name)` pairs in bit order.
    pub const ALL_FLAGS: &[(Self, &'static str)] = &[
        (Self::QUANTIZED_DEMOTION, "quantized_demotion"),
        (Self::SPLIT_PREFILL, "split_prefill"),
        (Self::FALLBACK_PATH, "fallback_path"),
        (Self::SPECULATIVE_OVERSHOOT, "speculative_overshoot"),
        (Self::NON_DETERMINISTIC_BATCH, "non_deterministic_batch"),
    ];

    /// Construct from raw bitmask, masking out undefined high bits.
    #[inline]
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        let known = Self::QUANTIZED_DEMOTION.0
            | Self::SPLIT_PREFILL.0
            | Self::FALLBACK_PATH.0
            | Self::SPECULATIVE_OVERSHOOT.0
            | Self::NON_DETERMINISTIC_BATCH.0;
        Self(bits & known)
    }

    /// Raw bitmask representation.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Whether zero taint bits are set.
    #[inline]
    #[must_use]
    pub const fn is_clean(self) -> bool {
        self.0 == 0
    }

    /// Whether every bit in `flag` is set in `self`.
    #[inline]
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Sticky union of two taint sets.
    #[inline]
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Set `flag` in place (sticky — never clears bits).
    #[inline]
    pub fn insert(&mut self, flag: Self) {
        self.0 |= flag.0;
    }

    /// Ordered list of active lowercase flag names.
    #[must_use]
    pub fn names(self) -> Vec<&'static str> {
        Self::ALL_FLAGS
            .iter()
            .filter_map(|&(flag, name)| self.contains(flag).then_some(name))
            .collect()
    }

    /// Header value (`"none"` when clean, else comma-separated flag names).
    #[must_use]
    pub fn header_value(self) -> String {
        if self.is_clean() {
            "none".to_string()
        } else {
            self.names().join(",")
        }
    }
}

impl BitOr for ProvenanceTaint {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        self.merge(rhs)
    }
}

impl BitOrAssign for ProvenanceTaint {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.insert(rhs);
    }
}

impl fmt::Display for ProvenanceTaint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.header_value())
    }
}

/// Execution engine that fulfilled a serving request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ServingEngineKind {
    /// Zero-allocation single-CB `DirectMetalDecoder` fast path.
    DirectMetal,
    /// Standard single-request MLX `DynamicModel` GPU path.
    #[default]
    Mlx,
    /// Continuous-batching MLX pump (`ContinuousPump`).
    MlxContinuous,
    /// Speculative decoding (`DFlash` / `DSpark` / `MTP` / `PromptLookup`).
    MlxSpeculative,
    /// Dedicated Apple Neural Engine (`AneLm`).
    Ane,
    /// Tri-processor hybrid GPU + ANE + CPU AMX co-execution.
    HybridAneGpu,
    /// Decision model (`POST /v1/systemone` / `/v1/decisions`).
    DecisionClef,
}

impl ServingEngineKind {
    /// Canonical lowercase kebab-case wire string for `X-PMetal-Engine` and Prometheus labels.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectMetal => "direct-metal",
            Self::Mlx => "mlx",
            Self::MlxContinuous => "mlx-continuous",
            Self::MlxSpeculative => "mlx-speculative",
            Self::Ane => "ane",
            Self::HybridAneGpu => "hybrid-ane-gpu",
            Self::DecisionClef => "decision-clef",
        }
    }
}

impl fmt::Display for ServingEngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Sampling mode classification recorded inside [`ExactnessCertificate`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplingModeClass {
    /// Greedy decoding (`temperature == 0.0`).
    #[default]
    Greedy,
    /// Stochastic sampling with an explicit/resolved deterministic seed.
    SeededStochastic,
    /// Stochastic sampling without a pinned seed.
    UnseededStochastic,
    /// Grammar/schema constrained sampling.
    GrammarConstrained,
}

impl SamplingModeClass {
    /// Canonical lowercase identifier.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Greedy => "greedy",
            Self::SeededStochastic => "seeded_stochastic",
            Self::UnseededStochastic => "unseeded_stochastic",
            Self::GrammarConstrained => "grammar_constrained",
        }
    }

    /// Classify from request sampling parameters.
    #[must_use]
    pub fn classify(temperature: f32, has_seed: bool, has_grammar: bool) -> Self {
        if has_grammar {
            Self::GrammarConstrained
        } else if temperature <= 0.0 {
            Self::Greedy
        } else if has_seed {
            Self::SeededStochastic
        } else {
            Self::UnseededStochastic
        }
    }
}

/// Client-requested exactness floor parsed from HTTP headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExactnessFloorRequest {
    /// Minimum required [`ExactnessClass`] (`None` when caller did not constrain it).
    pub minimum: Option<ExactnessClass>,
    /// Explicit consent for `Approximate` execution when `minimum` is set.
    pub allow_approximate: bool,
}

impl Default for ExactnessFloorRequest {
    fn default() -> Self {
        Self {
            minimum: None,
            allow_approximate: true,
        }
    }
}

impl ExactnessFloorRequest {
    /// Parse `X-PMetal-Min-Exactness` and `X-PMetal-Allow-Approximate` headers.
    pub fn from_headers(headers: &HeaderMap) -> Result<Self, ServeError> {
        let minimum = match headers.get(X_PMETAL_MIN_EXACTNESS) {
            Some(raw) => {
                let text = raw.to_str().map_err(|_| {
                    ServeError::invalid(X_PMETAL_MIN_EXACTNESS, "header value must be valid UTF-8")
                })?;
                Some(
                    ExactnessClass::from_str(text)
                        .map_err(|e| ServeError::invalid(X_PMETAL_MIN_EXACTNESS, e))?,
                )
            }
            None => None,
        };
        let allow_approximate = match headers.get(X_PMETAL_ALLOW_APPROXIMATE) {
            Some(raw) => {
                let text = raw
                    .to_str()
                    .map_err(|_| {
                        ServeError::invalid(
                            X_PMETAL_ALLOW_APPROXIMATE,
                            "header value must be valid UTF-8",
                        )
                    })?
                    .trim()
                    .to_ascii_lowercase();
                matches!(text.as_str(), "1" | "true" | "yes")
            }
            // When a caller explicitly specifies a floor without consenting to
            // approximate exactness, fail closed unless minimum == Approximate.
            None => minimum.is_none() || minimum == Some(ExactnessClass::Approximate),
        };
        Ok(Self {
            minimum,
            allow_approximate,
        })
    }
}

/// Formal per-request exactness and admission attestation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExactnessCertificate {
    /// Non-zero certificate identifier derived from the active execution profile.
    pub cert_id: u32,
    /// Granted exactness class (`Approximate < DistributionExact < SeedPathInvariant`).
    pub granted_class: ExactnessClass,
    /// Sticky provenance taint flags accumulated during execution.
    pub taint: ProvenanceTaint,
    /// Engine path that fulfilled the request.
    pub engine: ServingEngineKind,
    /// Sampling regime active for the request.
    pub sampling_mode: SamplingModeClass,
    /// Speculative decoding strategy name when active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculative_strategy: Option<String>,
    /// Number of tokens delivered via mid-tick partial emission.
    pub partial_emits: usize,
    /// Number of previously generated tokens replayed schedule-exact after preemption.
    pub decode_replayed_tokens: usize,
    /// Number of speculative overshoot tokens trimmed at stop/max-token boundaries.
    pub speculative_overshoot_tokens: usize,
    /// Portable FNV-1a-64 hex provenance digest covering the certificate tuple.
    pub provenance_digest: String,
}

impl Default for ExactnessCertificate {
    fn default() -> Self {
        Self::certify(
            ServingEngineKind::Mlx,
            SamplingModeClass::Greedy,
            ProvenanceTaint::NONE,
            None,
        )
    }
}

impl ExactnessCertificate {
    /// Issue a formal [`ExactnessCertificate`] from `(engine, sampling_mode, taint, strategy)`.
    ///
    /// Exactness monotonicity rules:
    /// - Clean `Greedy` or `SeededStochastic` or `GrammarConstrained` on a single-lane
    ///   lossless path earns `SeedPathInvariant`.
    /// - Any `NON_DETERMINISTIC_BATCH`, `SPLIT_PREFILL`, `SPECULATIVE_OVERSHOOT`,
    ///   `FALLBACK_PATH`, or `UnseededStochastic` caps exactness at `DistributionExact`.
    /// - `QUANTIZED_DEMOTION` caps clean deterministic paths at `DistributionExact`, and
    ///   combined with `NON_DETERMINISTIC_BATCH` or `SPLIT_PREFILL` or `UnseededStochastic`
    ///   or `Ane` demotes to `Approximate`.
    #[must_use]
    pub fn certify(
        engine: ServingEngineKind,
        sampling_mode: SamplingModeClass,
        taint: ProvenanceTaint,
        speculative_strategy: Option<String>,
    ) -> Self {
        let granted_class = Self::compute_class(engine, sampling_mode, taint);
        let digest = compute_provenance_digest(
            engine,
            sampling_mode,
            granted_class,
            taint,
            speculative_strategy.as_deref(),
        );
        // Non-zero deterministic certificate ID (1..=u32::MAX).
        let cert_id = ((digest as u32) ^ ((digest >> 32) as u32)).max(1);
        Self {
            cert_id,
            granted_class,
            taint,
            engine,
            sampling_mode,
            speculative_strategy,
            partial_emits: 0,
            decode_replayed_tokens: 0,
            speculative_overshoot_tokens: 0,
            provenance_digest: format!("{digest:016x}"),
        }
    }

    fn compute_class(
        engine: ServingEngineKind,
        sampling_mode: SamplingModeClass,
        taint: ProvenanceTaint,
    ) -> ExactnessClass {
        if taint.contains(ProvenanceTaint::QUANTIZED_DEMOTION)
            && (taint.contains(ProvenanceTaint::NON_DETERMINISTIC_BATCH)
                || taint.contains(ProvenanceTaint::SPLIT_PREFILL)
                || sampling_mode == SamplingModeClass::UnseededStochastic
                || matches!(
                    engine,
                    ServingEngineKind::Ane | ServingEngineKind::HybridAneGpu
                ))
        {
            return ExactnessClass::Approximate;
        }
        if matches!(
            engine,
            ServingEngineKind::Ane | ServingEngineKind::HybridAneGpu
        ) && taint.contains(ProvenanceTaint::SPLIT_PREFILL)
        {
            return ExactnessClass::Approximate;
        }
        if taint.is_clean()
            && !matches!(
                engine,
                ServingEngineKind::MlxContinuous
                    | ServingEngineKind::Ane
                    | ServingEngineKind::HybridAneGpu
            )
            && matches!(
                sampling_mode,
                SamplingModeClass::Greedy
                    | SamplingModeClass::SeededStochastic
                    | SamplingModeClass::GrammarConstrained
            )
        {
            return ExactnessClass::SeedPathInvariant;
        }
        ExactnessClass::DistributionExact
    }

    /// Merge additional sticky taint bits and recompute exactness class + digest.
    pub fn add_taint(&mut self, extra: ProvenanceTaint) {
        if extra.is_clean() {
            return;
        }
        self.taint.insert(extra);
        self.granted_class = Self::compute_class(self.engine, self.sampling_mode, self.taint);
        let digest = compute_provenance_digest(
            self.engine,
            self.sampling_mode,
            self.granted_class,
            self.taint,
            self.speculative_strategy.as_deref(),
        );
        self.cert_id = ((digest as u32) ^ ((digest >> 32) as u32)).max(1);
        self.provenance_digest = format!("{digest:016x}");
    }

    /// Fail-closed floor validation (returns `cert_unmatched` on mismatch).
    pub fn verify_floor(&self, floor: ExactnessFloorRequest) -> Result<(), ServeError> {
        if let Some(min) = floor.minimum {
            if self.granted_class < min {
                return Err(ServeError::invalid_with_code(
                    X_PMETAL_MIN_EXACTNESS,
                    "cert_unmatched",
                    format!(
                        "requested minimum exactness `{min}` cannot be satisfied: active path grants `{}` (engine={}, taint={})",
                        self.granted_class,
                        self.engine,
                        self.taint.header_value(),
                    ),
                ));
            }
            if self.granted_class == ExactnessClass::Approximate && !floor.allow_approximate {
                return Err(ServeError::invalid_with_code(
                    X_PMETAL_ALLOW_APPROXIMATE,
                    "cert_unmatched",
                    "approximate exactness requires explicit consent (`x-pmetal-allow-approximate: true`)",
                ));
            }
        }
        Ok(())
    }

    /// Build the compact JSON response metadata object (`pmetal_contract`).
    #[must_use]
    pub fn to_metadata(&self) -> ServingContractMetadata {
        ServingContractMetadata {
            cert_id: self.cert_id,
            exactness: self.granted_class,
            taint_bits: self.taint.bits(),
            taint_flags: self.taint.names(),
            engine: self.engine,
            sampling_mode: self.sampling_mode,
            speculative_strategy: self.speculative_strategy.clone(),
            partial_emits: self.partial_emits,
            decode_replayed_tokens: self.decode_replayed_tokens,
            speculative_overshoot_tokens: self.speculative_overshoot_tokens,
            provenance_digest: self.provenance_digest.clone(),
        }
    }

    /// Deterministic OpenAI `system_fingerprint` encoding exactness class,
    /// engine backend, and 32-bit provenance digest prefix.
    #[must_use]
    pub fn system_fingerprint(&self) -> String {
        let short = self
            .provenance_digest
            .get(..8)
            .unwrap_or(&self.provenance_digest);
        format!(
            "fp_pmetal_{}_{}_{}",
            self.granted_class.as_str(),
            self.engine.as_str(),
            short
        )
    }
}

/// Whether the caller requested the structured `pmetal_contract` JSON object on
/// OpenAI completion responses (via `X-PMetal-Contract: true`,
/// `X-PMetal-Min-Exactness`, body `"pmetal_contract": true` /
/// `"include_contract": true`, or `PMETAL_INCLUDE_CONTRACT=1`).
#[must_use]
pub fn should_include_contract_metadata(
    headers: &HeaderMap,
    other: &serde_json::Map<String, serde_json::Value>,
) -> bool {
    if headers.contains_key(X_PMETAL_MIN_EXACTNESS) {
        return true;
    }
    if let Some(raw) = headers.get(X_PMETAL_CONTRACT).and_then(|v| v.to_str().ok())
        && matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    {
        return true;
    }
    if other
        .get("pmetal_contract")
        .or_else(|| other.get("include_contract"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
    {
        return true;
    }
    std::env::var("PMETAL_INCLUDE_CONTRACT")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// JSON metadata surfaced on serving responses under `pmetal_contract`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ServingContractMetadata {
    pub cert_id: u32,
    pub exactness: ExactnessClass,
    pub taint_bits: u32,
    pub taint_flags: Vec<&'static str>,
    pub engine: ServingEngineKind,
    pub sampling_mode: SamplingModeClass,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speculative_strategy: Option<String>,
    #[serde(skip_serializing_if = "is_zero")]
    pub partial_emits: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub decode_replayed_tokens: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub speculative_overshoot_tokens: usize,
    pub provenance_digest: String,
}

fn is_zero(v: &usize) -> bool {
    *v == 0
}

/// Portable FNV-1a-64 provenance hash update.
fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

fn compute_provenance_digest(
    engine: ServingEngineKind,
    sampling_mode: SamplingModeClass,
    granted: ExactnessClass,
    taint: ProvenanceTaint,
    strategy: Option<&str>,
) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h = fnv1a64_update(OFFSET, b"pmetal-contract-v1\0");
    h = fnv1a64_update(h, engine.as_str().as_bytes());
    h = fnv1a64_update(h, b"|");
    h = fnv1a64_update(h, sampling_mode.as_str().as_bytes());
    h = fnv1a64_update(h, b"|");
    h = fnv1a64_update(h, &[granted.rank()]);
    h = fnv1a64_update(h, &taint.bits().to_le_bytes());
    if let Some(s) = strategy {
        h = fnv1a64_update(h, b"|");
        h = fnv1a64_update(h, s.as_bytes());
    }
    h
}

/// Attach `X-PMetal-Exactness`, `X-PMetal-Taint`, and `X-PMetal-Engine` HTTP
/// headers to `response`.
pub fn attach_contract_headers(response: &mut Response, cert: &ExactnessCertificate) {
    let headers = response.headers_mut();
    headers.insert(
        HeaderName::from_static(X_PMETAL_EXACTNESS),
        HeaderValue::from_static(cert.granted_class.as_str()),
    );
    if let Ok(val) = HeaderValue::from_str(&cert.taint.header_value()) {
        headers.insert(HeaderName::from_static(X_PMETAL_TAINT), val);
    }
    headers.insert(
        HeaderName::from_static(X_PMETAL_ENGINE),
        HeaderValue::from_static(cert.engine.as_str()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::IntoResponse;

    #[test]
    fn exactness_ordering_and_sticky_taint_demotion() {
        assert!(ExactnessClass::Approximate < ExactnessClass::DistributionExact);
        assert!(ExactnessClass::DistributionExact < ExactnessClass::SeedPathInvariant);

        // Clean single-lane greedy earns SeedPathInvariant.
        let mut cert = ExactnessCertificate::certify(
            ServingEngineKind::DirectMetal,
            SamplingModeClass::Greedy,
            ProvenanceTaint::NONE,
            None,
        );
        assert_eq!(cert.granted_class, ExactnessClass::SeedPathInvariant);
        assert!(cert.taint.is_clean());
        assert_eq!(cert.taint.header_value(), "none");
        assert!(cert.cert_id > 0);

        // Adding QUANTIZED_DEMOTION demotes SeedPathInvariant -> DistributionExact.
        cert.add_taint(ProvenanceTaint::QUANTIZED_DEMOTION);
        assert_eq!(cert.granted_class, ExactnessClass::DistributionExact);
        assert!(cert.taint.contains(ProvenanceTaint::QUANTIZED_DEMOTION));

        // Adding NON_DETERMINISTIC_BATCH alongside QUANTIZED_DEMOTION demotes to Approximate.
        cert.add_taint(ProvenanceTaint::NON_DETERMINISTIC_BATCH);
        assert_eq!(cert.granted_class, ExactnessClass::Approximate);
        assert_eq!(
            cert.taint.header_value(),
            "quantized_demotion,non_deterministic_batch"
        );
    }

    #[test]
    fn floor_check_fails_closed_when_unmatched() {
        let cert = ExactnessCertificate::certify(
            ServingEngineKind::MlxContinuous,
            SamplingModeClass::Greedy,
            ProvenanceTaint::NON_DETERMINISTIC_BATCH,
            None,
        );
        assert_eq!(cert.granted_class, ExactnessClass::DistributionExact);

        let mut headers = HeaderMap::new();
        headers.insert(
            X_PMETAL_MIN_EXACTNESS,
            HeaderValue::from_static("seed_path_invariant"),
        );
        let floor = ExactnessFloorRequest::from_headers(&headers).unwrap();
        let err = cert.verify_floor(floor).unwrap_err();
        assert_eq!(err.describe().code.as_deref(), Some("cert_unmatched"));

        headers.insert(
            X_PMETAL_MIN_EXACTNESS,
            HeaderValue::from_static("distribution_exact"),
        );
        let floor_ok = ExactnessFloorRequest::from_headers(&headers).unwrap();
        assert!(cert.verify_floor(floor_ok).is_ok());
    }

    #[test]
    fn attach_contract_headers_populates_all_three_pmetal_headers() {
        let cert = ExactnessCertificate::certify(
            ServingEngineKind::DirectMetal,
            SamplingModeClass::Greedy,
            ProvenanceTaint::SPECULATIVE_OVERSHOOT,
            Some("dflash".to_string()),
        );
        let mut resp = "ok".into_response();
        attach_contract_headers(&mut resp, &cert);
        assert_eq!(
            resp.headers().get(X_PMETAL_EXACTNESS).unwrap(),
            "distribution_exact"
        );
        assert_eq!(
            resp.headers().get(X_PMETAL_TAINT).unwrap(),
            "speculative_overshoot"
        );
        assert_eq!(resp.headers().get(X_PMETAL_ENGINE).unwrap(), "direct-metal");
        assert!(
            cert.system_fingerprint()
                .starts_with("fp_pmetal_distribution_exact_direct-metal_")
        );

        let empty_map = serde_json::Map::new();
        let mut h = HeaderMap::new();
        assert!(!should_include_contract_metadata(&h, &empty_map));
        h.insert(X_PMETAL_CONTRACT, HeaderValue::from_static("true"));
        assert!(should_include_contract_metadata(&h, &empty_map));

        let mut h2 = HeaderMap::new();
        h2.insert(
            X_PMETAL_MIN_EXACTNESS,
            HeaderValue::from_static("distribution_exact"),
        );
        assert!(should_include_contract_metadata(&h2, &empty_map));

        let mut map_opt_in = serde_json::Map::new();
        map_opt_in.insert("pmetal_contract".into(), serde_json::Value::Bool(true));
        assert!(should_include_contract_metadata(
            &HeaderMap::new(),
            &map_opt_in
        ));
    }
}
