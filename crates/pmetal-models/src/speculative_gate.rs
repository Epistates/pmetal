//! Adaptive cost/value speculative gate and confidence-binned trimming, plus
//! re-exports for [`AdaptiveDraftVocab`].

#[path = "draft_vocab.rs"]
mod draft_vocab;
pub use draft_vocab::{
    AdaptiveDraftVocab, DEFAULT_DRAFT_VOCAB_TOP_N, DRAFT_VOCAB_HALVING_INTERVAL, DraftVocabError,
};

/// Maximum draft positions tracked by [`AdaptiveSpecGate`].
pub const SPEC_MAX_DRAFTS: usize = 8;
/// Default probe cadence (in picks) to explore one draft deeper than the optimum.
pub const SPEC_PROBE: u64 = 16;
/// Faster probe cadence while the deeper verify row count has fewer than 3 samples.
pub const SPEC_PROBE_NEW: u64 = 4;
/// Maximum consecutive multi-row forwards before forcing a plain 1-row step to refresh `T(1)`.
pub const SPEC_REFRESH: u64 = 64;
/// Prior marginal cost per extra verify row (relative to a 1-row decode step).
pub const SPEC_RHO0: f64 = 0.5;
/// EMA memory (in verifies) for per-position acceptance probabilities.
pub const SPEC_ACC_W: f64 = 16.0;
/// EMA memory (in forwards) for forward timing and `rho`.
pub const SPEC_T_W: f64 = 8.0;
/// Number of confidence calibration bins spanning `[0.0, 1.0]`.
pub const SPEC_PBINS: usize = 10;
/// EMA memory (in judged drafts) for each confidence bin.
pub const SPEC_P_W: f64 = 64.0;

/// Draft proposal source tracked independently by [`AdaptiveSpecGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum SpecSource {
    /// Model's MTP / DFlash / DSpark draft head.
    Mtp = 0,
    /// Context prompt-lookup n-gram drafter.
    Lookup = 1,
}

impl SpecSource {
    const COUNT: usize = 2;

    #[inline]
    const fn idx(self) -> usize {
        self as usize
    }
}

#[inline]
fn ema_update(x: &mut f64, w: &mut f64, value: f64, memory: f64) {
    if *w < memory {
        *w += 1.0;
    }
    *x += (value - *x) / *w;
}

/// Map a draft confidence estimate `p` in `[0, 1]` to bin `0..SPEC_PBINS`.
/// NaN and negative values clamp to `0`; values `>= 1.0` clamp to `SPEC_PBINS - 1`.
#[inline]
pub fn confidence_bin(p: f32) -> usize {
    if p.is_nan() || p < 0.0 {
        return 0;
    }
    let b = (p * SPEC_PBINS as f32) as usize;
    b.min(SPEC_PBINS - 1)
}

/// Cost/value adaptive speculative gate.
#[derive(Debug, Clone)]
pub struct AdaptiveSpecGate {
    acc: [[f64; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
    acc_w: [[f64; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
    t: [f64; SPEC_MAX_DRAFTS + 2],
    t_w: [f64; SPEC_MAX_DRAFTS + 2],
    rho: f64,
    rho_w: f64,
    d: [f64; SpecSource::COUNT],
    d_w: [f64; SpecSource::COUNT],
    picks: [u64; SpecSource::COUNT],
    since_plain: u64,
    enabled: bool,
    pb: [[f64; SPEC_PBINS]; SpecSource::COUNT],
    pb_w: [[f64; SPEC_PBINS]; SpecSource::COUNT],
    prop: [[u64; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
    hit: [[u64; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
    verifies: [u64; SpecSource::COUNT],
    probes: [u64; SpecSource::COUNT],
    declined: [u64; SpecSource::COUNT],
}

impl Default for AdaptiveSpecGate {
    fn default() -> Self {
        Self::new(true)
    }
}

impl AdaptiveSpecGate {
    /// Create a gate (`enabled = false` drafts every proposal in full).
    pub fn new(enabled: bool) -> Self {
        let mut acc = [[0.5; SPEC_MAX_DRAFTS]; SpecSource::COUNT];
        for (j, slot) in acc[SpecSource::Mtp.idx()].iter_mut().enumerate() {
            *slot = match j {
                0 => 0.8,
                1 => 0.6,
                _ => 0.5,
            };
        }
        let mut pb = [[0.0; SPEC_PBINS]; SpecSource::COUNT];
        for row in &mut pb {
            for (b, slot) in row.iter_mut().enumerate() {
                *slot = (b as f64 + 0.5) / SPEC_PBINS as f64;
            }
        }
        Self {
            acc,
            acc_w: [[2.0; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
            t: [0.0; SPEC_MAX_DRAFTS + 2],
            t_w: [0.0; SPEC_MAX_DRAFTS + 2],
            rho: SPEC_RHO0,
            rho_w: 1.0,
            d: [0.0; SpecSource::COUNT],
            d_w: [0.0; SpecSource::COUNT],
            picks: [0; SpecSource::COUNT],
            since_plain: 0,
            enabled,
            pb,
            pb_w: [[2.0; SPEC_PBINS]; SpecSource::COUNT],
            prop: [[0; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
            hit: [[0; SPEC_MAX_DRAFTS]; SpecSource::COUNT],
            verifies: [0; SpecSource::COUNT],
            probes: [0; SpecSource::COUNT],
            declined: [0; SpecSource::COUNT],
        }
    }

    /// Whether adaptive gating is active.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Number of consecutive multi-row forwards since the last plain step.
    pub fn since_plain(&self) -> u64 {
        self.since_plain
    }

    /// Current fitted marginal cost per extra verify row.
    pub fn rho(&self) -> f64 {
        self.rho
    }

    /// Total probe picks triggered for `source`.
    pub fn probes(&self, source: SpecSource) -> u64 {
        self.probes[source.idx()]
    }

    /// Total proposals declined (`0` drafts) for `source`.
    pub fn declined(&self, source: SpecSource) -> u64 {
        self.declined[source.idx()]
    }

    /// Total settled verifies observed for `source`.
    pub fn verifies(&self, source: SpecSource) -> u64 {
        self.verifies[source.idx()]
    }

    /// Carry forward measured timing and confidence calibration from a previous
    /// request (capped at weight `max_weight` so the new request adapts quickly).
    pub fn carry_from(&mut self, from: &Self, max_weight: f64) {
        if !self.enabled || !from.enabled || max_weight.is_nan() || max_weight <= 0.0 {
            return;
        }
        for n in 0..(SPEC_MAX_DRAFTS + 2) {
            if from.t_w[n] > 0.0 && from.t[n] > 0.0 {
                self.t[n] = from.t[n];
                self.t_w[n] = from.t_w[n].min(max_weight);
            }
        }
        if from.rho_w > 1.0 {
            self.rho = from.rho;
            self.rho_w = from.rho_w.min(max_weight);
        }
        for src in 0..SpecSource::COUNT {
            if from.d_w[src] > 0.0 {
                self.d[src] = from.d[src];
                self.d_w[src] = from.d_w[src].min(max_weight);
            }
            for b in 0..SPEC_PBINS {
                if from.pb_w[src][b] > 2.0 {
                    self.pb[src][b] = from.pb[src][b];
                    self.pb_w[src][b] = from.pb_w[src][b].min(4.0 * max_weight);
                }
            }
        }
    }

    /// Record the wall time (in seconds) of a forward pass over `rows` rows.
    pub fn record_forward(&mut self, rows: usize, seconds: f64) {
        if !(1..=SPEC_MAX_DRAFTS + 1).contains(&rows) || !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        ema_update(&mut self.t[rows], &mut self.t_w[rows], seconds, SPEC_T_W);
        if rows == 1 {
            self.since_plain = 0;
            return;
        }
        self.since_plain = self.since_plain.saturating_add(1);
        if self.t_w[1] > 0.0 && self.t[1] > 0.0 {
            let r = ((seconds / self.t[1] - 1.0) / (rows - 1) as f64).clamp(0.0, 4.0);
            ema_update(&mut self.rho, &mut self.rho_w, r, SPEC_T_W);
        }
    }

    /// Record extra per-draft generation latency (seconds) past the first draft.
    pub fn record_draft_cost(&mut self, source: SpecSource, seconds: f64) {
        if !(seconds >= 0.0 && seconds.is_finite()) {
            return;
        }
        let s = source.idx();
        ema_update(&mut self.d[s], &mut self.d_w[s], seconds, SPEC_T_W);
    }

    /// Record verify results: `accepted` drafts stood out of `judged` evaluated.
    pub fn record_result(&mut self, source: SpecSource, judged: usize, accepted: usize) {
        if judged == 0 {
            return;
        }
        let s = source.idx();
        let judged = judged.min(SPEC_MAX_DRAFTS);
        let accepted = accepted.min(judged);
        self.verifies[s] = self.verifies[s].saturating_add(1);
        for j in 0..judged {
            self.prop[s][j] = self.prop[s][j].saturating_add(1);
            let target = if j < accepted {
                self.hit[s][j] = self.hit[s][j].saturating_add(1);
                1.0
            } else {
                0.0
            };
            ema_update(
                &mut self.acc[s][j],
                &mut self.acc_w[s][j],
                target,
                SPEC_ACC_W,
            );
        }
    }

    /// Record verify results together with the per-draft confidence estimates `p_j`.
    pub fn record_result_with_confidence(
        &mut self,
        source: SpecSource,
        judged: usize,
        accepted: usize,
        confidences: &[f32],
    ) {
        self.record_result(source, judged, accepted);
        if judged == 0 || confidences.is_empty() {
            return;
        }
        let s = source.idx();
        let limit = judged.min(SPEC_MAX_DRAFTS).min(confidences.len());
        let accepted = accepted.min(limit);
        for (j, &conf) in confidences.iter().enumerate().take(limit) {
            let b = confidence_bin(conf);
            let target = if j < accepted { 1.0 } else { 0.0 };
            ema_update(&mut self.pb[s][b], &mut self.pb_w[s][b], target, SPEC_P_W);
        }
    }

    /// Estimated cost of a forward with `rows` rows in units of `T(1)`.
    pub fn rows_cost(&self, rows: usize) -> f64 {
        if rows <= 1 {
            return 1.0;
        }
        if rows <= SPEC_MAX_DRAFTS + 1
            && self.t_w[rows] > 0.0
            && self.t_w[1] > 0.0
            && self.t[1] > 0.0
        {
            return self.t[rows] / self.t[1];
        }
        1.0 + (rows - 1) as f64 * self.rho
    }

    /// Calibrated acceptance rate learned for confidence `p` on `source`.
    pub fn confidence_rate(&self, source: SpecSource, p: f32) -> f64 {
        self.pb[source.idx()][confidence_bin(p)]
    }

    /// Expected value `(E(k) / cost(k), E(k))` for proposing `k` drafts.
    pub fn value(&self, source: SpecSource, k: usize) -> (f64, f64) {
        let s = source.idx();
        let mut expected = 1.0;
        let mut surv = 1.0;
        for &acc in self.acc[s].iter().take(k.min(SPEC_MAX_DRAFTS)) {
            surv *= acc;
            expected += surv;
        }
        let mut cost = self.rows_cost(k + 1);
        if k > 1 && self.d_w[s] > 0.0 && self.t_w[1] > 0.0 && self.t[1] > 0.0 {
            cost += (k - 1) as f64 * self.d[s] / self.t[1];
        }
        let val = if k > 0 && cost > 0.0 {
            expected / cost
        } else {
            1.0
        };
        (val, expected)
    }

    fn value_with_rates(&self, k: usize, rates: &[f64]) -> f64 {
        if k == 0 {
            return 1.0;
        }
        let mut expected = 1.0;
        let mut surv = 1.0;
        for &r in rates.iter().take(k.min(SPEC_MAX_DRAFTS)) {
            surv *= r;
            expected += surv;
        }
        let cost = self.rows_cost(k + 1);
        if cost > 0.0 { expected / cost } else { 1.0 }
    }

    /// Pick draft depth `0..=min(proposed, SPEC_MAX_DRAFTS)` maximizing
    /// `E(k) / cost(k)` (returning `0` when no depth beats `1.0`).
    pub fn pick_depth(&mut self, source: SpecSource, proposed: usize) -> (usize, f64) {
        if proposed == 0 {
            return (0, 1.0);
        }
        let max_k = proposed.min(SPEC_MAX_DRAFTS);
        let s = source.idx();
        if !self.enabled {
            return (max_k, self.value(source, max_k).0);
        }
        if self.since_plain >= SPEC_REFRESH {
            self.declined[s] = self.declined[s].saturating_add(1);
            return (0, 1.0);
        }
        let mut best_k = 0usize;
        let mut best_v = 1.0f64;
        for k in 1..=max_k {
            let v = self.value(source, k).0;
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        let every = if best_k < max_k && self.t_w[best_k + 2] < 3.0 {
            SPEC_PROBE_NEW
        } else {
            SPEC_PROBE
        };
        self.picks[s] = self.picks[s].saturating_add(1);
        if self.picks[s].is_multiple_of(every) && best_k < max_k {
            best_k += 1;
            best_v = self.value(source, best_k).0;
            self.probes[s] = self.probes[s].saturating_add(1);
        }
        if best_k == 0 {
            self.declined[s] = self.declined[s].saturating_add(1);
        }
        (best_k, best_v)
    }

    /// Pick verify depth for already-generated drafts using 10-bin calibrated
    /// confidence estimates (excludes draft generation latency `d`).
    pub fn pick_depth_with_confidence(
        &mut self,
        source: SpecSource,
        max_k: usize,
        confidences: &[f32],
    ) -> (usize, f64) {
        if max_k == 0 {
            return (0, 1.0);
        }
        let max_k = max_k.min(SPEC_MAX_DRAFTS).min(confidences.len());
        if max_k == 0 {
            return (0, 1.0);
        }
        let s = source.idx();
        if !self.enabled {
            return (max_k, 1.0);
        }
        if self.since_plain >= SPEC_REFRESH {
            self.declined[s] = self.declined[s].saturating_add(1);
            return (0, 1.0);
        }
        let mut rates = [0.0f64; SPEC_MAX_DRAFTS];
        for (j, &p) in confidences.iter().enumerate().take(max_k) {
            rates[j] = self.confidence_rate(source, p);
        }
        let mut best_k = 0usize;
        let mut best_v = 1.0f64;
        for k in 1..=max_k {
            let v = self.value_with_rates(k, &rates[..max_k]);
            if v > best_v {
                best_v = v;
                best_k = k;
            }
        }
        let every = if best_k < max_k && self.t_w[best_k + 2] < 3.0 {
            SPEC_PROBE_NEW
        } else {
            SPEC_PROBE
        };
        self.picks[s] = self.picks[s].saturating_add(1);
        if self.picks[s].is_multiple_of(every) && best_k < max_k {
            best_k += 1;
            best_v = self.value_with_rates(best_k, &rates[..max_k]);
            self.probes[s] = self.probes[s].saturating_add(1);
        }
        if best_k == 0 {
            self.declined[s] = self.declined[s].saturating_add(1);
        }
        (best_k, best_v)
    }

    /// Return whether generating draft `n + 1` past `confidences[..n]` could
    /// improve value above both a plain step (`1.0`) and `n` drafts, using the
    /// highest calibrated bin rate for the hypothetical next draft.
    pub fn should_draft_deeper_with_confidence(
        &self,
        source: SpecSource,
        confidences: &[f32],
    ) -> bool {
        if !self.enabled || confidences.is_empty() {
            return true;
        }
        let n = confidences.len();
        if n >= SPEC_MAX_DRAFTS {
            return false;
        }
        let s = source.idx();
        let mut rates = [0.0f64; SPEC_MAX_DRAFTS];
        for (j, &p) in confidences.iter().enumerate() {
            if p < 0.0 {
                return true;
            }
            rates[j] = self.confidence_rate(source, p);
        }
        let vn = self.value_with_rates(n, &rates[..n]);
        for k in 1..n {
            if self.value_with_rates(k, &rates[..n]) > vn {
                return false;
            }
        }
        rates[n] = self.pb[s].iter().copied().fold(0.0f64, f64::max);
        let v_next = self.value_with_rates(n + 1, &rates[..=n]);
        v_next > 1.0 && v_next > vn
    }

    /// Human-readable gate summary.
    pub fn describe(&self, source: SpecSource) -> String {
        let s = source.idx();
        let t1_ms = if self.t_w[1] > 0.0 {
            1e3 * self.t[1]
        } else {
            0.0
        };
        let mut out = format!("T(1) {t1_ms:.1} ms, rows");
        for n in 2..=(SPEC_MAX_DRAFTS + 1) {
            if self.t_w[n] > 0.0 {
                out.push_str(&format!(" {n}:{:.2}", self.rows_cost(n)));
            }
        }
        out.push_str(&format!(", rho {:.2}", self.rho));
        if self.d_w[s] > 0.0 {
            out.push_str(&format!(", {:.1} ms per extra draft", 1e3 * self.d[s]));
        }
        out.push_str(", acceptance by position");
        let mut positions = 5;
        for (j, &prop) in self.prop[s].iter().enumerate().skip(5) {
            if prop > 0 {
                positions = j + 1;
            }
        }
        for &acc in self.acc[s].iter().take(positions) {
            out.push_str(&format!(" {acc:.2}"));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_spec_gate_value_probe_refresh_and_carry() {
        let mut gate = AdaptiveSpecGate::new(true);
        gate.record_forward(1, 0.010);
        gate.record_forward(2, 0.012);
        gate.record_forward(3, 0.015);
        assert!(gate.rho() >= 0.0 && gate.rho() <= 4.0);

        let (k0, v0) = gate.pick_depth(SpecSource::Mtp, 3);
        assert!(k0 >= 1 && v0 > 1.0);

        for _ in 0..24 {
            gate.record_result(SpecSource::Lookup, 4, 0);
        }
        let mut saw_zero = false;
        let mut saw_probe = false;
        for _ in 0..SPEC_PROBE {
            let (k, _) = gate.pick_depth(SpecSource::Lookup, 4);
            if k == 0 {
                saw_zero = true;
            } else {
                saw_probe = true;
            }
        }
        assert!(saw_zero && saw_probe);
        assert!(gate.probes(SpecSource::Lookup) >= 1);
        assert!(gate.declined(SpecSource::Lookup) >= 1);

        for _ in 0..SPEC_REFRESH {
            gate.record_forward(2, 0.012);
        }
        assert_eq!(gate.pick_depth(SpecSource::Mtp, 3), (0, 1.0));
        gate.record_forward(1, 0.010);
        assert!(gate.pick_depth(SpecSource::Mtp, 3).0 >= 1);

        let mut next = AdaptiveSpecGate::new(true);
        next.carry_from(&gate, 2.0);
        assert!(next.rows_cost(2) > 1.0);
        assert!(next.describe(SpecSource::Mtp).contains("T(1) 10.0 ms"));
    }

    #[test]
    fn confidence_bins_trim_and_stop_deeper_drafts() {
        let mut gate = AdaptiveSpecGate::new(true);
        gate.record_forward(1, 0.010);
        gate.record_forward(2, 0.013);
        gate.record_forward(3, 0.018);
        gate.record_forward(4, 0.025);

        for _ in 0..30 {
            gate.record_result_with_confidence(SpecSource::Mtp, 1, 0, &[0.12]);
            gate.record_result_with_confidence(SpecSource::Mtp, 1, 1, &[0.95]);
        }
        assert!(gate.confidence_rate(SpecSource::Mtp, 0.12) < 0.15);
        assert!(gate.confidence_rate(SpecSource::Mtp, 0.95) > 0.90);

        let (depth_sure, _) =
            gate.pick_depth_with_confidence(SpecSource::Mtp, 3, &[0.95, 0.95, 0.95]);
        let (depth_doubt, _) =
            gate.pick_depth_with_confidence(SpecSource::Mtp, 3, &[0.12, 0.12, 0.12]);
        assert!(depth_sure > depth_doubt);
        assert!(gate.should_draft_deeper_with_confidence(SpecSource::Mtp, &[0.95]));
        assert!(!gate.should_draft_deeper_with_confidence(SpecSource::Mtp, &[0.95, 0.12]));
    }
}
