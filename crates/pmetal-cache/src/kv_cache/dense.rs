//! One layer of the dense KV cache: keys and values `[B, heads, T, dim]` kept
//! in the model's dtype, in a buffer written in place.
//!
//! # Layout
//!
//! A buffer holds `filled` tokens in its first slots and has room for more.
//! A layer that attends to everything (no [`Window`]) keeps every token. A
//! windowed layer keeps its first `sinks` tokens (the attention sinks) and
//! the newest ones, and drops what is between once the buffer is full:
//!
//! ```text
//! slots  [ sinks | oldest kept ........ newest | free ............ ]
//! tokens [ 0..K  | K+evicted ........... seen  |                   ]
//! ```
//!
//! # What a fetch returns
//!
//! A query at absolute position `p` attends to the sinks and to the
//! `recent` tokens ending at `p` (itself included); a [`Window`] of `size`
//! `W` and `sinks` `K` has `recent = W - K`. A call that adds `s` tokens
//! therefore needs the sinks, the `recent - 1` tokens before its first new
//! token and the new ones, and returns exactly those (everything it holds
//! when that is fewer). A single token (`s = 1`) gets `W` keys and every one
//! of them is visible to it. A longer chunk gets keys its earlier queries may
//! not see: the cache cannot know the mask the model wants, so
//! [`DenseLayer::window_mask`] gives the exact one.
//!
//! # Cost
//!
//! A token is one in-place `slice_set` into the buffer. A full buffer grows
//! by doubling, so appending costs `O(1)` amortised. A windowed buffer is
//! compacted (the sinks and the newest `recent - 1` tokens copied to a fresh
//! buffer) once per [`WINDOW_SLACK`] tokens, so a long generation holds
//! `window + slack` slots however long it runs and copies `window / slack`
//! rows per token.

use pmetal_runtime::compat::{Array, Exception, ops};

use super::CacheMode;

/// Tokens a windowed buffer holds beyond what its next call needs, so it is
/// compacted once per this many tokens instead of at every one.
pub(super) const WINDOW_SLACK: usize = 256;

/// A dense buffer grows to a multiple of this many tokens.
const GROWTH_CHUNK: usize = 256;

/// Private tails in two-segment shared-prefix mode grow in smaller steps so
/// high-concurrency serving allocates only a few MB per user instead of large
/// prefix-sized slabs.
const TAIL_GROWTH_CHUNK: usize = 64;

/// Which tokens a windowed layer keeps; see the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Window {
    /// The first tokens, always kept.
    pub sinks: usize,
    /// The newest tokens kept, a query's own included. At least 1.
    pub recent: usize,
}

impl Window {
    /// The window of a cache mode, `None` for modes that keep everything.
    pub(super) fn of(mode: CacheMode) -> Option<Self> {
        match mode {
            CacheMode::SlidingWindow { window_size } => Some(Self {
                sinks: 0,
                recent: window_size.max(1),
            }),
            CacheMode::Rotating { max_size, keep } => {
                let size = max_size.max(1);
                let sinks = keep.min(size - 1);
                Some(Self {
                    sinks,
                    recent: size - sinks,
                })
            }
            _ => None,
        }
    }

    /// Tokens a single-token step attends to: the sinks and the recent ones.
    pub(super) fn size(self) -> usize {
        self.sinks + self.recent
    }
}

/// Non-copying view of a two-segment dense layer after appending new K/V to
/// the private tail.
#[derive(Debug)]
pub(super) struct DenseTwoSegmentView {
    pub prefix_k: Array,
    pub prefix_v: Array,
    pub prefix_len: usize,
    pub tail_k: Array,
    pub tail_v: Array,
    pub tail_len: usize,
}

/// One layer's keys and values.
#[derive(Debug, Clone, Default)]
pub(super) struct DenseLayer {
    /// Immutable shared-prefix keys `[Bp, heads, prefix_cap, key_dim]` when frozen.
    prefix_keys: Option<Array>,
    /// Immutable shared-prefix values `[Bp, heads, prefix_cap, value_dim]`.
    prefix_values: Option<Array>,
    /// Valid leading tokens held in `prefix_keys` / `prefix_values`.
    prefix_len: usize,
    /// Private mutable keys `[B, heads, capacity, key_dim]` (whole buffer in
    /// contiguous mode, or post-prefix tail when `prefix_len > 0`).
    keys: Option<Array>,
    /// Private mutable values `[B, heads, capacity, value_dim]`.
    values: Option<Array>,
    /// Private tail slots written, from 0.
    filled: usize,
    /// Total tokens this layer has been given (`prefix_len + filled` in
    /// non-windowed mode).
    seen: usize,
    /// Tokens dropped from between the sinks and the newest.
    evicted: usize,
}

impl DenseLayer {
    pub(super) fn seen(&self) -> usize {
        self.seen
    }

    pub(super) fn is_empty(&self) -> bool {
        self.seen == 0
    }

    pub(super) fn has_shared_prefix(&self) -> bool {
        self.prefix_len > 0 && self.prefix_keys.is_some() && self.prefix_values.is_some()
    }

    pub(super) fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    pub(super) fn prefix_slices(&self) -> Option<(Array, Array, usize)> {
        if self.prefix_len == 0 {
            return None;
        }
        let pk = self.prefix_keys.as_ref()?;
        let pv = self.prefix_values.as_ref()?;
        let plen = self.prefix_len as i32;
        Some((
            pk.slice(&[0, 0, 0, 0], &[pk.dim(0), pk.dim(1), plen, pk.dim(3)]),
            pv.slice(&[0, 0, 0, 0], &[pv.dim(0), pv.dim(1), plen, pv.dim(3)]),
            self.prefix_len,
        ))
    }

    pub(super) fn tail_slices(&self) -> Option<(Array, Array, usize)> {
        if self.filled == 0 {
            return None;
        }
        let k = self.keys.as_ref()?;
        let v = self.values.as_ref()?;
        let flen = self.filled as i32;
        Some((
            k.slice(&[0, 0, 0, 0], &[k.dim(0), k.dim(1), flen, k.dim(3)]),
            v.slice(&[0, 0, 0, 0], &[v.dim(0), v.dim(1), flen, v.dim(3)]),
            self.filled,
        ))
    }

    /// Bytes occupied by private mutable buffers (excluding immutable shared prefix).
    pub(super) fn private_nbytes(&self) -> usize {
        self.keys.as_ref().map_or(0, Array::nbytes) + self.values.as_ref().map_or(0, Array::nbytes)
    }

    /// Bytes the buffers occupy (both shared prefix and private tail).
    pub(super) fn nbytes(&self) -> usize {
        let prefix_bytes = self.prefix_keys.as_ref().map_or(0, Array::nbytes)
            + self.prefix_values.as_ref().map_or(0, Array::nbytes);
        prefix_bytes + self.private_nbytes()
    }

    /// Materialize underlying arrays individually without concatenating prefix and tail.
    pub(super) fn eval_arrays(&self) {
        if let Some(pk) = &self.prefix_keys {
            pk.eval();
        }
        if let Some(pv) = &self.prefix_values {
            pv.eval();
        }
        if let Some(k) = &self.keys {
            k.eval();
        }
        if let Some(v) = &self.values {
            v.eval();
        }
    }

    /// Freeze active contiguous buffers into the immutable shared-prefix segment.
    ///
    /// If this layer already holds a frozen shared prefix (`prefix_len > 0`), it
    /// is left untouched so multi-turn prefix saves never re-copy the prefix.
    pub(super) fn freeze_as_shared_prefix(&mut self, window: Option<Window>) {
        if window.is_some() || self.prefix_len > 0 || self.filled == 0 {
            return;
        }
        let (Some(k), Some(v)) = (self.keys.take(), self.values.take()) else {
            return;
        };
        let flen = self.filled as i32;
        self.prefix_keys = Some(k.slice(&[0, 0, 0, 0], &[k.dim(0), k.dim(1), flen, k.dim(3)]));
        self.prefix_values = Some(v.slice(&[0, 0, 0, 0], &[v.dim(0), v.dim(1), flen, v.dim(3)]));
        self.prefix_len = self.filled;
        self.filled = 0;
    }

    /// Tokens held that a single-token step could still attend to.
    pub(super) fn retained(&self, window: Option<Window>) -> usize {
        match window {
            Some(w) => self.filled.min(w.size()),
            None => self.prefix_len + self.filled,
        }
    }

    /// Append `new_keys` `[B, heads, s, key_dim]` and `new_values` strictly into
    /// the private mutable tail without touching `prefix_keys` / `prefix_values`.
    pub(super) fn append_two_segment(
        &mut self,
        new_keys: &Array,
        new_values: &Array,
        max_seq_len: usize,
    ) -> Result<DenseTwoSegmentView, Exception> {
        if new_keys.ndim() != 4 || new_values.ndim() != 4 {
            return Err(Exception::custom(format!(
                "KV cache: expected [B, heads, seq, dim] keys and values, got {} and {} dimensions",
                new_keys.ndim(),
                new_values.ndim()
            )));
        }
        let s = new_keys.dim(2) as usize;
        if new_values.dim(2) as usize != s
            || new_keys.dim(0) != new_values.dim(0)
            || new_keys.dim(1) != new_values.dim(1)
        {
            return Err(Exception::custom(format!(
                "KV cache: keys {:?} and values {:?} disagree on batch, heads or length",
                new_keys.shape(),
                new_values.shape()
            )));
        }
        let (Some(pk), Some(pv)) = (&self.prefix_keys, &self.prefix_values) else {
            return Err(Exception::custom(
                "KV cache: append_two_segment called without frozen shared prefix",
            ));
        };
        if (pk.dim(0) != 1 && pk.dim(0) != new_keys.dim(0))
            || pk.dim(1) != new_keys.dim(1)
            || pk.dim(3) != new_keys.dim(3)
            || pv.dim(3) != new_values.dim(3)
        {
            return Err(Exception::custom(format!(
                "KV cache shared prefix {:?} / {:?} incompatible with append {:?} / {:?}",
                pk.shape(),
                pv.shape(),
                new_keys.shape(),
                new_values.shape()
            )));
        }
        if let Some(held) = &self.keys {
            let want = (held.dim(0), held.dim(1), held.dim(3));
            let got = (new_keys.dim(0), new_keys.dim(1), new_keys.dim(3));
            if want != got || self.values.as_ref().map(|v| v.dim(3)) != Some(new_values.dim(3)) {
                return Err(Exception::custom(format!(
                    "KV cache private tail holds [{}, {}, *, {}] keys; cannot append {:?}",
                    want.0,
                    want.1,
                    want.2,
                    new_keys.shape()
                )));
            }
        }
        if self.seen + s > max_seq_len {
            return Err(Exception::custom(format!(
                "KV cache exceeded max_seq_len: {} > {}",
                self.seen + s,
                max_seq_len
            )));
        }

        let tail_max = max_seq_len
            .saturating_sub(self.prefix_len)
            .max(self.filled + s);
        let capacity = self.keys.as_ref().map_or(0, |k| k.dim(2) as usize);
        if self.keys.is_none() || self.filled + s > capacity {
            let (b, h) = (new_keys.dim(0), new_keys.dim(1));
            let (kd, vd) = (new_keys.dim(3), new_values.dim(3));
            let (kdt, vdt) = (pk.dtype_raw(), pv.dtype_raw());
            let (old_keys, old_values) = (self.keys.take(), self.values.take());
            let needed = self.filled + s;
            let target = needed
                .div_ceil(TAIL_GROWTH_CHUNK)
                .max(1)
                .saturating_mul(TAIL_GROWTH_CHUNK)
                .max(capacity.saturating_mul(2))
                .min(tail_max);
            self.keys = Some(grown(old_keys, [b, h, kd], kdt, self.filled, target));
            self.values = Some(grown(old_values, [b, h, vd], vdt, self.filled, target));
        }

        let (Some(key_buf), Some(value_buf)) = (self.keys.take(), self.values.take()) else {
            unreachable!("tail buffers allocated");
        };
        let (b, h) = (new_keys.dim(0), new_keys.dim(1));
        let (kd, vd) = (new_keys.dim(3), new_values.dim(3));
        let (start, stop) = (self.filled as i32, (self.filled + s) as i32);
        let new_keys = as_dtype_of(new_keys, &key_buf);
        let new_values = as_dtype_of(new_values, &value_buf);
        self.keys = Some(key_buf.slice_set(&new_keys, &[0, 0, start, 0], &[b, h, stop, kd]));
        self.values = Some(value_buf.slice_set(&new_values, &[0, 0, start, 0], &[b, h, stop, vd]));
        self.filled += s;
        self.seen += s;

        let (prefix_k, prefix_v, prefix_len) = self.prefix_slices().expect("frozen prefix");
        let (tail_k, tail_v, tail_len) = self.tail_slices().expect("written tail");
        Ok(DenseTwoSegmentView {
            prefix_k,
            prefix_v,
            prefix_len,
            tail_k,
            tail_v,
            tail_len,
        })
    }

    /// Append `new_keys` `[B, heads, s, key_dim]` and `new_values`, and
    /// return the keys and values the new tokens' queries attend to.
    pub(super) fn update(
        &mut self,
        new_keys: &Array,
        new_values: &Array,
        window: Option<Window>,
        max_seq_len: usize,
    ) -> Result<(Array, Array), Exception> {
        if self.has_shared_prefix() && window.is_none() {
            let seg = self.append_two_segment(new_keys, new_values, max_seq_len)?;
            let b = seg.tail_k.dim(0);
            let pk = if seg.prefix_k.dim(0) == 1 && b > 1 {
                seg.prefix_k.broadcast_to(&[
                    b,
                    seg.prefix_k.dim(1),
                    seg.prefix_k.dim(2),
                    seg.prefix_k.dim(3),
                ])
            } else {
                seg.prefix_k
            };
            let pv = if seg.prefix_v.dim(0) == 1 && b > 1 {
                seg.prefix_v.broadcast_to(&[
                    b,
                    seg.prefix_v.dim(1),
                    seg.prefix_v.dim(2),
                    seg.prefix_v.dim(3),
                ])
            } else {
                seg.prefix_v
            };
            return Ok((
                ops::concatenate_axis(&[&pk, &seg.tail_k], 2),
                ops::concatenate_axis(&[&pv, &seg.tail_v], 2),
            ));
        }
        if new_keys.ndim() != 4 || new_values.ndim() != 4 {
            return Err(Exception::custom(format!(
                "KV cache: expected [B, heads, seq, dim] keys and values, got {} and {} dimensions",
                new_keys.ndim(),
                new_values.ndim()
            )));
        }
        let s = new_keys.dim(2) as usize;
        if new_values.dim(2) as usize != s
            || new_keys.dim(0) != new_values.dim(0)
            || new_keys.dim(1) != new_values.dim(1)
        {
            return Err(Exception::custom(format!(
                "KV cache: keys {:?} and values {:?} disagree on batch, heads or length",
                new_keys.shape(),
                new_values.shape()
            )));
        }
        if let Some(held) = &self.keys {
            let want = (held.dim(0), held.dim(1), held.dim(3));
            let got = (new_keys.dim(0), new_keys.dim(1), new_keys.dim(3));
            if want != got || self.values.as_ref().map(|v| v.dim(3)) != Some(new_values.dim(3)) {
                return Err(Exception::custom(format!(
                    "KV cache holds [{}, {}, *, {}] keys; cannot append {:?}",
                    want.0,
                    want.1,
                    want.2,
                    new_keys.shape()
                )));
            }
        }
        if window.is_none() && self.prefix_len + self.filled + s > max_seq_len {
            return Err(Exception::custom(format!(
                "KV cache exceeded max_seq_len: {} > {}",
                self.prefix_len + self.filled + s,
                max_seq_len
            )));
        }

        self.make_room(new_keys, new_values, s, window, max_seq_len);

        let (Some(key_buf), Some(value_buf)) = (self.keys.take(), self.values.take()) else {
            unreachable!("make_room allocated the buffers");
        };
        let (b, h) = (new_keys.dim(0), new_keys.dim(1));
        let (kd, vd) = (new_keys.dim(3), new_values.dim(3));
        let (start, stop) = (self.filled as i32, (self.filled + s) as i32);
        // The cache holds one dtype whatever a pass computed in.
        let new_keys = as_dtype_of(new_keys, &key_buf);
        let new_values = as_dtype_of(new_values, &value_buf);
        self.keys = Some(key_buf.slice_set(&new_keys, &[0, 0, start, 0], &[b, h, stop, kd]));
        self.values = Some(value_buf.slice_set(&new_values, &[0, 0, start, 0], &[b, h, stop, vd]));
        self.filled += s;
        self.seen += s;
        Ok(self.view(window, s))
    }

    /// Make room for `s` more tokens: grow the buffer, or for a windowed
    /// layer drop what the window no longer reaches.
    fn make_room(
        &mut self,
        new_keys: &Array,
        new_values: &Array,
        s: usize,
        window: Option<Window>,
        max_seq_len: usize,
    ) {
        let capacity = self.keys.as_ref().map_or(0, |k| k.dim(2) as usize);
        if self.keys.is_some() && self.filled + s <= capacity {
            return;
        }
        let (b, h) = (new_keys.dim(0), new_keys.dim(1));
        let (kd, vd) = (new_keys.dim(3), new_values.dim(3));
        let (kdt, vdt) = (new_keys.dtype_raw(), new_values.dtype_raw());
        let (old_keys, old_values) = (self.keys.take(), self.values.take());

        let Some(w) = window else {
            let needed = self.filled + s;
            let target = needed
                .div_ceil(GROWTH_CHUNK)
                .max(1)
                .saturating_mul(GROWTH_CHUNK)
                .max(capacity.saturating_mul(2))
                .min(max_seq_len.max(needed));
            self.keys = Some(grown(old_keys, [b, h, kd], kdt, self.filled, target));
            self.values = Some(grown(old_values, [b, h, vd], vdt, self.filled, target));
            return;
        };

        let sinks = self.filled.min(w.sinks);
        let tail = self.filled - sinks;
        // The first new token's query reaches back `recent - 1` tokens.
        let kept_tail = tail.min(w.recent - 1);
        let dropped = tail - kept_tail;
        let retained = sinks + kept_tail;
        let slack = WINDOW_SLACK.min(w.size()).max(s);
        let target = if dropped == 0 {
            // Nothing to drop yet: grow like a full layer, but never past
            // what a compacted buffer would hold.
            (self.filled + s)
                .div_ceil(GROWTH_CHUNK)
                .saturating_mul(GROWTH_CHUNK)
                .max(capacity.saturating_mul(2))
                .min(retained + slack.max(w.size() + s))
        } else {
            retained + slack
        };
        let rebuild = |old: Option<Array>, dim: i32, dt: i32| -> Array {
            let Some(old) = old else {
                return Array::zeros(&[b, h, target as i32, dim], dt);
            };
            if dropped == 0 {
                return grown(Some(old), [b, h, dim], dt, self.filled, target);
            }
            let rows = |from: usize, to: usize| {
                old.slice(&[0, 0, from as i32, 0], &[b, h, to as i32, dim])
            };
            let free = Array::zeros(&[b, h, (target - retained) as i32, dim], dt);
            let mut parts: Vec<Array> = Vec::with_capacity(3);
            if sinks > 0 {
                parts.push(rows(0, sinks));
            }
            if kept_tail > 0 {
                parts.push(rows(self.filled - kept_tail, self.filled));
            }
            parts.push(free);
            let refs: Vec<&Array> = parts.iter().collect();
            ops::concatenate_axis(&refs, 2)
        };
        self.keys = Some(rebuild(old_keys, kd, kdt));
        self.values = Some(rebuild(old_values, vd, vdt));
        self.filled = retained;
        self.evicted += dropped;
    }

    /// The keys and values a call that just added `s` tokens attends to.
    fn view(&self, window: Option<Window>, s: usize) -> (Array, Array) {
        let (Some(keys), Some(values)) = (self.keys.as_ref(), self.values.as_ref()) else {
            unreachable!("view of an empty layer");
        };
        let rows = |a: &Array, from: usize, to: usize| {
            a.slice(
                &[0, 0, from as i32, 0],
                &[a.dim(0), a.dim(1), to as i32, a.dim(3)],
            )
        };
        let Some(w) = window else {
            return (rows(keys, 0, self.filled), rows(values, 0, self.filled));
        };
        let sinks = self.filled.min(w.sinks);
        let wanted = w.recent - 1 + s;
        if self.filled - sinks <= wanted {
            return (rows(keys, 0, self.filled), rows(values, 0, self.filled));
        }
        let from = self.filled - wanted;
        if sinks == 0 {
            return (
                rows(keys, from, self.filled),
                rows(values, from, self.filled),
            );
        }
        let join = |a: &Array| {
            ops::concatenate_axis(&[&rows(a, 0, sinks), &rows(a, from, self.filled)], 2)
        };
        (join(keys), join(values))
    }

    /// Reconstruct the view from the last append for a layer that shares
    /// these keys. A previous compaction may have dropped the necessary
    /// history for an arbitrary older chunk.
    pub(super) fn chunk_view(&self, window: Window, len: usize) -> Option<(Array, Array)> {
        if len == 0 || len > self.max_rollback(Some(window)) {
            return None;
        }
        Some(self.view(Some(window), len))
    }

    /// What is cached now, as a single-token step would see it.
    pub(super) fn current(&self, window: Option<Window>) -> Option<(Array, Array)> {
        if self.has_shared_prefix() && window.is_none() {
            let (pk, pv, _) = self.prefix_slices()?;
            let Some((tk, tv, _)) = self.tail_slices() else {
                return Some((pk, pv));
            };
            let b = tk.dim(0);
            let pk = if pk.dim(0) == 1 && b > 1 {
                pk.broadcast_to(&[b, pk.dim(1), pk.dim(2), pk.dim(3)])
            } else {
                pk
            };
            let pv = if pv.dim(0) == 1 && b > 1 {
                pv.broadcast_to(&[b, pv.dim(1), pv.dim(2), pv.dim(3)])
            } else {
                pv
            };
            return Some((
                ops::concatenate_axis(&[&pk, &tk], 2),
                ops::concatenate_axis(&[&pv, &tv], 2),
            ));
        }
        if self.filled == 0 {
            return None;
        }
        Some(self.view(window, 1))
    }

    /// Absolute positions of the keys [`Self::update`] just returned for a
    /// call that added `s` tokens.
    pub(super) fn fetched_positions(&self, window: Option<Window>, s: usize) -> Vec<usize> {
        let Some(w) = window else {
            return (0..self.seen).collect();
        };
        let sinks = self.filled.min(w.sinks);
        let tail = (self.filled - sinks).min(w.recent - 1 + s);
        let first_tail = self.seen - tail;
        (0..sinks).chain(first_tail..self.seen).collect()
    }

    /// The additive mask `[1, 1, s, keys]` (0 where visible, -inf where not)
    /// for the keys [`Self::update`] just returned, or `None` when every
    /// returned key is visible to every query: a single token, or a layer
    /// that keeps everything and is attended causally.
    pub(super) fn window_mask(&self, window: Option<Window>, s: usize) -> Option<Array> {
        let w = window?;
        if s <= 1 || s > self.seen {
            return None;
        }
        // The positions are a few hundred integers; the mask itself, which
        // is `s` by `keys` wide, is built on the device.
        let keys: Vec<i32> = self
            .fetched_positions(Some(w), s)
            .into_iter()
            .map(|p| p as i32)
            .collect();
        let n = keys.len() as i32;
        let key = Array::from_i32_slice_shaped(&keys, &[1, n]);
        let query =
            ops::arange_range((self.seen - s) as i32, self.seen as i32).reshape(&[s as i32, 1]);
        let behind = ops::subtract(&query, &key); // query - key
        let causal = ops::greater_equal(&behind, &Array::from_i32(0));
        let in_window = ops::less(&behind, &Array::from_i32(w.recent as i32));
        let is_sink = ops::less(&key, &Array::from_i32(w.sinks as i32));
        let visible = ops::logical_and(&causal, &ops::logical_or(&in_window, &is_sink));
        let mask = ops::r#where(
            &visible,
            &Array::from_f32(0.0),
            &Array::from_f32(f32::NEG_INFINITY),
        );
        Some(mask.reshape(&[1, 1, s as i32, n]))
    }

    /// The most tokens [`Self::rollback`] can drop and still serve the next
    /// token its whole window.
    pub(super) fn max_rollback(&self, window: Option<Window>) -> usize {
        match window {
            Some(w) if self.evicted > 0 => self
                .seen
                .saturating_sub(w.sinks + self.evicted + (w.recent - 1)),
            Some(_) => self.seen,
            None => self.prefix_len + self.filled,
        }
    }

    /// Evict middle tokens from a non-windowed dense layer, retaining
    /// `[0..sink_tokens]` and `[held - keep_recent..held]` contiguously while
    /// leaving `seen` unchanged so absolute RoPE offsets stay monotonic.
    pub(super) fn evict_middle(
        &mut self,
        sink_tokens: usize,
        keep_recent: usize,
        window: Option<Window>,
    ) -> Result<usize, Exception> {
        if window.is_some() {
            return Err(Exception::custom(
                "KV cache evict_middle is not supported on windowed layers",
            ));
        }
        if self.has_shared_prefix()
            && let Some((full_k, full_v)) = self.current(None)
        {
            self.prefix_keys = None;
            self.prefix_values = None;
            self.prefix_len = 0;
            self.filled = full_k.dim(2) as usize;
            self.keys = Some(full_k);
            self.values = Some(full_v);
        }
        let held = self.filled;
        let target_keep = sink_tokens.saturating_add(keep_recent);
        if held <= target_keep {
            return Ok(0);
        }
        let dropped = held - target_keep;
        if target_keep == 0 {
            self.keys = None;
            self.values = None;
            self.filled = 0;
            self.evicted += dropped;
            return Ok(dropped);
        }

        let compact = |buf: Array| -> Array {
            let b = buf.dim(0);
            let h = buf.dim(1);
            let old_cap = buf.dim(2) as usize;
            let d = buf.dim(3);
            let dt = buf.dtype_raw();
            let mut parts: Vec<Array> = Vec::with_capacity(3);
            if sink_tokens > 0 {
                parts.push(buf.slice(&[0, 0, 0, 0], &[b, h, sink_tokens as i32, d]));
            }
            if keep_recent > 0 {
                let tail_start = (held - keep_recent) as i32;
                parts.push(buf.slice(&[0, 0, tail_start, 0], &[b, h, held as i32, d]));
            }
            let new_cap = target_keep
                .div_ceil(GROWTH_CHUNK)
                .max(1)
                .saturating_mul(GROWTH_CHUNK)
                .min(old_cap.max(target_keep));
            if new_cap > target_keep {
                parts.push(Array::zeros(&[b, h, (new_cap - target_keep) as i32, d], dt));
            }
            let refs: Vec<&Array> = parts.iter().collect();
            let out = if refs.len() == 1 {
                parts.remove(0)
            } else {
                ops::concatenate_axis(&refs, 2)
            };
            out.eval();
            out
        };

        if let Some(k) = self.keys.take() {
            self.keys = Some(compact(k));
        }
        if let Some(v) = self.values.take() {
            self.values = Some(compact(v));
        }
        self.filled = target_keep;
        self.evicted += dropped;
        Ok(dropped)
    }

    /// Drop the newest `n` tokens (at most [`Self::max_rollback`]); the
    /// slots are free for the next call to overwrite.
    pub(super) fn rollback(&mut self, n: usize, window: Option<Window>) -> usize {
        let n = n.min(self.max_rollback(window));
        if self.has_shared_prefix() && window.is_none() {
            let drop_tail = n.min(self.filled);
            self.filled -= drop_tail;
            let rem = n - drop_tail;
            if rem > 0 {
                self.keys = None;
                self.values = None;
                self.prefix_len = self.prefix_len.saturating_sub(rem);
            }
            self.seen -= n;
            if self.seen == 0 {
                self.reset();
            }
            return n;
        }
        self.filled -= n;
        self.seen -= n;
        if self.seen == 0 {
            self.reset();
        }
        n
    }

    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    /// Compact the tree-verify suffix at `[past_length..past_length+tree_length]` down to
    /// `accepted_indices` placed contiguously at `past_length..past_length+accepted_indices.len()`.
    ///
    /// On windowed layers with evicted history, `past_length` is translated into
    /// buffer coordinates (`past_length - self.evicted`) and rejected if it
    /// reaches into the evicted range.
    pub(super) fn compact_tree_suffix(
        &mut self,
        past_length: usize,
        tree_length: usize,
        accepted_indices: &[usize],
        window: Option<Window>,
    ) -> Result<(), Exception> {
        let total_held = self.prefix_len + self.filled;
        let slot_offset = if let Some(w) = window
            && self.evicted > 0
        {
            if past_length < w.sinks + self.evicted {
                return Err(Exception::custom(format!(
                    "KV cache compact_tree_suffix: past_length={past_length} reaches into evicted window range [{}..{})",
                    w.sinks,
                    w.sinks + self.evicted
                )));
            }
            self.evicted
        } else {
            0
        };
        let buf_past = past_length.saturating_sub(slot_offset);
        if self.seen < past_length + tree_length || total_held < buf_past + tree_length {
            return Err(Exception::custom(format!(
                "KV cache compact_tree_suffix: layer holds seen={}, filled={}, evicted={}, expected >= {}",
                self.seen,
                total_held,
                self.evicted,
                past_length + tree_length
            )));
        }
        if self.has_shared_prefix() && slot_offset == 0 {
            if past_length >= self.prefix_len {
                let tail_past = past_length - self.prefix_len;
                let gather_positions: Vec<i32> = accepted_indices
                    .iter()
                    .map(|&idx| {
                        if idx >= tree_length {
                            return Err(Exception::custom(format!(
                                "KV cache compact_tree_suffix: index {idx} out of bounds for tree_length={tree_length}"
                            )));
                        }
                        Ok((tail_past + idx) as i32)
                    })
                    .collect::<Result<_, _>>()?;
                let new_tail = tail_past + gather_positions.len();
                if gather_positions.is_empty() {
                    self.filled = tail_past;
                    self.seen = self.prefix_len + tail_past;
                    return Ok(());
                }
                let gather_arr = Array::from_i32_slice(&gather_positions);
                let write_in_place = |buf: Option<&Array>| -> Option<Array> {
                    let b = buf?;
                    let gathered = b.take_axis(&gather_arr, 2);
                    Some(b.slice_set(
                        &gathered,
                        &[0, 0, tail_past as i32, 0],
                        &[b.dim(0), b.dim(1), new_tail as i32, b.dim(3)],
                    ))
                };
                self.keys = write_in_place(self.keys.as_ref());
                self.values = write_in_place(self.values.as_ref());
                self.filled = new_tail;
                self.seen = self.prefix_len + new_tail;
                return Ok(());
            }
            // Suffix compaction spans inside the frozen prefix: materialize into mutable
            // tail before compacting.
            if let Some((full_k, full_v)) = self.current(None) {
                self.prefix_keys = None;
                self.prefix_values = None;
                self.prefix_len = 0;
                self.filled = full_k.dim(2) as usize;
                self.keys = Some(full_k);
                self.values = Some(full_v);
            }
        }
        let gather_positions: Vec<i32> = accepted_indices
            .iter()
            .map(|&idx| {
                if idx >= tree_length {
                    return Err(Exception::custom(format!(
                        "KV cache compact_tree_suffix: index {idx} out of bounds for tree_length={tree_length}"
                    )));
                }
                Ok((buf_past + idx) as i32)
            })
            .collect::<Result<_, _>>()?;
        let new_filled = buf_past + gather_positions.len();
        let new_seen = past_length + gather_positions.len();
        if gather_positions.is_empty() {
            self.filled = buf_past;
            self.seen = past_length;
            if self.seen == 0 {
                self.reset();
            }
            return Ok(());
        }
        let gather_arr = Array::from_i32_slice(&gather_positions);
        let write_in_place = |buf: Option<&Array>| -> Option<Array> {
            let b = buf?;
            let gathered = b.take_axis(&gather_arr, 2);
            Some(b.slice_set(
                &gathered,
                &[0, 0, buf_past as i32, 0],
                &[b.dim(0), b.dim(1), new_filled as i32, b.dim(3)],
            ))
        };
        let new_k = write_in_place(self.keys.as_ref());
        let new_v = write_in_place(self.values.as_ref());
        self.keys = new_k;
        self.values = new_v;
        self.filled = new_filled;
        self.seen = new_seen;
        Ok(())
    }

    /// Export active `0..filled` key and value slices plus `(filled, seen, evicted)`
    /// for disk persistence, or `None` when empty.
    pub(super) fn export_active(&self) -> Option<(Array, Array, usize, usize, usize)> {
        if self.has_shared_prefix() {
            let (k, v) = self.current(None)?;
            let total = k.dim(2) as usize;
            return Some((k, v, total, self.seen, self.evicted));
        }
        if self.filled == 0 {
            return None;
        }
        let k = self.keys.as_ref()?;
        let v = self.values.as_ref()?;
        let kf = k.slice(
            &[0, 0, 0, 0],
            &[k.dim(0), k.dim(1), self.filled as i32, k.dim(3)],
        );
        let vf = v.slice(
            &[0, 0, 0, 0],
            &[v.dim(0), v.dim(1), self.filled as i32, v.dim(3)],
        );
        Some((kf, vf, self.filled, self.seen, self.evicted))
    }

    /// Reconstruct a dense layer from exported active slices and bookkeeping counters.
    pub(super) fn from_exported(
        keys: Array,
        values: Array,
        filled: usize,
        seen: usize,
        evicted: usize,
    ) -> Self {
        Self {
            prefix_keys: None,
            prefix_values: None,
            prefix_len: 0,
            keys: Some(keys),
            values: Some(values),
            filled,
            seen,
            evicted,
        }
    }

    /// This layer for a batch of `n` identical rows: every row holds what
    /// the one row held. In non-windowed mode, the shared prefix stays a
    /// single `[1, heads, prefix_len, dim]` read-only segment (zero duplication)
    /// while any private tail is repeated across the `n` rows.
    pub(super) fn repeat_batch(&self, n: usize, window: Option<Window>) -> Result<Self, Exception> {
        let repeat = |a: &Option<Array>| -> Result<Option<Array>, Exception> {
            let Some(a) = a else { return Ok(None) };
            if a.dim(0) != 1 {
                return Err(Exception::custom(format!(
                    "KV cache: only a one-row cache repeats into a batch, this holds {} rows",
                    a.dim(0)
                )));
            }
            Ok(Some(a.broadcast_to(&[
                n as i32,
                a.dim(1),
                a.dim(2),
                a.dim(3),
            ])))
        };
        if window.is_none() && self.seen > 0 && n > 1 {
            if self.prefix_len == 0 && self.filled > 0 {
                let mut frozen = self.clone();
                frozen.freeze_as_shared_prefix(None);
                if let Some(pk) = &frozen.prefix_keys
                    && pk.dim(0) == 1
                {
                    return Ok(frozen);
                }
            } else if self.has_shared_prefix()
                && self.prefix_keys.as_ref().is_some_and(|pk| pk.dim(0) == 1)
            {
                return Ok(Self {
                    prefix_keys: self.prefix_keys.clone(),
                    prefix_values: self.prefix_values.clone(),
                    prefix_len: self.prefix_len,
                    keys: repeat(&self.keys)?,
                    values: repeat(&self.values)?,
                    filled: self.filled,
                    seen: self.seen,
                    evicted: self.evicted,
                });
            }
        }
        Ok(Self {
            prefix_keys: repeat(&self.prefix_keys)?,
            prefix_values: repeat(&self.prefix_values)?,
            keys: repeat(&self.keys)?,
            values: repeat(&self.values)?,
            ..self.clone()
        })
    }
}

/// `a` in the dtype of `like`.
fn as_dtype_of(a: &Array, like: &Array) -> Array {
    if a.dtype_raw() == like.dtype_raw() {
        a.clone()
    } else {
        a.as_dtype(like.dtype_raw())
    }
}

/// `old` (`[B, heads, cap, dim]`, `filled` slots in use) extended with zeros
/// to `target` slots; a fresh zero buffer when there is no `old`.
fn grown(
    old: Option<Array>,
    [b, h, dim]: [i32; 3],
    dtype: i32,
    filled: usize,
    target: usize,
) -> Array {
    match old {
        None => Array::zeros(&[b, h, target as i32, dim], dtype),
        Some(old) => {
            let have = old.dim(2) as usize;
            // Only the written slots are worth keeping.
            let live = if filled < have {
                old.slice(&[0, 0, 0, 0], &[b, h, filled as i32, dim])
            } else {
                old
            };
            let extra = Array::zeros(&[b, h, (target - filled) as i32, dim], dtype);
            ops::concatenate_axis(&[&live, &extra], 2)
        }
    }
}

#[cfg(test)]
impl DenseLayer {
    /// The key buffer, for tests that watch where it lives.
    pub(super) fn key_buffer(&self) -> Option<&Array> {
        self.keys.as_ref()
    }
}
