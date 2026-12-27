//! Pure-`std` arithmetic behind the workload benchmark's sequence-length
//! resolution and its throughput statistics.
//!
//! Nothing here touches a tokenizer, a model directory or the filesystem: the
//! caller reads the model's `max_position_embeddings` and tokenizes the
//! samples, and these functions decide what to do with the numbers.

/// Longest training sequence length `--max-seq-len auto` will pick.
pub const AUTO_BENCH_WORKLOAD_MAX_SEQ_LEN_CAP: usize = 2048;
/// Longest inference prompt `--max-prompt-tokens auto` will pick.
pub const AUTO_BENCH_WORKLOAD_MAX_PROMPT_TOKENS_CAP: usize = 1024;
/// The p95 prompt length at which `auto` prefers real prompts over text
/// prefixes.
pub const AUTO_BENCH_WORKLOAD_MIN_PROMPT_TOKENS: usize = 64;

/// Order statistics of a set of sample lengths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LengthStats {
    /// The element at index `len / 2` of the sorted lengths.
    pub median: usize,
    /// The element at index `ceil(len * 95 / 100) - 1` of the sorted lengths.
    pub p95: usize,
    /// The longest length.
    pub max: usize,
    /// Percentage of lengths above the cap (0 when the cap is 0).
    pub truncated_pct: f64,
}

/// Format a `usize` into a stack buffer, returning the exact decimal slice.
fn fmt_usize(mut value: usize, buf: &mut [u8; 20]) -> &str {
    if value == 0 {
        return "0";
    }
    let mut idx = buf.len();
    while value != 0 {
        idx -= 1;
        buf[idx] = b'0' + (value % 10) as u8;
        value /= 10;
    }
    std::str::from_utf8(&buf[idx..]).expect("ASCII digits are valid UTF-8")
}

/// Median, p95, max and truncated share of `lengths` against `max_tokens`, or
/// `None` for no lengths.
pub fn length_stats(lengths: &[usize], max_tokens: usize) -> Option<LengthStats> {
    let n = lengths.len();
    if n == 0 {
        return None;
    }

    let mut min = lengths[0];
    let mut max = lengths[0];
    let mut truncated = 0usize;
    if max_tokens == 0 {
        for &len in lengths {
            if len < min {
                min = len;
            }
            if len > max {
                max = len;
            }
        }
    } else {
        for &len in lengths {
            if len < min {
                min = len;
            }
            if len > max {
                max = len;
            }
            if len > max_tokens {
                truncated += 1;
            }
        }
    }

    let truncated_pct = (truncated as f64 * 100.0) / n as f64;
    if min == max {
        return Some(LengthStats {
            median: max,
            p95: max,
            max,
            truncated_pct,
        });
    }

    let median_idx = n / 2;
    let p95_idx = ((n * 95).div_ceil(100)).saturating_sub(1);

    let (median, p95) = if n <= 256 {
        let mut buf = [0usize; 256];
        buf[..n].copy_from_slice(lengths);
        let slice = &mut buf[..n];
        let (left, &mut p95_val, _) = slice.select_nth_unstable(p95_idx);
        let median_val = if median_idx == p95_idx {
            p95_val
        } else {
            *left.select_nth_unstable(median_idx).1
        };
        (median_val, p95_val)
    } else {
        let diff = min ^ max;
        let top_byte = (usize::BITS - 1 - diff.leading_zeros()) / 8;
        let start_shift = top_byte * 8;
        let fixed_mask = if start_shift + 8 >= usize::BITS {
            0usize
        } else {
            !0usize << (start_shift + 8)
        };
        let fixed_prefix = min & fixed_mask;

        // Share the initial radix pass between median and p95.
        let mut counts = [0usize; 256];
        for &len in lengths {
            counts[(len >> start_shift) & 0xff] += 1;
        }
        let mut med_k = median_idx;
        let mut p95_k = p95_idx;
        let mut med_bucket = 0usize;
        let mut p95_bucket = 0usize;
        let mut med_found = false;
        let mut p95_found = false;
        for (bucket, &count) in counts.iter().enumerate() {
            if !med_found {
                if med_k < count {
                    med_bucket = bucket;
                    med_found = true;
                } else {
                    med_k -= count;
                }
            }
            if !p95_found {
                if p95_k < count {
                    p95_bucket = bucket;
                    p95_found = true;
                } else {
                    p95_k -= count;
                }
            }
            if med_found && p95_found {
                break;
            }
        }

        let resolve = |mut k: usize, bucket: usize| -> usize {
            let mut mask = fixed_mask | (0xffusize << start_shift);
            let mut prefix = fixed_prefix | (bucket << start_shift);
            if start_shift == 0 {
                return prefix;
            }
            let mut shift = start_shift - 8;
            loop {
                let mut inner = [0usize; 256];
                for &len in lengths {
                    if (len & mask) == prefix {
                        inner[(len >> shift) & 0xff] += 1;
                    }
                }
                let mut chosen = 0usize;
                for (b, &count) in inner.iter().enumerate() {
                    if k < count {
                        chosen = b;
                        break;
                    }
                    k -= count;
                }
                mask |= 0xffusize << shift;
                prefix |= chosen << shift;
                if shift == 0 {
                    return prefix;
                }
                shift -= 8;
            }
        };

        if start_shift == 0 {
            (fixed_prefix | med_bucket, fixed_prefix | p95_bucket)
        } else {
            (resolve(med_k, med_bucket), resolve(p95_k, p95_bucket))
        }
    };

    Some(LengthStats {
        median,
        p95,
        max,
        truncated_pct,
    })
}

/// The training sequence-length cap for a model whose config states
/// `model_max_seq_len` positions (if it states any).
pub fn auto_training_seq_len_cap(model_max_seq_len: Option<usize>) -> usize {
    model_max_seq_len
        .unwrap_or(AUTO_BENCH_WORKLOAD_MAX_SEQ_LEN_CAP)
        .clamp(64, AUTO_BENCH_WORKLOAD_MAX_SEQ_LEN_CAP)
}

/// The inference prompt-length cap: the model's window less the decode steps
/// and a margin of 8, within `32..=1024`.
pub fn auto_inference_prompt_len_cap(
    model_max_seq_len: Option<usize>,
    decode_steps: usize,
) -> usize {
    let requested_window = model_max_seq_len
        .map(|max_seq_len| max_seq_len.saturating_sub(decode_steps.saturating_add(8)))
        .unwrap_or(AUTO_BENCH_WORKLOAD_MAX_PROMPT_TOKENS_CAP);
    requested_window.clamp(32, AUTO_BENCH_WORKLOAD_MAX_PROMPT_TOKENS_CAP)
}

/// Whether `auto` inference context resolves to real prompts (`true`) or to
/// text prefixes (`false`), and why.
pub fn auto_inference_context(prompt_p95_tokens: usize) -> (bool, String) {
    if prompt_p95_tokens >= AUTO_BENCH_WORKLOAD_MIN_PROMPT_TOKENS {
        (true, "auto-prompt-p95-ge-64".to_owned())
    } else {
        let mut buf = [0u8; 20];
        let num = fmt_usize(prompt_p95_tokens, &mut buf);
        let mut label = String::with_capacity(22 + num.len() + 6);
        label.push_str("auto-short-prompt-p95-");
        label.push_str(num);
        label.push_str("-lt-64");
        (false, label)
    }
}

/// How an automatically chosen length is labelled in the report.
pub fn auto_sampled_source(auto_cap: usize) -> String {
    let mut buf = [0u8; 20];
    let num = fmt_usize(auto_cap, &mut buf);
    let mut label = String::with_capacity(24 + num.len());
    label.push_str("auto-sampled-p95-capped-");
    label.push_str(num);
    label
}

/// Tokens per second, or 0 when either side is not positive.
pub fn tok_per_sec(tokens: usize, elapsed_ms: f64) -> f64 {
    if tokens > 0 && elapsed_ms > 0.0 {
        tokens as f64 / (elapsed_ms / 1000.0)
    } else {
        0.0
    }
}

/// Milliseconds per token, or 0 for no tokens.
pub fn ms_per_token(elapsed_ms: f64, tokens: usize) -> f64 {
    if tokens > 0 {
        elapsed_ms / tokens as f64
    } else {
        0.0
    }
}

/// The mean and the median of `values` (`values` is left sorted).
pub fn mean_and_median(values: &mut [f64]) -> (f64, f64) {
    (mean(values), median(values))
}

/// The arithmetic mean, 0 for no values.
pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

/// The element at index `len / 2` of the sorted values, 0 for no values.
/// Sorts `values`.
pub fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable_by(|lhs, rhs| lhs.partial_cmp(rhs).unwrap_or(std::cmp::Ordering::Equal));
    values[values.len() / 2]
}

/// The largest absolute difference between paired elements.
pub fn max_abs_diff(reference: &[f32], candidate: &[f32]) -> f32 {
    reference
        .iter()
        .zip(candidate.iter())
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0f32, f32::max)
}
