//! The reference's clean-up of a transcript that has fallen into a loop.

/// Repeats at least this long are collapsed.
pub(crate) const THRESHOLD: usize = 20;
/// The longest repeated pattern looked for, in characters.
const MAX_PATTERN: usize = 20;

/// `text` with its loops collapsed, as the reference's
/// `detect_and_fix_repetitions` does: a run of more than [`THRESHOLD`] of one
/// character becomes the character once, then the first pattern of up to 20
/// characters repeated [`THRESHOLD`] times or more becomes the pattern once
/// (and the rest of the text is cleaned the same way).
pub(crate) fn fix_repetitions(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let chars = fix_char_repeats(&chars, THRESHOLD);
    fix_pattern_repeats(&chars, THRESHOLD).into_iter().collect()
}

fn fix_char_repeats(s: &[char], threshold: usize) -> Vec<char> {
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let run = s[i..].iter().take_while(|&&c| c == s[i]).count();
        if run > threshold {
            out.push(s[i]);
        } else {
            out.extend_from_slice(&s[i..i + run]);
        }
        i += run;
    }
    out
}

fn fix_pattern_repeats(s: &[char], threshold: usize) -> Vec<char> {
    let n = s.len();
    let min_repeat_chars = threshold * 2;
    if n < min_repeat_chars {
        return s.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i <= n - min_repeat_chars {
        let mut collapsed = None;
        for k in 1..=MAX_PATTERN {
            if i + k * threshold > n {
                break;
            }
            let pattern = &s[i..i + k];
            let repeats =
                (1..threshold).all(|rep| s.get(i + rep * k..i + rep * k + k) == Some(pattern));
            if repeats {
                let mut end = i + threshold * k;
                while end + k <= n && &s[end..end + k] == pattern {
                    end += k;
                }
                collapsed = Some((pattern, end));
                break;
            }
        }
        if let Some((pattern, end)) = collapsed {
            out.extend_from_slice(pattern);
            i = end;
        } else {
            out.push(s[i]);
            i += 1;
        }
    }
    if i < n {
        out.extend_from_slice(&s[i..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::fix_repetitions;

    /// Outputs of the reference's `detect_and_fix_repetitions`.
    #[test]
    fn loops_collapse_as_the_reference_collapses_them() {
        let cases = [
            ("plain text, nothing to fix.", "plain text, nothing to fix."),
            (&*format!("ok{}done", "a".repeat(25)), "okadone"),
            (
                &*format!("ok{}done", "a".repeat(20)),
                &*format!("ok{}done", "a".repeat(20)),
            ),
            (&*format!("so {}end", "ha ".repeat(22)), "so ha end"),
            (
                &*format!("{}tail {}", "嗯".repeat(30), "好的".repeat(25)),
                "嗯tail 好的",
            ),
        ];
        for (text, expected) in cases {
            assert_eq!(fix_repetitions(text), expected, "{text}");
        }
    }

    #[test]
    fn many_distinct_repeat_blocks_do_not_overflow_stack() {
        let mut input = String::new();
        let mut expected = String::new();
        for idx in 0..5_000usize {
            let pat = format!("p{idx:04}_");
            for _ in 0..20 {
                input.push_str(&pat);
            }
            input.push(' ');
            expected.push_str(&pat);
            expected.push(' ');
        }
        assert_eq!(fix_repetitions(&input), expected);
    }
}
