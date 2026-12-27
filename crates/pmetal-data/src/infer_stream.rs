//! Reading what `pmetal infer` prints while it generates.
//!
//! The command prints a banner, a line that says generation is starting
//! (`Generating...`, or `Loading model...` for the engines that load their
//! weights inside generation), the text as it is generated, and then a
//! `---` footer with statistics (commands/infer.rs). The chat tab shows the
//! text as it arrives and the statistics when they do. The reasoning of a
//! thinking model is in the text between the labels `pmetal_data`'s stream
//! formatter writes.
//!
//! The terminal UI's chat and the desktop app's both read a reply this way.

use crate::stream_format::{ANSWER_LABEL, THINKING_LABEL};

/// The lines that end the banner and start the text.
const START_LINES: &[&str] = &["Generating...", "Loading model..."];
/// What separates the text from the statistics.
const FOOTER: &str = "\n---\n";

/// What a finished generation reports.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[non_exhaustive]
pub struct GenerationStats {
    /// Tokens generated.
    pub tokens: usize,
    /// The measured decode rate, else tokens over the time shown.
    pub tokens_per_second: f64,
    /// Seconds spent generating after the first token. With
    /// [`first_token_seconds`](Self::first_token_seconds), the whole run.
    pub generating_seconds: f64,
    /// Seconds from the start of generation to the first token, the model's
    /// load left out, when the footer says.
    pub first_token_seconds: Option<f64>,
}

/// Where the reader is in the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Before the line that starts the text.
    Banner,
    /// In the generated text.
    Text,
    /// In the statistics after it.
    Footer,
}

/// Small inline UTF-8 string buffer that spills to a heap `String` only when needed.
#[derive(Debug)]
struct SmallBuf<const N: usize> {
    inline: [u8; N],
    len: usize,
    spill: Option<String>,
}

impl<const N: usize> SmallBuf<N> {
    const fn new() -> Self {
        Self {
            inline: [0; N],
            len: 0,
            spill: None,
        }
    }

    fn is_empty(&self) -> bool {
        match &self.spill {
            Some(s) => s.is_empty(),
            None => self.len == 0,
        }
    }

    fn as_str(&self) -> &str {
        match &self.spill {
            Some(s) => s.as_str(),
            // SAFETY-free: we only ever append valid `&str` slices.
            None => std::str::from_utf8(&self.inline[..self.len]).unwrap_or(""),
        }
    }

    fn push_str(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        if let Some(buf) = &mut self.spill {
            buf.push_str(s);
            return;
        }
        if self.len + s.len() <= N {
            self.inline[self.len..self.len + s.len()].copy_from_slice(s.as_bytes());
            self.len += s.len();
        } else {
            let mut buf = String::with_capacity(self.len + s.len());
            if let Ok(head) = std::str::from_utf8(&self.inline[..self.len]) {
                buf.push_str(head);
            }
            buf.push_str(s);
            self.len = 0;
            self.spill = Some(buf);
        }
    }

    fn push_str_grow(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        if let Some(buf) = &mut self.spill {
            let need = buf.len() + s.len();
            if need > buf.capacity() {
                let next_cap = buf.capacity().saturating_mul(4).max(need);
                buf.reserve_exact(next_cap - buf.len());
            }
            buf.push_str(s);
            return;
        }
        if self.len + s.len() <= N {
            self.inline[self.len..self.len + s.len()].copy_from_slice(s.as_bytes());
            self.len += s.len();
        } else {
            let need = self.len + s.len();
            let initial_cap = N.saturating_mul(4).max(need);
            let mut buf = String::with_capacity(initial_cap);
            if let Ok(head) = std::str::from_utf8(&self.inline[..self.len]) {
                buf.push_str(head);
            }
            buf.push_str(s);
            self.len = 0;
            self.spill = Some(buf);
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        if let Some(buf) = &mut self.spill {
            buf.clear();
        }
    }

    fn drain_prefix(&mut self, prefix_len: usize) {
        if prefix_len == 0 {
            return;
        }
        if let Some(buf) = &mut self.spill {
            buf.drain(..prefix_len);
            if buf.len() <= N {
                let b = buf.as_bytes();
                self.inline[..b.len()].copy_from_slice(b);
                self.len = b.len();
                self.spill = None;
            }
        } else {
            let rem = self.len - prefix_len;
            self.inline.copy_within(prefix_len..self.len, 0);
            self.len = rem;
        }
    }
}

/// Apply one footer line to `stats`, returning updated `seconds`.
fn apply_footer_line(line: &str, stats: &mut GenerationStats, seconds: &mut f64) {
    if let Some(rest) = line.strip_prefix("Generated ") {
        let mut words = rest.split_whitespace();
        stats.tokens = words.next().and_then(|w| w.parse().ok()).unwrap_or(0);
        *seconds = rest
            .split(" in ")
            .nth(1)
            .and_then(|r| r.split('s').next())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0);
        stats.generating_seconds = *seconds;
        stats.first_token_seconds = rest
            .split_once('(')
            .and_then(|(_, r)| r.split_once("s to the first token"))
            .and_then(|(s, _)| s.trim().parse::<f64>().ok());
    } else if let Some(rest) = line.strip_prefix("Decode: ")
        && let Some(rate) = rest
            .split_whitespace()
            .next()
            .and_then(|w| w.parse::<f64>().ok())
    {
        stats.tokens_per_second = rate;
    }
}

/// Incremental reader of one generation's standard output.
#[derive(Debug)]
pub struct InferStream {
    phase: Phase,
    /// True once the current banner line can no longer match any start line.
    banner_skip: bool,
    /// True once the current footer line cannot match `Generated ` or `Decode: `.
    footer_skip: bool,
    /// Text received and not yet decided: the banner's current line, or the
    /// tail of the text that might be the start of the footer.
    pending: SmallBuf<24>,
    /// Current incomplete footer line (parsed incrementally as newlines arrive).
    footer_line: SmallBuf<96>,
    /// Accumulated footer statistics.
    stats: GenerationStats,
    /// Last parsed `generating_seconds` from a `Generated ` line.
    seconds: f64,
    /// The text of the generation, with what is pending still out of it.
    text: SmallBuf<256>,
}

impl Default for InferStream {
    fn default() -> Self {
        Self::new()
    }
}

impl InferStream {
    /// A reader at the start of the output.
    pub fn new() -> Self {
        Self {
            phase: Phase::Banner,
            banner_skip: false,
            footer_skip: false,
            pending: SmallBuf::new(),
            footer_line: SmallBuf::new(),
            stats: GenerationStats::default(),
            seconds: 0.0,
            text: SmallBuf::new(),
        }
    }

    /// True if `line` could still become a start line once more characters arrive.
    fn could_start_text(line: &str) -> bool {
        START_LINES.iter().any(|&start| {
            start.starts_with(line)
                || (line.starts_with(start) && line[start.len()..].chars().all(char::is_whitespace))
        })
    }

    /// True if `line` could still be a `Generated ` or `Decode: ` footer line.
    fn could_be_stat_line(line: &str) -> bool {
        const PREFIXES: [&str; 2] = ["Generated ", "Decode: "];
        PREFIXES
            .iter()
            .any(|&p| p.starts_with(line) || line.starts_with(p))
    }

    /// Take the next piece of standard output. Returns the text to show after
    /// it (everything so far that is certainly the generation's).
    pub fn push(&mut self, chunk: &str) -> &str {
        match self.phase {
            Phase::Banner => self.push_banner(chunk),
            Phase::Text => self.push_text(chunk),
            Phase::Footer => self.push_footer(chunk),
        }
        self.text.as_str()
    }

    fn push_banner(&mut self, mut chunk: &str) {
        while !chunk.is_empty() {
            let Some(nl) = chunk.find('\n') else {
                if self.banner_skip {
                    return;
                }
                if self.pending.is_empty() {
                    if Self::could_start_text(chunk) {
                        self.pending.push_str(chunk);
                    } else {
                        self.banner_skip = true;
                    }
                } else {
                    self.pending.push_str(chunk);
                    if !Self::could_start_text(self.pending.as_str()) {
                        self.pending.clear();
                        self.banner_skip = true;
                    }
                }
                return;
            };
            let matched = if self.banner_skip {
                self.banner_skip = false;
                false
            } else if self.pending.is_empty() {
                START_LINES.contains(&chunk[..nl].trim_end())
            } else {
                self.pending.push_str(&chunk[..nl]);
                let ok = START_LINES.contains(&self.pending.as_str().trim_end());
                self.pending.clear();
                ok
            };
            chunk = &chunk[nl + 1..];
            if matched {
                self.phase = Phase::Text;
                if !chunk.is_empty() {
                    self.push_text(chunk);
                }
                return;
            }
        }
    }

    fn push_footer(&mut self, mut chunk: &str) {
        while !chunk.is_empty() {
            let Some(nl) = chunk.find('\n') else {
                if self.footer_skip {
                    return;
                }
                if self.footer_line.is_empty() {
                    if Self::could_be_stat_line(chunk) {
                        self.footer_line.push_str(chunk);
                    } else {
                        self.footer_skip = true;
                    }
                } else {
                    self.footer_line.push_str(chunk);
                    if !Self::could_be_stat_line(self.footer_line.as_str()) {
                        self.footer_line.clear();
                        self.footer_skip = true;
                    }
                }
                return;
            };
            if self.footer_skip {
                self.footer_skip = false;
            } else if self.footer_line.is_empty() {
                let line = chunk[..nl].trim_end_matches('\r');
                apply_footer_line(line, &mut self.stats, &mut self.seconds);
            } else {
                self.footer_line.push_str(&chunk[..nl]);
                let line = self.footer_line.as_str().trim_end_matches('\r');
                apply_footer_line(line, &mut self.stats, &mut self.seconds);
                self.footer_line.clear();
            }
            chunk = &chunk[nl + 1..];
        }
    }

    /// Find `FOOTER` starting within the boundary between `pending` and `chunk`.
    /// Returns `(start_in_pending, matched_len)`.
    fn find_boundary_footer(
        pending: &str,
        chunk: &str,
        text_empty: bool,
    ) -> Option<(usize, usize)> {
        let p = pending.as_bytes();
        let c = chunk.as_bytes();
        let f = FOOTER.as_bytes();

        if text_empty && p.len() < f.len() - 1 {
            let need = f.len() - 1;
            if p.len() + c.len() >= need
                && f[1..].iter().enumerate().all(|(i, &b)| {
                    let got = if i < p.len() { p[i] } else { c[i - p.len()] };
                    got == b
                })
            {
                return Some((0, need));
            }
        }

        let start_min = p.len().saturating_sub(f.len() - 1);
        for s in start_min..p.len() {
            if s + f.len() > p.len() + c.len() {
                break;
            }
            if f.iter().enumerate().all(|(i, &b)| {
                let pos = s + i;
                let got = if pos < p.len() {
                    p[pos]
                } else {
                    c[pos - p.len()]
                };
                got == b
            }) {
                return Some((s, f.len()));
            }
        }
        None
    }

    fn enter_footer(&mut self, after: &str) {
        let after = after.trim_start_matches('\n');
        let after = after.strip_prefix("---\n").unwrap_or(after);
        self.pending.clear();
        self.phase = Phase::Footer;
        if !after.is_empty() {
            self.push_footer(after);
        }
    }

    fn emit_settled(&mut self, data: &str) {
        let hold = if self.text.is_empty() && FOOTER[1..].starts_with(data) {
            data.len()
        } else {
            footer_prefix_len(data)
        };
        let keep_from = data.len() - hold;
        let trailing_newlines = data[..keep_from]
            .bytes()
            .rev()
            .take_while(|&b| b == b'\n')
            .count();
        let release = keep_from - trailing_newlines;
        if release > 0 {
            self.text.push_str_grow(&data[..release]);
        }
        if release < data.len() {
            self.pending.push_str(&data[release..]);
        }
    }

    fn push_text(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        if self.pending.is_empty() {
            let found = if self.text.is_empty() && chunk.starts_with(&FOOTER[1..]) {
                Some(0)
            } else {
                chunk.find(FOOTER)
            };
            if let Some(at) = found {
                let (before, after) = chunk.split_at(at);
                self.text.push_str_grow(before.trim_end_matches('\n'));
                self.enter_footer(after);
                return;
            }
            self.emit_settled(chunk);
            return;
        }

        if let Some((at, match_len)) =
            Self::find_boundary_footer(self.pending.as_str(), chunk, self.text.is_empty())
        {
            let p_str = self.pending.as_str();
            let p_len = p_str.len();
            self.text.push_str_grow(p_str[..at].trim_end_matches('\n'));
            let c_start = (at + match_len).saturating_sub(p_len);
            self.enter_footer(&chunk[c_start..]);
            return;
        }

        let only_nl_or_dash = chunk.bytes().all(|b| b == b'\n' || b == b'-');
        if !only_nl_or_dash {
            if let Some(at) = chunk.find(FOOTER) {
                let before = &chunk[..at];
                let before_trimmed = before.trim_end_matches('\n');
                if before_trimmed.is_empty() {
                    self.text
                        .push_str_grow(self.pending.as_str().trim_end_matches('\n'));
                } else {
                    self.text.push_str_grow(self.pending.as_str());
                    self.text.push_str_grow(before_trimmed);
                }
                self.enter_footer(&chunk[at..]);
                return;
            }
            self.text.push_str_grow(self.pending.as_str());
            self.pending.clear();
            self.emit_settled(chunk);
            return;
        }

        self.pending.push_str(chunk);
        let p_str = self.pending.as_str();
        let search_from = if self.text.is_empty() && p_str.starts_with(&FOOTER[1..]) {
            Some(0)
        } else {
            p_str.find(FOOTER)
        };
        if let Some(at) = search_from {
            let at = at.min(p_str.len());
            self.text.push_str_grow(p_str[..at].trim_end_matches('\n'));
            let mut tail = SmallBuf::<24>::new();
            tail.push_str(&p_str[at..]);
            self.enter_footer(tail.as_str());
            return;
        }
        let hold = if self.text.is_empty() && FOOTER[1..].starts_with(p_str) {
            p_str.len()
        } else {
            footer_prefix_len(p_str)
        };
        let keep_from = p_str.len() - hold;
        let trailing_newlines = p_str[..keep_from]
            .bytes()
            .rev()
            .take_while(|&b| b == b'\n')
            .count();
        let release = keep_from - trailing_newlines;
        if release > 0 {
            self.text.push_str_grow(&p_str[..release]);
            self.pending.drain_prefix(release);
        }
    }

    /// The text of the generation so far.
    pub fn text(&self) -> &str {
        self.text.as_str()
    }

    /// The generation has ended (standard output closed): whatever is held
    /// back that is not a footer was text after all.
    pub fn finish(&mut self) -> GenerationStats {
        if self.phase == Phase::Text {
            self.text
                .push_str_grow(self.pending.as_str().trim_end_matches('\n'));
            self.pending.clear();
        }
        self.stats()
    }

    /// Whether the statistics footer has been reached.
    pub fn is_complete(&self) -> bool {
        self.phase == Phase::Footer
    }

    /// The statistics, as far as the footer has given them.
    pub fn stats(&self) -> GenerationStats {
        let mut stats = self.stats;
        let mut seconds = self.seconds;
        if !self.footer_line.is_empty() {
            let line = self.footer_line.as_str().trim_end_matches('\r');
            apply_footer_line(line, &mut stats, &mut seconds);
        }
        if stats.tokens_per_second == 0.0 && seconds > 0.0 {
            stats.tokens_per_second = stats.tokens as f64 / seconds;
        }
        stats
    }
}

/// Length of the longest suffix of `text` that is a proper prefix of `marker`.
fn partial_marker_len(text: &str, marker: &str) -> usize {
    (1..marker.len())
        .rev()
        .find(|&n| {
            text.len() >= n
                && text.is_char_boundary(text.len() - n)
                && marker.starts_with(&text[text.len() - n..])
        })
        .unwrap_or(0)
}

/// Length of the longest suffix of `text` that is a proper prefix of the
/// footer marker.
fn footer_prefix_len(text: &str) -> usize {
    partial_marker_len(text, FOOTER)
}

/// A generation's text split into the model's reasoning and its answer.
///
/// Text with no reasoning label is all answer. While the model is still
/// reasoning there is no answer yet.
pub fn split_reasoning(text: &str) -> (Option<&str>, &str) {
    let Some(body) = text.strip_prefix(THINKING_LABEL) else {
        return (None, text);
    };
    match body.split_once(ANSWER_LABEL) {
        Some((thinking, answer)) => (Some(thinking), answer),
        None => (Some(body), ""),
    }
}

/// [`split_reasoning`] for text that is still arriving: what could yet turn
/// out to be the start of a label is held back, so the reasoning never shows
/// half of the `[answer]` label that ends it, and a reply that opens with
/// half of the `[thinking]` label shows nothing yet.
pub fn split_reasoning_streaming(text: &str) -> (Option<&str>, &str) {
    if !text.is_empty() && text.len() < THINKING_LABEL.len() && THINKING_LABEL.starts_with(text) {
        return (None, "");
    }
    let Some(body) = text.strip_prefix(THINKING_LABEL) else {
        return (None, text);
    };
    match body.split_once(ANSWER_LABEL) {
        Some((thinking, answer)) => (Some(thinking), answer),
        None => {
            let settled = body.len() - partial_marker_len(body, ANSWER_LABEL);
            (Some(&body[..settled]), "")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the command prints for one reply, as commands/infer.rs prints it.
    fn output(start: &str, text: &str, footer: &str) -> String {
        format!(
            "========================================\n  PMetal Inference\n  Max tokens:  64\n========================================\n\n{start}\n{text}\n\n---\n{footer}"
        )
    }

    const FOOTER_TEXT: &str = "Model load: 2.40s\nGenerated 42 tokens in 1.50s (0.20s to the first token)\nStopped by: EOS token\nDecode: 310 tok/s (avg=3.20ms p50=3.10ms over 41 steps)\n";

    fn read_in_pieces(out: &str, piece: usize) -> InferStream {
        let mut stream = InferStream::new();
        let bytes: Vec<char> = out.chars().collect();
        for chunk in bytes.chunks(piece) {
            let chunk: String = chunk.iter().collect();
            stream.push(&chunk);
        }
        stream.finish();
        stream
    }

    #[test]
    fn the_text_is_what_lies_between_the_start_line_and_the_footer() {
        let out = output("Generating...", "The capital is Paris.", FOOTER_TEXT);
        let stream = read_in_pieces(&out, usize::MAX);
        assert_eq!(stream.text(), "The capital is Paris.");
        assert!(stream.is_complete());
        // The same however the output is cut into reads.
        for piece in [1, 2, 3, 5, 7, 64] {
            let stream = read_in_pieces(&out, piece);
            assert_eq!(stream.text(), "The capital is Paris.", "piece {piece}");
            assert_eq!(stream.stats().tokens, 42, "piece {piece}");
        }
    }

    #[test]
    fn engines_that_load_inside_generation_start_the_text_the_same_way() {
        // These print `Loading model...` and never `Generating...`: the old
        // reader waited for the second line forever and showed nothing.
        let out = output(
            "Loading model...",
            "Hello there",
            "Generated 3 tokens in 0.50s\n",
        );
        let stream = read_in_pieces(&out, 4);
        assert_eq!(stream.text(), "Hello there");
        assert_eq!(stream.stats().tokens, 3);
    }

    #[test]
    fn statistics_come_from_the_footer_the_command_really_prints() {
        let stream = read_in_pieces(&output("Generating...", "x", FOOTER_TEXT), 9);
        let stats = stream.stats();
        assert_eq!(stats.tokens, 42);
        // The measured decode rate, not tokens over wall time.
        assert_eq!(stats.tokens_per_second, 310.0);
        // The decode line without step timings, as an engine that measures
        // none prints it.
        let stream = read_in_pieces(
            &output(
                "Generating...",
                "x",
                "Generated 30 tokens in 2.00s\nDecode: 14 tok/s\n",
            ),
            9,
        );
        assert_eq!(stream.stats().tokens_per_second, 14.0);
        // Without the decode line the rate is worked out from the time shown.
        let stream = read_in_pieces(
            &output("Generating...", "x", "Generated 30 tokens in 2.00s\n"),
            9,
        );
        assert_eq!(stream.stats().tokens_per_second, 15.0);
    }

    #[test]
    fn text_that_contains_dashes_and_blank_lines_is_not_cut_short() {
        let text = "Item one\n\n---\nnot a footer? It is: the marker is a line of three dashes";
        // A line of three dashes IS the footer marker; a reply that contains
        // one in the middle is cut there (the command offers no escape).
        let stream = read_in_pieces(&output("Generating...", text, FOOTER_TEXT), 11);
        assert_eq!(stream.text(), "Item one");
        // Dashes that are not on a line of their own are text.
        let text = "a --- b\n----\nc";
        let stream = read_in_pieces(&output("Generating...", text, FOOTER_TEXT), 3);
        assert_eq!(stream.text(), text);
        // Interior blank lines stay.
        let text = "first\n\nsecond";
        let stream = read_in_pieces(&output("Generating...", text, FOOTER_TEXT), 2);
        assert_eq!(stream.text(), text);
    }

    #[test]
    fn a_reply_of_nothing_is_still_a_complete_generation() {
        let out = "Generating...\n\n\n---\nGenerated 0 tokens in 0.10s\n";
        let stream = read_in_pieces(out, 3);
        assert_eq!(stream.text(), "");
        assert!(stream.is_complete());
    }

    #[test]
    fn output_cut_short_keeps_the_text_that_arrived() {
        // The process was stopped part-way: no footer, text still shown.
        let mut stream = InferStream::new();
        stream.push("banner\nGenerating...\nPartial answ");
        assert_eq!(stream.text(), "Partial answ");
        let stats = stream.finish();
        assert_eq!(stream.text(), "Partial answ");
        assert!(!stream.is_complete());
        assert_eq!(stats, GenerationStats::default());
        // Text held back as a possible footer start is not lost.
        let mut stream = InferStream::new();
        stream.push("Generating...\nanswer\n-");
        stream.finish();
        assert_eq!(stream.text(), "answer\n-");
    }

    #[test]
    fn the_text_streams_while_the_footer_is_still_a_possibility() {
        let mut stream = InferStream::new();
        stream.push("Generating...\n");
        assert_eq!(stream.push("Hel"), "Hel");
        assert_eq!(
            stream.push("lo\n"),
            "Hel".to_owned() + "lo".to_string().as_str()
        );
        assert_eq!(stream.push("wor"), "Hello\nwor");
    }

    #[test]
    fn reasoning_is_split_on_the_formatters_own_labels() {
        let text = format!("{THINKING_LABEL}plan the answer{ANSWER_LABEL}Paris");
        assert_eq!(split_reasoning(&text), (Some("plan the answer"), "Paris"));
        // Still reasoning: no answer yet.
        let text = format!("{THINKING_LABEL}hmm");
        assert_eq!(split_reasoning(&text), (Some("hmm"), ""));
        assert_eq!(split_reasoning("just an answer"), (None, "just an answer"));
    }

    #[test]
    fn streaming_reasoning_never_shows_half_a_label() {
        // The reply opens with part of the thinking label: nothing is known yet.
        for cut in 1..THINKING_LABEL.len() {
            assert_eq!(
                split_reasoning_streaming(&THINKING_LABEL[..cut]),
                (None, "")
            );
        }
        assert_eq!(
            split_reasoning_streaming("[th is text"),
            (None, "[th is text")
        );
        // The answer label arriving: the reasoning stops short of it.
        let whole = format!("{THINKING_LABEL}plan{ANSWER_LABEL}Paris");
        let at = THINKING_LABEL.len() + "plan".len();
        for cut in at..whole.len() {
            let (thinking, answer) = split_reasoning_streaming(&whole[..cut]);
            assert_eq!(thinking, Some("plan"), "cut {cut}");
            assert!("Paris".starts_with(answer), "cut {cut}: {answer:?}");
        }
        assert_eq!(split_reasoning_streaming(&whole), (Some("plan"), "Paris"));
        // Text that is not reasoning is all answer, as it arrives.
        assert_eq!(split_reasoning_streaming("Par"), (None, "Par"));
    }

    #[test]
    fn the_footer_gives_the_time_to_the_first_token() {
        let stream = read_in_pieces(&output("Generating...", "x", FOOTER_TEXT), 9);
        let stats = stream.stats();
        assert_eq!(stats.first_token_seconds, Some(0.20));
        assert_eq!(stats.generating_seconds, 1.50);
        let stream = read_in_pieces(
            &output("Generating...", "x", "Generated 30 tokens in 2.00s\n"),
            9,
        );
        assert_eq!(stream.stats().first_token_seconds, None);
    }
}
