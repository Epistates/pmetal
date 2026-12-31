//! Embedded English grapheme-to-phoneme (G2P) lexicon and rule fallback.
//!
//! Used by [`super::KokoroTts`] when `espeak-ng` is not installed so Kokoro
//! synthesizes intelligible English IPA without shelling out to an external
//! binary. The lexicon covers common English words, function words, tech/AI
//! vocabulary, contractions, and numbers; unknown words fall through to a
//! deterministic multi-pass rule engine producing Kokoro-compatible IPA.

/// Convert plain English text to Kokoro-compatible IPA phonemes without any
/// external binary. Preserves basic punctuation (`,`, `.`, `!`, `?`, `;`, `:`).
pub fn english_to_ipa(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphabetic() || c == '\'' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphabetic() || chars[i] == '\'') {
                i += 1;
            }
            let raw: String = chars[start..i].iter().collect();
            let word = raw.trim_matches('\'').to_ascii_lowercase();
            if !word.is_empty() {
                if !out.is_empty() && !out.ends_with(' ') {
                    out.push(' ');
                }
                if let Some(ipa) = lookup_lexicon(&word) {
                    out.push_str(ipa);
                } else {
                    out.push_str(&rules_g2p(&word));
                }
            }
        } else if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let num: String = chars[start..i].iter().collect();
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str(&number_to_ipa(&num));
        } else if matches!(c, '.' | ',' | '!' | '?' | ';' | ':') {
            out.push(c);
            i += 1;
        } else if c == '—' || c == '–' {
            out.push(',');
            i += 1;
        } else if c.is_whitespace() {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            i += 1;
        } else {
            i += 1;
        }
    }

    out.trim().to_string()
}

fn number_to_ipa(digits: &str) -> String {
    if let Ok(n) = digits.parse::<u32>() {
        if let Some(word_ipa) = number_word_ipa(n) {
            return word_ipa.to_string();
        }
    }
    digits
        .chars()
        .filter_map(digit_ipa)
        .collect::<Vec<_>>()
        .join(" ")
}

fn digit_ipa(d: char) -> Option<&'static str> {
    Some(match d {
        '0' => "zˈiəɹoʊ",
        '1' => "wˈʌn",
        '2' => "tˈuː",
        '3' => "θɹˈiː",
        '4' => "fˈɔːɹ",
        '5' => "fˈaɪv",
        '6' => "sˈɪks",
        '7' => "sˈɛvən",
        '8' => "ˈeɪt",
        '9' => "nˈaɪn",
        _ => return None,
    })
}

fn number_word_ipa(n: u32) -> Option<&'static str> {
    Some(match n {
        0 => "zˈiəɹoʊ",
        1 => "wˈʌn",
        2 => "tˈuː",
        3 => "θɹˈiː",
        4 => "fˈɔːɹ",
        5 => "fˈaɪv",
        6 => "sˈɪks",
        7 => "sˈɛvən",
        8 => "ˈeɪt",
        9 => "nˈaɪn",
        10 => "tˈɛn",
        11 => "ɪlˈɛvən",
        12 => "twˈɛlv",
        13 => "θˈɜːtiːn",
        14 => "fˈɔːɹtiːn",
        15 => "fˈɪftiːn",
        16 => "sˈɪkstiːn",
        17 => "sˈɛvəntiːn",
        18 => "ˈeɪtiːn",
        19 => "nˈaɪntiːn",
        20 => "twˈɛnti",
        30 => "θˈɜːti",
        40 => "fˈɔːɹti",
        50 => "fˈɪfti",
        60 => "sˈɪksti",
        70 => "sˈɛvənti",
        80 => "ˈeɪti",
        90 => "nˈaɪnti",
        100 => "wˈʌn hˈʌndɹəd",
        1000 => "wˈʌn θˈaʊzənd",
        _ => return None,
    })
}

/// Binary-search / match table of high-frequency English words, contractions,
/// and developer/AI terms mapped to American English Kokoro IPA.
fn lookup_lexicon(word: &str) -> Option<&'static str> {
    Some(match word {
        // Articles, pronouns, function words
        "a" => "ə",
        "an" => "æn",
        "the" => "ðə",
        "and" => "ænd",
        "or" => "ɔːɹ",
        "but" => "bʌt",
        "if" => "ɪf",
        "then" => "ðˈɛn",
        "than" => "ðæn",
        "that" => "ðæt",
        "this" => "ðˈɪs",
        "these" => "ðˈiːz",
        "those" => "ðˈoʊz",
        "in" => "ɪn",
        "on" => "ɑːn",
        "at" => "æt",
        "to" => "tə",
        "for" => "fɔːɹ",
        "of" => "ʌv",
        "from" => "fɹʌm",
        "with" => "wɪð",
        "without" => "wɪðˈaʊt",
        "by" => "baɪ",
        "as" => "æz",
        "is" => "ɪz",
        "are" => "ɑːɹ",
        "was" => "wʌz",
        "were" => "wɜːɹ",
        "be" => "biː",
        "been" => "bɪn",
        "being" => "bˈiːɪŋ",
        "have" => "hæv",
        "has" => "hæz",
        "had" => "hæd",
        "do" => "duː",
        "does" => "dʌz",
        "did" => "dɪd",
        "done" => "dˈʌn",
        "will" => "wɪl",
        "would" => "wʊd",
        "could" => "kʊd",
        "should" => "ʃʊd",
        "can" => "kæn",
        "may" => "meɪ",
        "might" => "maɪt",
        "must" => "mʌst",
        "not" => "nˈɑːt",
        "no" => "nˈoʊ",
        "yes" => "jˈɛs",
        "i" => "ˈaɪ",
        "me" => "miː",
        "my" => "maɪ",
        "you" => "juː",
        "your" => "jʊɹ",
        "we" => "wiː",
        "our" => "ˈaʊəɹ",
        "us" => "ʌs",
        "they" => "ðeɪ",
        "their" => "ðɛɹ",
        "them" => "ðɛm",
        "he" => "hiː",
        "him" => "hɪm",
        "his" => "hɪz",
        "she" => "ʃiː",
        "her" => "hɜːɹ",
        "it" => "ɪt",
        "its" => "ɪts",
        "who" => "huː",
        "what" => "wˈʌt",
        "when" => "wˈɛn",
        "where" => "wˈɛɹ",
        "why" => "wˈaɪ",
        "how" => "hˈaʊ",
        "which" => "wˈɪtʃ",
        "all" => "ˈɔːl",
        "some" => "sˈʌm",
        "any" => "ˈɛni",
        "many" => "mˈɛni",
        "much" => "mˈʌtʃ",
        "more" => "mˈɔːɹ",
        "most" => "mˈoʊst",
        "very" => "vˈɛɹi",
        "just" => "dʒˈʌst",
        "also" => "ˈɔːlsoʊ",
        "only" => "ˈoʊnli",
        "now" => "nˈaʊ",
        "here" => "hˈɪɹ",
        "there" => "ðˈɛɹ",
        "about" => "əbˈaʊt",
        "after" => "ˈæftəɹ",
        "before" => "bɪfˈɔːɹ",
        "between" => "bɪtwˈiːn",
        "into" => "ˈɪntuː",
        "over" => "ˈoʊvəɹ",
        "under" => "ˈʌndəɹ",
        "through" => "θɹˈuː",
        "because" => "bɪkˈɔːz",
        "other" => "ˈʌðəɹ",
        "each" => "ˈiːtʃ",
        "every" => "ˈɛvɹi",
        "both" => "bˈoʊθ",
        "such" => "sˈʌtʃ",
        "same" => "sˈeɪm",
        "different" => "dˈɪfəɹənt",
        // Contractions
        "don't" => "dˈoʊnt",
        "can't" => "kˈænt",
        "won't" => "wˈoʊnt",
        "isn't" => "ˈɪzənt",
        "aren't" => "ˈɑːɹənt",
        "wasn't" => "wˈʌzənt",
        "weren't" => "wˈɜːənt",
        "didn't" => "dˈɪdənt",
        "doesn't" => "dˈʌzənt",
        "haven't" => "hˈævənt",
        "hasn't" => "hˈæzənt",
        "i'm" => "ˈaɪm",
        "i'll" => "ˈaɪl",
        "i've" => "ˈaɪv",
        "you're" => "jˈʊɹ",
        "we're" => "wˈɪɹ",
        "they're" => "ðˈɛɹ",
        "it's" => "ˈɪts",
        "that's" => "ðˈæts",
        "what's" => "wˈʌts",
        "there's" => "ðˈɛɹz",
        "let's" => "lˈɛts",
        // Common greetings, verbs, adjectives, nouns
        "hello" => "həlˈoʊ",
        "hi" => "hˈaɪ",
        "hey" => "hˈeɪ",
        "welcome" => "wˈɛlkəm",
        "thanks" => "θˈæŋks",
        "thank" => "θˈæŋk",
        "please" => "plˈiːz",
        "sorry" => "sˈɑːɹi",
        "good" => "ɡˈʊd",
        "great" => "ɡɹˈeɪt",
        "best" => "bˈɛst",
        "new" => "nˈuː",
        "old" => "ˈoʊld",
        "fast" => "fˈæst",
        "slow" => "slˈoʊ",
        "high" => "hˈaɪ",
        "low" => "lˈoʊ",
        "big" => "bˈɪɡ",
        "small" => "smˈɔːl",
        "long" => "lˈɔːŋ",
        "short" => "ʃˈɔːɹt",
        "right" => "ɹˈaɪt",
        "left" => "lˈɛft",
        "true" => "tɹˈuː",
        "false" => "fˈɔːls",
        "open" => "ˈoʊpən",
        "close" => "klˈoʊz",
        "start" => "stˈɑːɹt",
        "stop" => "stˈɑːp",
        "ready" => "ɹˈɛdi",
        "world" => "wˈɜːld",
        "time" => "tˈaɪm",
        "day" => "dˈeɪ",
        "night" => "nˈaɪt",
        "today" => "tədˈeɪ",
        "work" => "wˈɜːk",
        "working" => "wˈɜːkɪŋ",
        "make" => "mˈeɪk",
        "take" => "tˈeɪk",
        "come" => "kˈʌm",
        "go" => "ɡˈoʊ",
        "going" => "ɡˈoʊɪŋ",
        "know" => "nˈoʊ",
        "think" => "θˈɪŋk",
        "say" => "sˈeɪ",
        "said" => "sˈɛd",
        "tell" => "tˈɛl",
        "give" => "ɡˈɪv",
        "find" => "fˈaɪnd",
        "use" => "jˈuːz",
        "used" => "jˈuːzd",
        "using" => "jˈuːzɪŋ",
        "need" => "nˈiːd",
        "want" => "wˈɑːnt",
        "like" => "lˈaɪk",
        "look" => "lˈʊk",
        "see" => "sˈiː",
        "hear" => "hˈɪɹ",
        "speak" => "spˈiːk",
        "speech" => "spˈiːtʃ",
        "listen" => "lˈɪsən",
        "talk" => "tˈɔːk",
        "ask" => "ˈæsk",
        "answer" => "ˈænsəɹ",
        "help" => "hˈɛlp",
        "run" => "ɹˈʌn",
        "running" => "ɹˈʌnɪŋ",
        "build" => "bˈɪld",
        "read" => "ɹˈiːd",
        "write" => "ɹˈaɪt",
        "load" => "lˈoʊd",
        "save" => "sˈeɪv",
        "send" => "sˈɛnd",
        "check" => "tʃˈɛk",
        "first" => "fˈɜːst",
        "second" => "sˈɛkənd",
        "third" => "θˈɜːd",
        "next" => "nˈɛkst",
        "last" => "lˈæst",
        "one" => "wˈʌn",
        "two" => "tˈuː",
        "three" => "θɹˈiː",
        "four" => "fˈɔːɹ",
        "five" => "fˈaɪv",
        "six" => "sˈɪks",
        "seven" => "sˈɛvən",
        "eight" => "ˈeɪt",
        "nine" => "nˈaɪn",
        "ten" => "tˈɛn",
        "people" => "pˈiːpəl",
        "water" => "wˈɔːtəɹ",
        "quick" => "kwˈɪk",
        "brown" => "bɹˈaʊn",
        "fox" => "fˈɑːks",
        "jumps" => "dʒˈʌmps",
        "lazy" => "lˈeɪzi",
        "dog" => "dˈɔːɡ",
        "weather" => "wˈɛðəɹ",
        "morning" => "mˈɔːɹnɪŋ",
        "afternoon" => "ˌæftəɹnˈuːn",
        "evening" => "ˈiːvnɪŋ",
        "goodbye" => "ɡˌʊdbˈaɪ",
        "bye" => "bˈaɪ",
        "okay" => "oʊkˈeɪ",
        "ok" => "oʊkˈeɪ",
        // Tech / AI / Voice / Apple Silicon domain words
        "ai" => "ˌeɪˈaɪ",
        "api" => "ˌeɪpiːˈaɪ",
        "cpu" => "ˌsiːpiːjˈuː",
        "gpu" => "ˌdʒiːpiːjˈuː",
        "npu" => "ˌɛnpiːjˈuː",
        "ane" => "ˌeɪɛnˈiː",
        "llm" => "ˌɛlɛlˈɛm",
        "tts" => "ˌtiːtiːˈɛs",
        "stt" => "ˌɛstiːtˈiː",
        "vad" => "ˌviːeɪdˈiː",
        "ipa" => "ˌaɪpiːˈeɪ",
        "sse" => "ˌɛsɛsˈiː",
        "json" => "dʒˈeɪsən",
        "metal" => "mˈɛtəl",
        "apple" => "ˈæpəl",
        "silicon" => "sˈɪlɪkɑːn",
        "model" => "mˈɑːdəl",
        "models" => "mˈɑːdəlz",
        "voice" => "vˈɔɪs",
        "audio" => "ˈɔːdioʊ",
        "stream" => "stɹˈiːm",
        "streaming" => "stɹˈiːmɪŋ",
        "token" => "tˈoʊkən",
        "tokens" => "tˈoʊkənz",
        "prompt" => "pɹˈɑːmpt",
        "cache" => "kˈæʃ",
        "batch" => "bˈætʃ",
        "server" => "sˈɜːvəɹ",
        "local" => "lˈoʊkəl",
        "memory" => "mˈɛməɹi",
        "unified" => "jˈuːnɪfaɪd",
        "latency" => "lˈeɪtənsi",
        "seconds" => "sˈɛkəndz",
        "millisecond" => "mˈɪlɪsɛkənd",
        "milliseconds" => "mˈɪlɪsɛkəndz",
        "system" => "sˈɪstəm",
        "error" => "ˈɛɹəɹ",
        "status" => "stˈeɪtəs",
        "signal" => "sˈɪɡnəl",
        "queue" => "kjˈuː",
        "route" => "ɹˈuːt",
        "router" => "ɹˈuːtəɹ",
        "expert" => "ˈɛkspɜːt",
        "experts" => "ˈɛkspɜːts",
        "kokoro" => "kəkˈɔːɹoʊ",
        "pmetal" => "pˈiːmɛtəl",
        "swift" => "swˈɪft",
        "rust" => "ɹˈʌst",
        "python" => "pˈaɪθɑːn",
        "node" => "nˈoʊd",
        "typescript" => "tˈaɪpskɹɪpt",
        "test" => "tˈɛst",
        "testing" => "tˈɛstɪŋ",
        "code" => "kˈoʊd",
        "file" => "fˈaɪl",
        "files" => "fˈaɪlz",
        "data" => "dˈeɪtə",
        "user" => "jˈuːzəɹ",
        "message" => "mˈɛsɪdʒ",
        "response" => "ɹɪspˈɑːns",
        "request" => "ɹɪkwˈɛst",
        "session" => "sˈɛʃən",
        "complete" => "kəmplˈiːt",
        "completed" => "kəmplˈiːtɪd",
        "cancel" => "kˈænsəl",
        "cancelled" => "kˈænsəld",
        "synthesis" => "sˈɪnθəsɪs",
        "synthesize" => "sˈɪnθəsaɪz",
        _ => return None,
    })
}

/// Deterministic rule-based English G2P fallback for out-of-vocabulary words.
fn rules_g2p(word: &str) -> String {
    let bytes = word.as_bytes();
    let len = bytes.len();
    let mut ipa = String::with_capacity(len * 2 + 2);
    let mut i = 0usize;
    let mut stressed = false;

    // Common magic-e detection (e.g. "make", "time", "hope").
    let silent_e = len >= 3
        && bytes[len - 1] == b'e'
        && !matches!(bytes[len - 2], b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
        && bytes[..len - 2]
            .iter()
            .any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u'));
    let limit = if silent_e { len - 1 } else { len };

    while i < limit {
        let rem = &word[i..];

        // High-value suffixes near word end.
        if rem == "tion" || rem == "sion" {
            ipa.push_str("ʃən");
            break;
        }
        if rem == "ture" {
            ipa.push_str("tʃəɹ");
            break;
        }
        if rem == "ing" && i > 0 {
            ipa.push_str("ɪŋ");
            break;
        }
        if rem == "ment" && i > 1 {
            ipa.push_str("mənt");
            break;
        }
        if rem == "ness" && i > 1 {
            ipa.push_str("nəs");
            break;
        }
        if rem == "ous" && i > 1 {
            ipa.push_str("əs");
            break;
        }
        if rem == "ful" && i > 1 {
            ipa.push_str("fʊl");
            break;
        }
        if rem == "ble" && i > 1 {
            ipa.push_str("bəl");
            break;
        }
        if rem == "ed" && i >= 2 {
            let prev = bytes[i - 1];
            if prev == b't' || prev == b'd' {
                ipa.push_str("ɪd");
            } else if matches!(prev, b'p' | b'k' | b'f' | b's') {
                ipa.push('t');
            } else {
                ipa.push('d');
            }
            break;
        }

        // Trigraphs
        if rem.starts_with("igh") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("aɪ");
            i += 3;
            continue;
        }
        if rem.starts_with("tch") {
            ipa.push_str("tʃ");
            i += 3;
            continue;
        }
        if rem.starts_with("dge") {
            ipa.push_str("dʒ");
            i += 3;
            continue;
        }

        // Digraphs
        if rem.starts_with("sh") {
            ipa.push('ʃ');
            i += 2;
            continue;
        }
        if rem.starts_with("ch") {
            ipa.push_str("tʃ");
            i += 2;
            continue;
        }
        if rem.starts_with("th") {
            ipa.push('θ');
            i += 2;
            continue;
        }
        if rem.starts_with("ph") {
            ipa.push('f');
            i += 2;
            continue;
        }
        if rem.starts_with("wh") {
            ipa.push('w');
            i += 2;
            continue;
        }
        if rem.starts_with("ng") {
            ipa.push('ŋ');
            i += 2;
            continue;
        }
        if rem.starts_with("qu") {
            ipa.push_str("kw");
            i += 2;
            continue;
        }
        if rem.starts_with("ck") {
            ipa.push('k');
            i += 2;
            continue;
        }
        if rem.starts_with("kn") || rem.starts_with("gn") {
            ipa.push('n');
            i += 2;
            continue;
        }
        if rem.starts_with("wr") {
            ipa.push('ɹ');
            i += 2;
            continue;
        }
        // Vowel digraphs
        if rem.starts_with("ee") || rem.starts_with("ea") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("iː");
            i += 2;
            continue;
        }
        if rem.starts_with("oo") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("uː");
            i += 2;
            continue;
        }
        if rem.starts_with("ai") || rem.starts_with("ay") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("eɪ");
            i += 2;
            continue;
        }
        if rem.starts_with("oa") || rem.starts_with("ow") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("oʊ");
            i += 2;
            continue;
        }
        if rem.starts_with("ou") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("aʊ");
            i += 2;
            continue;
        }
        if rem.starts_with("oi") || rem.starts_with("oy") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("ɔɪ");
            i += 2;
            continue;
        }
        if rem.starts_with("ar") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("ɑːɹ");
            i += 2;
            continue;
        }
        if rem.starts_with("or") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("ɔːɹ");
            i += 2;
            continue;
        }
        if rem.starts_with("er") || rem.starts_with("ir") || rem.starts_with("ur") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str(if i + 2 >= limit { "əɹ" } else { "ɜːɹ" });
            i += 2;
            continue;
        }
        if rem.starts_with("au") || rem.starts_with("aw") {
            if !stressed {
                ipa.push('ˈ');
                stressed = true;
            }
            ipa.push_str("ɔː");
            i += 2;
            continue;
        }

        let b = bytes[i];
        // Collapse consecutive identical consonants (e.g. "tt" -> "t").
        if i + 1 < limit && bytes[i + 1] == b && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u') {
            i += 1;
            continue;
        }
        let next = bytes.get(i + 1).copied();
        let magic_vowel = silent_e && i + 2 == limit;

        match b {
            b'a' => {
                if !stressed {
                    ipa.push('ˈ');
                    stressed = true;
                }
                ipa.push_str(if magic_vowel { "eɪ" } else { "æ" });
            }
            b'e' => {
                if !stressed {
                    ipa.push('ˈ');
                    stressed = true;
                }
                ipa.push_str(if magic_vowel { "iː" } else { "ɛ" });
            }
            b'i' => {
                if !stressed {
                    ipa.push('ˈ');
                    stressed = true;
                }
                ipa.push_str(if magic_vowel { "aɪ" } else { "ɪ" });
            }
            b'o' => {
                if !stressed {
                    ipa.push('ˈ');
                    stressed = true;
                }
                ipa.push_str(if magic_vowel { "oʊ" } else { "ɑː" });
            }
            b'u' => {
                if !stressed {
                    ipa.push('ˈ');
                    stressed = true;
                }
                ipa.push_str(if magic_vowel { "juː" } else { "ʌ" });
            }
            b'y' => {
                if i == 0 {
                    ipa.push('j');
                } else if i + 1 == limit {
                    ipa.push('i');
                } else {
                    ipa.push('ɪ');
                }
            }
            b'b' => ipa.push('b'),
            b'c' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) {
                    ipa.push('s');
                } else {
                    ipa.push('k');
                }
            }
            b'd' => ipa.push('d'),
            b'f' => ipa.push('f'),
            b'g' => {
                if matches!(next, Some(b'e' | b'i' | b'y')) && i + 1 < limit {
                    ipa.push_str("dʒ");
                } else {
                    ipa.push('ɡ');
                }
            }
            b'h' => ipa.push('h'),
            b'j' => ipa.push_str("dʒ"),
            b'k' => ipa.push('k'),
            b'l' => ipa.push('l'),
            b'm' => ipa.push('m'),
            b'n' => ipa.push('n'),
            b'p' => ipa.push('p'),
            b'q' => ipa.push('k'),
            b'r' => ipa.push('ɹ'),
            b's' => ipa.push('s'),
            b't' => ipa.push('t'),
            b'v' => ipa.push('v'),
            b'w' => ipa.push('w'),
            b'x' => ipa.push_str("ks"),
            b'z' => ipa.push('z'),
            _ => {}
        }
        i += 1;
    }

    if ipa.is_empty() {
        word.to_string()
    } else {
        ipa
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexicon_and_numbers_produce_ipa() {
        let ipa = english_to_ipa("Hello, world! 42 tokens.");
        assert!(ipa.contains("həlˈoʊ"), "{ipa}");
        assert!(ipa.contains("wˈɜːld"), "{ipa}");
        assert!(ipa.contains("fˈɔːɹ"), "{ipa}");
        assert!(ipa.contains("tˈuː"), "{ipa}");
        assert!(ipa.contains("tˈoʊkənz"), "{ipa}");
        assert!(ipa.ends_with('.'), "{ipa}");
    }

    #[test]
    fn rules_fallback_handles_unseen_words() {
        let ipa = english_to_ipa("superfast streaming tokenization");
        assert!(ipa.contains("ʃən"), "expected -tion suffix IPA: {ipa}");
        assert!(ipa.contains("stɹˈiːmɪŋ"), "{ipa}");
        assert!(!ipa.is_empty());
    }
}
