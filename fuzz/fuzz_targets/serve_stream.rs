#![no_main]

use libfuzzer_sys::fuzz_target;

// Both serving streaming parsers are pure `std` with no runtime/MLX dependency.
#[allow(dead_code)]
#[path = "../../crates/pmetal-serve/src/stop.rs"]
mod stop;
#[allow(dead_code)]
#[path = "../../crates/pmetal-serve/src/tool_stream.rs"]
mod tool_stream;

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };

    // Exercise untrusted JSON parsing (tool arguments / request bodies).
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(rest) {
        let _ = serde_json::to_string(&val);
    }

    let Ok(text) = std::str::from_utf8(rest) else {
        return;
    };

    // Exercise SSE framing split & `data:` prefix stripping.
    for line in text.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if let Some(payload) = line.strip_prefix("data:") {
            let payload = payload.trim();
            if payload != "[DONE]" && !payload.is_empty() {
                let _ = serde_json::from_str::<serde_json::Value>(payload);
            }
        }
    }

    // Exercise StopFilter across multi-chunk boundaries.
    let mut parts = text.splitn(4, '\0');
    let s1 = parts.next().unwrap_or("");
    let s2 = parts.next().unwrap_or("");
    let body = parts.next().unwrap_or(text);
    let stops: Vec<String> = [s1, s2]
        .into_iter()
        .filter(|s| !s.is_empty() && s.len() <= 64)
        .map(str::to_owned)
        .collect();
    let mut filter = stop::StopFilter::new(&stops);
    let step = ((mode as usize) % 16).saturating_add(1);
    let mut idx = 0;
    while idx < body.len() {
        let mut end = (idx + step).min(body.len());
        while end < body.len() && !body.is_char_boundary(end) {
            end += 1;
        }
        let _ = filter.push(&body[idx..end]);
        idx = end;
    }
    let _ = filter.finish();

    // Exercise ToolFormat detection + ToolScanner streaming state machine.
    let _ = tool_stream::ToolFormat::detect_source(text);
    let format = match mode % 7 {
        0 => tool_stream::ToolFormat::Hermes,
        1 => tool_stream::ToolFormat::QwenXml,
        2 => tool_stream::ToolFormat::Llama3,
        3 => tool_stream::ToolFormat::Mistral,
        4 => tool_stream::ToolFormat::Gemma4,
        5 => tool_stream::ToolFormat::Harmony,
        _ => tool_stream::ToolFormat::Inkling2,
    };
    let mut scanner = tool_stream::ToolScanner::new(format);
    let mut idx = 0;
    while idx < text.len() {
        let mut end = (idx + step).min(text.len());
        while end < text.len() && !text.is_char_boundary(end) {
            end += 1;
        }
        scanner.push(&text[idx..end], |_| {});
        idx = end;
    }
    scanner.finish(|_| {});
});
