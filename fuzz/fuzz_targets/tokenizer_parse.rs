#![no_main]

use libfuzzer_sys::fuzz_target;
use pmetal_data::gguf_tokenizer::build_tokenizer;
use pmetal_data::tokenizer::Tokenizer;
use pmetal_gguf::GgufContent;
use std::io::Cursor;

fuzz_target!(|data: &[u8]| {
    // 1. Direct HuggingFace `tokenizer.json` byte parsing + bounded encode/decode.
    if let Ok(tok) = Tokenizer::from_bytes(data) {
        let _ = tok.vocab_size();
        if let Ok(ids) = tok.encode_with_special_tokens_bounded("hello world", 64) {
            let _ = tok.decode(&ids);
        }
    }

    // 2. GGUF-embedded SentencePiece / BPE tokenizer reconstruction from metadata.
    if data.starts_with(b"GGUF") {
        if let Ok(content) = GgufContent::read(&mut Cursor::new(data)) {
            if let Some(tok_data) = content.tokenizer_data() {
                if let Ok(hf) = build_tokenizer(&tok_data) {
                    let _ = hf.encode("hello world", false);
                }
            }
        }
    }
});
