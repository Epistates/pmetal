#![no_main]

use libfuzzer_sys::fuzz_target;
use pmetal_data::chat_templates::{ChatTemplate, Message};

fuzz_target!(|data: &[u8]| {
    let Ok(template_src) = std::str::from_utf8(data) else {
        return;
    };
    let tpl = ChatTemplate::from_jinja(template_src.to_string(), None, None, "fuzz-model");
    let msgs = [Message::user("hello"), Message::assistant("world")];
    let _ = tpl.apply(&msgs);
});
