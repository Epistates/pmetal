#![no_main]

use libfuzzer_sys::fuzz_target;
use pmetal_data::chat_templates::{
    ChatTemplate, ChatTemplateKwargs, FunctionCall, FunctionDefinition, Message, ToolCall,
    ToolDefinition,
};
use pmetal_data::jinja_chat::MAX_RENDER_OUTPUT_BYTES;

fuzz_target!(|data: &[u8]| {
    let Some((&flags, rest)) = data.split_first() else {
        return;
    };
    let Ok(template_src) = std::str::from_utf8(rest) else {
        return;
    };

    let use_tools = (flags & 0x01) != 0;
    let enable_thinking = match (flags >> 1) & 0x03 {
        0 => None,
        1 => Some(true),
        _ => Some(false),
    };
    let add_generation_prompt = (flags & 0x08) != 0;

    let tpl = ChatTemplate::from_jinja(
        template_src.to_string(),
        Some("<s>".to_string()),
        Some("</s>".to_string()),
        "fuzz-model",
    );

    let tool_defs = [ToolDefinition {
        tool_type: "function".to_string(),
        function: FunctionDefinition {
            name: "get_weather".to_string(),
            description: Some("Look up weather for a city.".to_string()),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            })),
        },
    }];
    let tools = use_tools.then_some(&tool_defs[..]);

    let mut kwargs = ChatTemplateKwargs::new();
    if let Some(thinking) = enable_thinking {
        kwargs.set(ChatTemplateKwargs::ENABLE_THINKING, thinking);
    }

    let msgs = if use_tools {
        vec![
            Message::system("You can call tools."),
            Message::user("Weather in SF?"),
            Message::assistant_tool_calls(
                "",
                vec![ToolCall {
                    id: Some("call_1".to_string()),
                    tool_type: "function".to_string(),
                    function: FunctionCall {
                        name: "get_weather".to_string(),
                        arguments: serde_json::json!({ "city": "SF" }),
                    },
                }],
            ),
            Message::tool("{\"temp_c\": 18}", "call_1"),
            Message::assistant("It is 18C in SF."),
        ]
    } else {
        vec![Message::user("hello"), Message::assistant("world")]
    };

    // Fuel and output-byte limits inside jinja_chat must bound untrusted templates.
    if let Ok(formatted) = tpl.try_apply(&msgs, tools, &kwargs) {
        assert!(
            formatted.text.len() <= MAX_RENDER_OUTPUT_BYTES,
            "rendered template exceeded MAX_RENDER_OUTPUT_BYTES"
        );
    }

    if let Ok(rendered) = tpl.render(&msgs[..1], tools, &kwargs, add_generation_prompt) {
        assert!(
            rendered.len() <= MAX_RENDER_OUTPUT_BYTES,
            "rendered inference prompt exceeded MAX_RENDER_OUTPUT_BYTES"
        );
    }
});
