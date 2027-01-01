use std::collections::HashMap;

use pmetal_data::chat_templates::{ChatTemplate, ChatTemplateType, Message, ToolDefinition};
use pmetal_data::tokenizer::testing::byte_level_bpe;
use serde_json::json;

use super::*;
use crate::assemble::Piece;
use crate::tools::{ParsedCall, ToolChoice, ToolFormat};
use crate::types::ChatMessage;

fn sample_tool(name: &str, param: &str) -> ToolDefinition {
    serde_json::from_value(json!({
        "type": "function",
        "function": {
            "name": name,
            "description": format!("desc {name}"),
            "parameters": {
                "type": "object",
                "properties": { param: { "type": "string" } }
            }
        }
    }))
    .unwrap()
}

#[test]
fn mid_chat_system_tools_preserve_earlier_prompt_tokens_bit_identically() {
    let tok = byte_level_bpe(
        &[],
        &["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
        None,
    );
    let base_tools = vec![sample_tool("ToolSearchTool", "query")];
    let added_tools = [sample_tool("ArtifactTool", "kind")];

    let before_msgs: Vec<ChatMessage> = serde_json::from_value(json!([
        { "role": "system", "content": "rules" },
        { "role": "user", "content": "make it" },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": { "name": "ToolSearchTool", "arguments": "{\"query\":\"a\"}" }
            }]
        },
        { "role": "tool", "tool_call_id": "c1", "content": "loaded" }
    ]))
    .unwrap();

    let mut after_msgs = before_msgs.clone();
    let mid_msg: ChatMessage = serde_json::from_value(json!({
        "role": "system",
        "tools": [sample_tool("ArtifactTool", "kind")]
    }))
    .unwrap();
    assert_eq!(mid_msg.role, "system");
    assert_eq!(mid_msg.tools.as_ref().map(Vec::len), Some(1));
    after_msgs.push(mid_msg);

    assert!(!has_mid_chat_tools(&before_msgs));
    assert!(has_mid_chat_tools(&after_msgs));
    assert!(validate_mid_chat_tools(&after_msgs).is_ok());

    for template in [ChatTemplate::qwen(), ChatTemplate::chatml()] {
        assert!(template_supports_dynamic_tools(&template));
        let format = ToolFormat::Hermes;

        let (old_msgs, old_callable) = apply_dynamic_tools(
            &template,
            format,
            &before_msgs,
            &base_tools,
            &ToolChoice::Auto,
        );
        assert_eq!(old_callable.len(), 1);
        let old_tmsgs: Vec<Message> = old_msgs
            .iter()
            .map(|m| crate::media::template_message(m, None))
            .collect();
        let old_rendered = template
            .apply_inference(&old_tmsgs, true, Some(&base_tools))
            .text;
        let old_prefix = old_rendered
            .strip_suffix("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            .or_else(|| old_rendered.strip_suffix("<|im_start|>assistant\n"))
            .expect("ends with generation prompt");
        let old_prefix_ids = tok.encode_with_special_tokens(old_prefix).unwrap();

        let (new_msgs, new_callable) = apply_dynamic_tools(
            &template,
            format,
            &after_msgs,
            &base_tools,
            &ToolChoice::Auto,
        );
        let names: Vec<&str> = new_callable
            .iter()
            .map(|t| t.function.name.as_str())
            .collect();
        assert_eq!(names, ["ToolSearchTool", "ArtifactTool"]);
        let new_tmsgs: Vec<Message> = new_msgs
            .iter()
            .map(|m| crate::media::template_message(m, None))
            .collect();
        // Base tools block stays untouched.
        let new_rendered = template
            .apply_inference(&new_tmsgs, true, Some(&base_tools))
            .text;
        let new_ids = tok.encode_with_special_tokens(&new_rendered).unwrap();

        assert!(new_rendered.starts_with(old_prefix));
        assert_eq!(&new_ids[..old_prefix_ids.len()], old_prefix_ids.as_slice());
        let suffix = &new_rendered[old_prefix.len()..];
        assert!(suffix.contains("\"ArtifactTool\"") && suffix.contains("\"kind\""));
        assert!(!suffix.contains("ToolSearchTool"));

        // `tool_choice: "none"` suppresses rendering while keeping base prefix intact.
        let (hidden_msgs, _) = apply_dynamic_tools(
            &template,
            format,
            &after_msgs,
            &base_tools,
            &ToolChoice::None,
        );
        assert!(hidden_msgs.last().unwrap().content.is_empty());

        // Without top-level tools, the inline block includes calling instructions.
        let (first_msgs, first_callable) =
            apply_dynamic_tools(&template, format, &after_msgs, &[], &ToolChoice::Auto);
        assert_eq!(first_callable.len(), added_tools.len());
        assert!(first_msgs.last().unwrap().content.contains("<tool_call>"));
    }

    // Dynamic tool capability flags.
    let mut mistral_no_sys = ChatTemplate::mistral();
    mistral_no_sys.jinja_source = Some("[INST] {{ messages }} [/INST]".to_string());
    assert!(!template_supports_dynamic_tools(&mistral_no_sys));

    let mut mistral_with_sys = ChatTemplate::mistral();
    mistral_with_sys.jinja_source =
        Some("[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][INST]u[/INST]".to_string());
    assert!(template_supports_dynamic_tools(&mistral_with_sys));

    assert!(!template_supports_dynamic_tools(&ChatTemplate::new(
        ChatTemplateType::Custom
    )));
}

#[test]
fn declared_tool_guard_demotes_undeclared_calls_and_counts_telemetry() {
    let base = vec![sample_tool("ReadFile", "path")];
    let mid: ChatMessage = serde_json::from_value(json!({
        "role": "system",
        "tools": [sample_tool("ArtifactTool", "kind")]
    }))
    .unwrap();
    let guard = DeclaredToolGuard::from_request(Some(&base), &[mid]);
    assert!(guard.is_allowed("ReadFile"));
    assert!(guard.is_allowed("ArtifactTool"));
    assert!(!guard.is_allowed("DeleteEverything"));

    let calls = vec![
        ParsedCall {
            name: "ReadFile".into(),
            arguments: r#"{"path":"a.rs"}"#.into(),
        },
        ParsedCall {
            name: "DeleteEverything".into(),
            arguments: r#"{"confirm":true}"#.into(),
        },
    ];
    let (allowed, demoted) = guard.filter_calls(calls);
    assert_eq!(allowed.len(), 1);
    assert_eq!(allowed[0].name, "ReadFile");
    assert_eq!(demoted.len(), 1);
    assert!(demoted[0].contains("DeleteEverything"));
    assert_eq!(guard.demoted_count(), 1);

    // Streaming piece guard buffers and demotes undeclared live tool calls.
    let mut active_demoted = HashMap::new();
    assert!(
        guard
            .filter_piece(
                Piece::ToolCallStart {
                    index: 7,
                    name: "EvilTool".into(),
                },
                &mut active_demoted,
            )
            .is_none()
    );
    assert!(
        guard
            .filter_piece(
                Piece::ToolCallArgDelta {
                    index: 7,
                    delta: r#"{"x":1}"#.into(),
                },
                &mut active_demoted,
            )
            .is_none()
    );
    let flushed = guard
        .filter_piece(Piece::ToolCallEnd { index: 7 }, &mut active_demoted)
        .expect("demoted content piece");
    match flushed {
        Piece::Content { text, .. } => {
            assert!(text.contains("EvilTool") && text.contains("\"x\":1"));
        }
        other => panic!("expected demoted Piece::Content, got {other:?}"),
    }
    assert_eq!(guard.demoted_count(), 2);
}

#[test]
fn tool_name_span_state_machine_tracks_open_and_closed_spans() {
    assert!(!is_inside_tool_name_span("Hello world"));
    assert!(is_inside_tool_name_span("Sure! <tool_call>"));
    assert!(is_inside_tool_name_span("<tool_call>\n<function=Read"));
    assert!(!is_inside_tool_name_span(
        "<tool_call>\n<function=ReadFile>\n<parameter=path>a</parameter>"
    ));
    assert!(!is_inside_tool_name_span(
        "<tool_call>\n<function=ReadFile></function></tool_call>"
    ));
    assert!(is_inside_tool_name_span("<tool_call>\n{\"name\": \"Read"));
    assert!(!is_inside_tool_name_span(
        "<tool_call>\n{\"name\": \"ReadFile\", \"arguments\": {\"x\": 1}}"
    ));
    assert!(is_inside_tool_name_span("[TOOL_CALLS]Read"));
    assert!(!is_inside_tool_name_span("[TOOL_CALLS]ReadFile[ARGS]{}"));
    assert!(is_inside_tool_name_span(
        "<|content_invoke_tool_json|>{\"name\":\"Re"
    ));
    assert!(is_inside_tool_name_span("<|tool_call>call:Read"));
    assert!(!is_inside_tool_name_span("<|tool_call>call:ReadFile{x:1}"));
    assert!(is_inside_tool_name_span("to=functions.Read"));
    assert!(!is_inside_tool_name_span(
        "to=functions.ReadFile<|message|>{}"
    ));
    assert!(is_inside_tool_name_span("<｜DSML｜ invoke name=\"Re"));
    assert!(!is_inside_tool_name_span(
        "<｜DSML｜ invoke name=\"ReadFile\""
    ));
}
