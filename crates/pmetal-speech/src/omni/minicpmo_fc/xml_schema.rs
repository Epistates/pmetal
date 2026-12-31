use super::*;

/// Wire serialization format for tool calls inside `<tool_call>...</tool_call>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FcToolFormat {
    /// MiniCPM4 schema-guided XML (`<function name="..."><param name="...">...</param></function>`).
    #[default]
    MiniCpm4Xml,
    /// OpenAI JSON (`{"name": "...", "arguments": {...}}`).
    OpenAiJson,
}

/// Function signature inside an OpenAI-compatible [`FcToolDef`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FcFunctionDef {
    /// Function name.
    pub name: String,
    /// Optional human-readable description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema describing the function parameters object.
    #[serde(default)]
    pub parameters: Value,
    /// Optional strict-mode indicator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// OpenAI-compatible function tool definition.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FcToolDef {
    /// Tool type (typically `"function"`).
    #[serde(rename = "type", default = "default_function_type")]
    pub tool_type: String,
    /// Function definition payload.
    pub function: FcFunctionDef,
}

pub(super) fn default_function_type() -> String {
    "function".to_string()
}

/// Serialized/deserialized function call.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FcToolCall {
    /// Call identifier (may be empty prior to assignment).
    pub id: String,
    /// Target function name.
    pub name: String,
    /// Parsed JSON object of arguments.
    pub arguments: Value,
}

/// Outcome of attempting to parse a raw `<tool_call>` wire string against tool definitions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParsedFcToolCall {
    /// Raw wire string emitted between `<tool_call>` and `</tool_call>`.
    pub wire: String,
    /// Extracted function name, if identified.
    pub name: Option<String>,
    /// Cast JSON argument object on success.
    pub arguments: Option<Value>,
    /// Diagnostic error string on failure.
    pub error: Option<String>,
}

/// Render the verbatim `<tools>...</tools>` system-prompt block matching `fc_protocol.py`.
pub fn render_tool_system_block(tools: &[FcToolDef], format: FcToolFormat) -> Result<String> {
    if tools.is_empty() {
        return Ok(String::new());
    }
    let defs_json = serde_json::to_string(tools)
        .map_err(|e| SpeechError::Config(format!("serialize tool definitions: {e}")))?;
    let guidelines = match format {
        FcToolFormat::MiniCpm4Xml => {
            "\nTool usage guidelines:\n\
             - You may call zero or more functions. If no function calls are needed, \
             just answer normally and do not include any <function ... </function>.\n\
             - When calling a function, return an XML object within <function ... </function> using:\n\
             <function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n\
             - param-value may be multi-line. If it contains <, & or newline characters, \
             wrap it in a CDATA block: \
             <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>"
        }
        FcToolFormat::OpenAiJson => {
            "\nTool usage guidelines:\n\
             - You may call zero or more functions. If no function calls are needed, \
             just answer normally.\n\
             - When calling a function, respond with a JSON object containing \
             \"name\" and \"arguments\" fields."
        }
    };
    Ok(format!(
        "You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n{defs_json}\n</tools>\n{guidelines}"
    ))
}

pub(super) fn escape_xml_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

pub(super) fn escape_xml_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '\r' => out.push_str("&#13;"),
            _ => out.push(ch),
        }
    }
    out
}

pub(super) fn encode_xml_body(text: &str) -> String {
    if text.contains('\r') || text.contains("]]>") {
        escape_xml_text(text)
    } else if text.contains('<') || text.contains('&') || text.contains('\n') {
        format!("<![CDATA[{text}]]>")
    } else {
        text.to_string()
    }
}

pub(super) fn has_illegal_xml_char(text: &str) -> bool {
    text.chars().any(|ch| {
        let cp = ch as u32;
        !matches!(cp, 0x09 | 0x0A | 0x0D | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
    })
}

/// Serialize a structured [`FcToolCall`] into MiniCPM4 XML or OpenAI JSON wire format.
pub fn serialize_tool_call(call: &FcToolCall, format: FcToolFormat) -> Result<String> {
    match format {
        FcToolFormat::OpenAiJson => serde_json::to_string(&serde_json::json!({
            "name": call.name,
            "arguments": call.arguments,
        }))
        .map_err(|e| SpeechError::Config(format!("serialize JSON tool call: {e}"))),
        FcToolFormat::MiniCpm4Xml => {
            if has_illegal_xml_char(&call.name) {
                return Err(SpeechError::Config(format!(
                    "function name contains illegal XML characters: {:?}",
                    call.name
                )));
            }
            let obj = call.arguments.as_object().ok_or_else(|| {
                SpeechError::Config("tool call arguments must be a JSON object".into())
            })?;
            let mut out = format!("<function name=\"{}\">", escape_xml_attr(&call.name));
            for (pname, val) in obj {
                if has_illegal_xml_char(pname) {
                    return Err(SpeechError::Config(format!(
                        "param name contains illegal XML characters: {pname:?}"
                    )));
                }
                let text = match val {
                    Value::String(s) => s.clone(),
                    other => serde_json::to_string(other).map_err(|e| {
                        SpeechError::Config(format!("serialize param {pname}: {e}"))
                    })?,
                };
                if has_illegal_xml_char(&text) {
                    return Err(SpeechError::Config(format!(
                        "param {pname:?} contains illegal XML characters"
                    )));
                }
                out.push_str(&format!(
                    "<param name=\"{}\">{}</param>",
                    escape_xml_attr(pname),
                    encode_xml_body(&text)
                ));
            }
            out.push_str("</function>");
            Ok(out)
        }
    }
}

pub(super) fn unescape_xml_entities(input: &str) -> Result<String> {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let semi = after
            .find(';')
            .ok_or_else(|| SpeechError::Config("unterminated XML entity reference".into()))?;
        let ent = &after[..semi];
        match ent {
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "amp" => out.push('&'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            s if s.starts_with("#x") || s.starts_with("#X") => {
                let code = u32::from_str_radix(&s[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or_else(|| SpeechError::Config(format!("invalid hex XML entity &{s};")))?;
                out.push(code);
            }
            s if s.starts_with('#') => {
                let code = s[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or_else(|| SpeechError::Config(format!("invalid XML entity &{s};")))?;
                out.push(code);
            }
            other => {
                return Err(SpeechError::Config(format!(
                    "unknown XML entity reference &{other};"
                )));
            }
        }
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

pub(super) fn parse_name_attr(attrs: &str, tag: &str) -> Result<String> {
    let trimmed = attrs.trim();
    let Some(idx) = trimmed.find("name=") else {
        return Err(SpeechError::Config(format!(
            "<{tag}> is missing the name attribute"
        )));
    };
    let after = trimmed[idx + 5..].trim_start();
    let mut chars = after.chars();
    let quote = chars
        .next()
        .filter(|&c| c == '"' || c == '\'')
        .ok_or_else(|| SpeechError::Config(format!("<{tag}> name attribute must be quoted")))?;
    let body = &after[1..];
    let end = body.find(quote).ok_or_else(|| {
        SpeechError::Config(format!("<{tag}> name attribute is missing closing quote"))
    })?;
    unescape_xml_entities(&body[..end])
}

pub(super) type ParsedXmlToolCall = (String, Vec<(String, Option<String>)>);

pub(super) fn parse_xml_tool_call(wire: &str) -> Result<ParsedXmlToolCall> {
    let s = wire.trim();
    if !s.starts_with("<function") {
        return Err(SpeechError::Config(
            "tool call root tag must be <function>".into(),
        ));
    }
    let open_end = s
        .find('>')
        .ok_or_else(|| SpeechError::Config("unterminated <function> opening tag".into()))?;
    let fn_attrs = &s["<function".len()..open_end];
    if !fn_attrs.is_empty() && !fn_attrs.starts_with(|c: char| c.is_ascii_whitespace()) {
        return Err(SpeechError::Config(
            "tool call root tag must be <function>".into(),
        ));
    }
    let fn_name = parse_name_attr(fn_attrs, "function")?;
    let after_open = &s[open_end + 1..];
    let Some(inner) = after_open.strip_suffix("</function>") else {
        return Err(SpeechError::Config(
            "tool call is missing closing </function> tag".into(),
        ));
    };

    let mut params = Vec::new();
    let mut rest = inner.trim();
    while !rest.is_empty() {
        if !rest.starts_with("<param") {
            return Err(SpeechError::Config(
                "only <param> elements are allowed inside <function>".into(),
            ));
        }
        let p_open_end = rest
            .find('>')
            .ok_or_else(|| SpeechError::Config("unterminated <param> opening tag".into()))?;
        let p_header = &rest["<param".len()..p_open_end];
        let self_closing = p_header.trim_end().ends_with('/');
        let p_attrs = if self_closing {
            p_header.trim_end().trim_end_matches('/')
        } else {
            p_header
        };
        let p_name = parse_name_attr(p_attrs, "param")?;
        if self_closing {
            params.push((p_name, None));
            rest = rest[p_open_end + 1..].trim();
            continue;
        }
        let mut cursor = &rest[p_open_end + 1..];
        let mut text = String::new();
        let mut saw_content = false;
        loop {
            if let Some(after_cdata) = cursor.strip_prefix("<![CDATA[") {
                let end = after_cdata.find("]]>").ok_or_else(|| {
                    SpeechError::Config("unterminated CDATA block inside <param>".into())
                })?;
                text.push_str(&after_cdata[..end]);
                saw_content = true;
                cursor = &after_cdata[end + 3..];
            } else if let Some(after_close) = cursor.strip_prefix("</param>") {
                let val = if saw_content || !text.is_empty() {
                    Some(text)
                } else {
                    None
                };
                params.push((p_name, val));
                rest = after_close.trim();
                break;
            } else {
                let next_cdata = cursor.find("<![CDATA[").unwrap_or(cursor.len());
                let next_close = cursor.find("</param>").ok_or_else(|| {
                    SpeechError::Config(format!("missing </param> for parameter {p_name:?}"))
                })?;
                let chunk_end = next_cdata.min(next_close);
                if chunk_end > 0 {
                    let unescaped = unescape_xml_entities(&cursor[..chunk_end])?;
                    if !unescaped.is_empty() {
                        saw_content = true;
                    }
                    text.push_str(&unescaped);
                }
                cursor = &cursor[chunk_end..];
            }
        }
    }
    Ok((fn_name, params))
}

pub(super) fn decode_json_pointer_part(part: &str) -> String {
    part.replace("~1", "/").replace("~0", "~")
}

pub(super) fn resolve_local_ref<'a>(
    root: &'a Value,
    reference: &str,
    path: &str,
) -> Result<&'a Value> {
    let pointer = reference.strip_prefix("#/").ok_or_else(|| {
        SpeechError::Config(format!(
            "$ref at '{path}' only supports local JSON pointers, got {reference:?}"
        ))
    })?;
    let mut node = root;
    for raw in pointer.split('/') {
        let part = decode_json_pointer_part(raw);
        node = node.get(&part).ok_or_else(|| {
            SpeechError::Config(format!("cannot resolve $ref {reference:?} at '{path}'"))
        })?;
    }
    if !node.is_object() {
        return Err(SpeechError::Config(format!(
            "$ref {reference:?} at '{path}' does not point to a schema object"
        )));
    }
    Ok(node)
}

pub(super) fn cast_single_type(text: &str, ty: &str, path: &str) -> Result<Value> {
    match ty {
        "null" => {
            if text == "null" {
                Ok(Value::Null)
            } else {
                Err(SpeechError::Config(format!(
                    "'{path}' expected null, got {text:?}"
                )))
            }
        }
        "string" => Ok(Value::String(text.to_string())),
        "boolean" => match text {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            _ => Err(SpeechError::Config(format!(
                "'{path}' expected boolean ('true'/'false'), got {text:?}"
            ))),
        },
        "integer" => text
            .parse::<i64>()
            .map(|n| Value::Number(n.into()))
            .map_err(|e| {
                SpeechError::Config(format!("'{path}' expected integer, got {text:?}: {e}"))
            }),
        "number" => {
            let val: Value = serde_json::from_str(text).map_err(|e| {
                SpeechError::Config(format!("'{path}' expected number, got {text:?}: {e}"))
            })?;
            if val.is_number() {
                Ok(val)
            } else {
                Err(SpeechError::Config(format!(
                    "'{path}' expected number, got {val}"
                )))
            }
        }
        "array" => {
            let val: Value = serde_json::from_str(text)
                .map_err(|e| SpeechError::Config(format!("'{path}' expected JSON array: {e}")))?;
            if val.is_array() {
                Ok(val)
            } else {
                Err(SpeechError::Config(format!(
                    "'{path}' expected array, got {val}"
                )))
            }
        }
        "object" => {
            let val: Value = serde_json::from_str(text)
                .map_err(|e| SpeechError::Config(format!("'{path}' expected JSON object: {e}")))?;
            if val.is_object() {
                Ok(val)
            } else {
                Err(SpeechError::Config(format!(
                    "'{path}' expected object, got {val}"
                )))
            }
        }
        other => Err(SpeechError::Config(format!(
            "invalid JSON Schema type {other:?} at '{path}'"
        ))),
    }
}

/// Schema-guided value casting matching `fc_protocol.cast_by_schema`.
pub fn cast_by_schema(text: Option<&str>, schema: &Value, root_schema: &Value) -> Result<Value> {
    let mut seen = Vec::new();
    cast_by_schema_inner(text, schema, root_schema, "/", &mut seen)
}

pub(super) fn cast_by_schema_inner(
    text: Option<&str>,
    schema: &Value,
    root_schema: &Value,
    path: &str,
    seen_refs: &mut Vec<String>,
) -> Result<Value> {
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        if seen_refs.iter().any(|r| r == reference) {
            return Err(SpeechError::Config(format!(
                "circular $ref {reference:?} at '{path}'"
            )));
        }
        let resolved = resolve_local_ref(root_schema, reference, path)?;
        seen_refs.push(reference.to_string());
        let res = cast_by_schema_inner(text, resolved, root_schema, path, seen_refs);
        seen_refs.pop();
        return res;
    }

    if let Some(subs) = schema
        .get("anyOf")
        .or_else(|| schema.get("oneOf"))
        .and_then(Value::as_array)
    {
        let mut last_err = None;
        for (i, sub) in subs.iter().enumerate() {
            match cast_by_schema_inner(
                text,
                sub,
                root_schema,
                &format!("{path}/anyOf/{i}"),
                seen_refs,
            ) {
                Ok(val) => return Ok(val),
                Err(e) => last_err = Some(e),
            }
        }
        return Err(last_err.unwrap_or_else(|| {
            SpeechError::Config(format!("all anyOf/oneOf branches failed at '{path}'"))
        }));
    }

    let types: Vec<&str> = match schema.get("type") {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(arr)) => arr.iter().filter_map(Value::as_str).collect(),
        _ => {
            return Err(SpeechError::Config(format!(
                "missing schema type at '{path}'"
            )));
        }
    };

    let Some(raw) = text else {
        if types.contains(&"null") {
            return Ok(Value::Null);
        }
        if types.contains(&"string") {
            return Ok(Value::String(String::new()));
        }
        return Err(SpeechError::Config(format!(
            "empty element at '{path}' not allowed for types {types:?}"
        )));
    };
    if raw == "null" && types.contains(&"null") {
        return Ok(Value::Null);
    }

    let mut last_err = None;
    for ty in &types {
        match cast_single_type(raw, ty, path) {
            Ok(v) => return Ok(v),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.unwrap_or_else(|| {
        SpeechError::Config(format!("value {raw:?} at '{path}' did not match {types:?}"))
    }))
}

/// Deserialize a raw `<tool_call>` wire string strictly against `definition`.
pub fn deserialize_tool_call(
    wire: &str,
    definition: &FcToolDef,
    format: FcToolFormat,
) -> Result<FcToolCall> {
    match format {
        FcToolFormat::OpenAiJson => {
            let val: Value = serde_json::from_str(wire)
                .map_err(|e| SpeechError::Config(format!("tool call is not valid JSON: {e}")))?;
            let obj = val.as_object().ok_or_else(|| {
                SpeechError::Config("tool call top level must be a JSON object".into())
            })?;
            let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                SpeechError::Config("JSON tool call missing string 'name'".into())
            })?;
            if name != definition.function.name {
                return Err(SpeechError::Config(format!(
                    "tool call name {name:?} does not match definition {:?}",
                    definition.function.name
                )));
            }
            let args = obj
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            if !args.is_object() {
                return Err(SpeechError::Config(
                    "JSON tool call 'arguments' must be an object".into(),
                ));
            }
            Ok(FcToolCall {
                id: String::new(),
                name: name.to_string(),
                arguments: args,
            })
        }
        FcToolFormat::MiniCpm4Xml => {
            let (fn_name, params) = parse_xml_tool_call(wire)?;
            if fn_name != definition.function.name {
                return Err(SpeechError::Config(format!(
                    "tool call name {fn_name:?} does not match definition {:?}",
                    definition.function.name
                )));
            }
            let root_schema = &definition.function.parameters;
            let properties = root_schema.get("properties").and_then(Value::as_object);
            let mut args = Map::new();
            for (pname, raw_val) in params {
                let prop_schema = properties.and_then(|p| p.get(&pname)).ok_or_else(|| {
                    SpeechError::Config(format!(
                        "<param name={pname:?}> is not defined on tool {fn_name:?}"
                    ))
                })?;
                let cast = cast_by_schema(raw_val.as_deref(), prop_schema, root_schema)?;
                args.insert(pname, cast);
            }
            Ok(FcToolCall {
                id: String::new(),
                name: fn_name,
                arguments: Value::Object(args),
            })
        }
    }
}

pub(super) fn extract_wire_tool_name(wire: &str) -> Option<String> {
    if let Some(idx) = wire.find("name=\"") {
        let rest = &wire[idx + 6..];
        let end = rest.find('"')?;
        return Some(rest[..end].to_string());
    }
    if let Ok(val) = serde_json::from_str::<Value>(wire)
        && let Some(name) = val.get("name").and_then(Value::as_str)
    {
        return Some(name.to_string());
    }
    None
}

/// Deserialize a raw tool call wire string against a list of candidate definitions,
/// capturing any error in [`ParsedFcToolCall::error`] rather than aborting the unit.
pub fn safe_deserialize_tool_call(
    wire: &str,
    definitions: &[FcToolDef],
    format: FcToolFormat,
) -> ParsedFcToolCall {
    let mut out = ParsedFcToolCall {
        wire: wire.to_string(),
        name: None,
        arguments: None,
        error: None,
    };
    if definitions.is_empty() {
        out.error = Some("no tool definition available to deserialize".into());
        return out;
    }
    let def = if let Some(target) = extract_wire_tool_name(wire) {
        out.name = Some(target.clone());
        match definitions.iter().find(|d| d.function.name == target) {
            Some(d) => d,
            None => {
                out.error = Some(format!(
                    "tool {target:?} is not in the provided tool definitions"
                ));
                return out;
            }
        }
    } else if definitions.len() == 1 {
        &definitions[0]
    } else {
        out.error =
            Some("tool call wire has no parsable name and multiple tool definitions exist".into());
        return out;
    };
    match deserialize_tool_call(wire, def, format) {
        Ok(call) => {
            out.name = Some(call.name);
            out.arguments = Some(call.arguments);
        }
        Err(e) => {
            out.error = Some(e.to_string());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Protocol FSM & Constrained Decoding (`fc_protocol.py`)
// ---------------------------------------------------------------------------
