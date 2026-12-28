//! Raw document ingestion and conversion into fine-tuning / pretraining JSONL datasets.
//!
//! Converts local `.txt`, `.md`, `.pdf`, `.html`, `.csv`, `.json`, `.yaml`, and
//! `.docx`/`.rtf` files into clean training JSONL in one of three layouts:
//!
//! - [`DatasetRecipeMode::SectionQa`] — instruction/chat pairs (`messages`)
//!   grounded in each chunk and its heading/filename.
//! - [`DatasetRecipeMode::PretrainText`] — plain `{"text": "..."}` records for
//!   continued pretraining.
//! - [`DatasetRecipeMode::PromptCompletion`] — `{"prompt": "...", "completion": "..."}`
//!   records.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use flate2::read::{DeflateDecoder, ZlibDecoder};
use pmetal_core::{PMetalError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Maximum single document size read into memory (64 MiB).
const MAX_DOC_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum PDF stream decompressed size (16 MiB per stream).
const MAX_PDF_STREAM_BYTES: usize = 16 * 1024 * 1024;
/// Cumulative PDF stream decompression budget per document (64 MiB total).
const MAX_PDF_TOTAL_BYTES: usize = 64 * 1024 * 1024;

/// Detected container format of an input document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum DocFormat {
    /// Plain UTF-8 text (`.txt`, `.log`, `.rst`).
    Text,
    /// Markdown (`.md`, `.markdown`, `.mdx`).
    Markdown,
    /// PDF document (`.pdf`).
    Pdf,
    /// HTML document (`.html`, `.htm`).
    Html,
    /// CSV/TSV spreadsheet.
    Csv,
    /// JSON / JSONL document.
    Json,
    /// YAML document (`.yaml`, `.yml`).
    Yaml,
    /// Rich text or Word document (`.docx`, `.doc`, `.rtf`, `.odt`).
    DocxRtf,
}

impl DocFormat {
    /// Detect document format from a file extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        Some(match ext.as_str() {
            "txt" | "text" | "log" | "rst" => Self::Text,
            "md" | "markdown" | "mdx" => Self::Markdown,
            "pdf" => Self::Pdf,
            "html" | "htm" | "xhtml" => Self::Html,
            "csv" | "tsv" => Self::Csv,
            "json" | "jsonl" => Self::Json,
            "yaml" | "yml" => Self::Yaml,
            "docx" | "doc" | "rtf" | "odt" => Self::DocxRtf,
            _ => return None,
        })
    }
}

/// Output JSONL row format generated from extracted document chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum DatasetRecipeMode {
    /// Chat Q&A pairs (`{"messages": [{"role":"user",...}, {"role":"assistant",...}]}`).
    #[default]
    SectionQa,
    /// Plain text chunks (`{"text": "..."}`) for continued pretraining.
    PretrainText,
    /// Prompt/completion pairs (`{"prompt": "...", "completion": "..."}`).
    PromptCompletion,
    /// LLM-synthesized grounded Q&A pairs (`{"messages": [{"role":"user",...}, {"role":"assistant",...}]}`).
    SyntheticQa,
    /// LLM-synthesized reasoning traces (`<think>...</think>` + final answer) in ChatML.
    SyntheticReasoning,
}

/// Options controlling document chunking and JSONL recipe generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocIngestOptions {
    /// Target output dataset layout.
    pub mode: DatasetRecipeMode,
    /// Maximum target characters per chunk (clamped to `256..=16_384`).
    pub chunk_chars: usize,
    /// Overlap characters carried between consecutive chunks of the same section.
    pub overlap_chars: usize,
    /// Optional domain or topic hint embedded into generated Q&A prompts.
    pub topic_hint: Option<String>,
}

impl Default for DocIngestOptions {
    fn default() -> Self {
        Self {
            mode: DatasetRecipeMode::SectionQa,
            chunk_chars: 1800,
            overlap_chars: 150,
            topic_hint: None,
        }
    }
}

/// A single extracted text chunk with an optional section heading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextChunk {
    /// Nearest preceding Markdown or structural heading, when known.
    pub heading: Option<String>,
    /// Extracted chunk body text.
    pub text: String,
}

/// Summary returned after writing a JSONL dataset with [`build_jsonl_from_documents`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocIngestReport {
    /// Destination JSONL file path.
    pub output_path: String,
    /// Number of input files successfully processed.
    pub files_processed: usize,
    /// Total JSONL rows written.
    pub rows_written: usize,
    /// Approximate token count across all emitted chunks (`chars / 4`).
    pub approx_tokens: usize,
    /// Preview of up to 5 emitted rows.
    pub sample_rows: Vec<Value>,
}

/// Extract clean text from a single document file.
pub fn extract_document_text(path: &Path) -> Result<(DocFormat, String)> {
    let format = DocFormat::from_path(path).ok_or_else(|| {
        PMetalError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Unsupported document extension: {}", path.display()),
        ))
    })?;
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() {
        return Err(PMetalError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Not a regular file: {}", path.display()),
        )));
    }
    if meta.len() > MAX_DOC_BYTES {
        return Err(PMetalError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "Document exceeds 64 MiB limit ({} bytes): {}",
                meta.len(),
                path.display()
            ),
        )));
    }

    let text = match format {
        DocFormat::Text
        | DocFormat::Markdown
        | DocFormat::Csv
        | DocFormat::Json
        | DocFormat::Yaml => std::fs::read_to_string(path)?,
        DocFormat::Html => {
            let raw = std::fs::read_to_string(path)?;
            strip_html_basic(&raw)
        }
        DocFormat::Pdf => {
            let bytes = std::fs::read(path)?;
            let extracted = extract_pdf_text(&bytes);
            if !extracted.trim().is_empty() {
                extracted
            } else {
                extract_pdf_via_pdftotext(path).unwrap_or(extracted)
            }
        }
        DocFormat::DocxRtf => extract_with_textutil(path)?,
    };

    Ok((format, text))
}

fn find_trusted_binary(name: &str) -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    const TRUSTED_DIRS: &[&str] = &["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"];
    #[cfg(not(target_os = "macos"))]
    const TRUSTED_DIRS: &[&str] = &["/usr/local/bin", "/usr/bin", "/bin"];

    for dir in TRUSTED_DIRS {
        let candidate = Path::new(dir).join(name);
        if let Ok(meta) = std::fs::metadata(&candidate)
            && meta.is_file()
        {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if meta.permissions().mode() & 0o111 == 0 {
                    continue;
                }
            }
            return Some(candidate);
        }
    }
    None
}

fn extract_pdf_via_pdftotext(path: &Path) -> Option<String> {
    let bin = find_trusted_binary("pdftotext")?;
    let out = Command::new(bin)
        .arg("--")
        .arg(path)
        .arg("-")
        .output()
        .ok()?;
    if out.status.success() {
        let s = String::from_utf8_lossy(&out.stdout).into_owned();
        if !s.trim().is_empty() {
            return Some(s);
        }
    }
    None
}

fn extract_with_textutil(path: &Path) -> Result<String> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("/usr/bin/textutil")
            .args(["-convert", "txt", "-stdout", "--"])
            .arg(path)
            .output()?;
        if !out.status.success() {
            return Err(PMetalError::Io(std::io::Error::other(format!(
                "textutil failed on {}: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ))));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        Err(PMetalError::Io(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "DOCX/RTF extraction via textutil is only supported on macOS",
        )))
    }
}

/// Strip HTML tags, scripts, styles, and common entities into plain text.
pub fn strip_html_basic(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut no_scripts = String::with_capacity(html.len());
    let mut pos = 0usize;
    while pos < html.len() {
        let Some(rel) = lower[pos..].find('<') else {
            no_scripts.push_str(&html[pos..]);
            break;
        };
        let start = pos + rel;
        no_scripts.push_str(&html[pos..start]);
        let rest = &lower[start + 1..];
        let skip_tag = ["script", "style", "noscript", "svg"]
            .into_iter()
            .find(|t| {
                rest.strip_prefix(t)
                    .is_some_and(|a| a.starts_with('>') || a.starts_with(char::is_whitespace))
            });
        if let Some(tag) = skip_tag {
            let end_pat = format!("</{tag}>");
            if let Some(rel_end) = lower[start..].find(&end_pat) {
                pos = start + rel_end + end_pat.len();
                continue;
            }
            break;
        }
        if let Some(gt) = html[start..].find('>') {
            no_scripts.push('\n');
            pos = start + gt + 1;
        } else {
            break;
        }
    }
    no_scripts
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Pure-Rust PDF text extractor: decompresses `/FlateDecode` streams and reads
/// `Tj`/`TJ` text operators inside `BT ... ET` blocks.
pub fn extract_pdf_text(bytes: &[u8]) -> String {
    extract_pdf_text_with_limit(bytes, MAX_PDF_TOTAL_BYTES)
}

fn extract_pdf_text_with_limit(bytes: &[u8], total_budget: usize) -> String {
    let mut pieces = Vec::new();
    let mut pos = 0usize;
    let mut remaining_budget = total_budget;

    while let Some(rel) = find_subslice(&bytes[pos..], b"stream") {
        let kw = pos + rel;
        // Look back slightly to inspect the stream dictionary for FlateDecode.
        let dict_start = kw.saturating_sub(512);
        let dict_slice = &bytes[dict_start..kw];
        let is_flate = find_subslice(dict_slice, b"/FlateDecode").is_some();

        let mut data_start = kw + b"stream".len();
        if bytes.get(data_start) == Some(&b'\r') {
            data_start += 1;
        }
        if bytes.get(data_start) == Some(&b'\n') {
            data_start += 1;
        } else {
            // Not a real PDF stream delimiter; advance past keyword.
            pos = kw + b"stream".len();
            continue;
        }

        let Some(end_rel) = find_subslice(&bytes[data_start..], b"endstream") else {
            break;
        };
        if remaining_budget == 0 {
            tracing::warn!(
                limit = total_budget,
                "PDF cumulative decompression budget exhausted; stopping stream extraction"
            );
            break;
        }
        let stream_limit = MAX_PDF_STREAM_BYTES.min(remaining_budget);
        let raw_stream = &bytes[data_start..data_start + end_rel];
        let content_bytes = if is_flate {
            match decompress_pdf_stream(raw_stream, stream_limit) {
                Some(decompressed) => {
                    remaining_budget = remaining_budget.saturating_sub(decompressed.len());
                    decompressed
                }
                None => {
                    let capped_len = raw_stream.len().min(stream_limit);
                    remaining_budget = remaining_budget.saturating_sub(capped_len);
                    raw_stream[..capped_len].to_vec()
                }
            }
        } else {
            let capped_len = raw_stream.len().min(stream_limit);
            remaining_budget = remaining_budget.saturating_sub(capped_len);
            raw_stream[..capped_len].to_vec()
        };

        let extracted = extract_pdf_bt_et(&content_bytes);
        if !extracted.trim().is_empty() {
            pieces.push(extracted);
        }
        pos = data_start + end_rel + b"endstream".len();
    }

    if pieces.is_empty() {
        // Uncompressed inline content fallback (synthetic minimal PDFs).
        let fallback = extract_pdf_bt_et(bytes);
        if !fallback.trim().is_empty() {
            return fallback;
        }
    }

    pieces.join("\n\n")
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn decompress_pdf_stream(raw: &[u8], max_bytes: usize) -> Option<Vec<u8>> {
    if max_bytes == 0 {
        return None;
    }
    let mut out = Vec::new();
    let mut z = ZlibDecoder::new(raw).take(max_bytes as u64);
    if z.read_to_end(&mut out).is_ok() && !out.is_empty() {
        return Some(out);
    }
    out.clear();
    let mut d = DeflateDecoder::new(raw).take(max_bytes as u64);
    if d.read_to_end(&mut out).is_ok() && !out.is_empty() {
        return Some(out);
    }
    None
}

fn extract_pdf_bt_et(content: &[u8]) -> String {
    let text = String::from_utf8_lossy(content);
    let mut out = String::new();
    let mut pos = 0usize;

    while let Some(bt_rel) = text[pos..].find("BT") {
        let bt = pos + bt_rel;
        let valid_before = bt == 0 || text.as_bytes()[bt - 1].is_ascii_whitespace();
        let valid_after = text
            .as_bytes()
            .get(bt + 2)
            .is_none_or(|b| b.is_ascii_whitespace());
        if !valid_before || !valid_after {
            pos = bt + 2;
            continue;
        }
        let body_start = bt + 2;
        let block_end = text[body_start..]
            .find("ET")
            .map_or(text.len(), |e| body_start + e);
        let block = &text[body_start..block_end];
        parse_pdf_text_block(block, &mut out);
        if !out.ends_with('\n') && !out.is_empty() {
            out.push('\n');
        }
        pos = (block_end + 2).min(text.len());
    }
    out.lines()
        .map(str::trim_end)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn parse_pdf_text_block(block: &str, out: &mut String) {
    let bytes = block.as_bytes();
    let mut i = 0usize;
    let mut last_string = String::new();
    let mut in_array = false;

    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                let (s, next) = read_pdf_literal_string(bytes, i + 1);
                if in_array {
                    out.push_str(&s);
                } else {
                    last_string = s;
                }
                i = next;
            }
            b'[' => {
                in_array = true;
                i += 1;
            }
            b']' => {
                in_array = false;
                i += 1;
            }
            b'T' if !in_array => {
                if bytes.get(i + 1) == Some(&b'j') && !last_string.is_empty() {
                    out.push_str(&last_string);
                    last_string.clear();
                    i += 2;
                } else if matches!(bytes.get(i + 1), Some(b'd' | b'D' | b'*' | b'L')) {
                    if !out.ends_with(['\n', ' ']) && !out.is_empty() {
                        out.push(' ');
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            b'\'' | b'"' if !in_array => {
                if !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                }
                if !last_string.is_empty() {
                    out.push_str(&last_string);
                    last_string.clear();
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
}

fn read_pdf_literal_string(bytes: &[u8], mut i: usize) -> (String, usize) {
    let mut raw = Vec::new();
    let mut depth = 1usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'n' => raw.push(b'\n'),
                b'r' => raw.push(b'\r'),
                b't' => raw.push(b'\t'),
                b'b' => raw.push(0x08),
                b'f' => raw.push(0x0c),
                b'(' | b')' | b'\\' => raw.push(bytes[i]),
                d @ b'0'..=b'7' => {
                    let mut oct = d - b'0';
                    for _ in 0..2 {
                        if let Some(&nd) = bytes.get(i + 1).filter(|c| (b'0'..=b'7').contains(c)) {
                            oct = oct.wrapping_mul(8).wrapping_add(nd - b'0');
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    raw.push(oct);
                }
                other => raw.push(other),
            }
            i += 1;
            continue;
        }
        if b == b'(' {
            depth += 1;
            raw.push(b);
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                i += 1;
                break;
            }
            raw.push(b);
        } else {
            raw.push(b);
        }
        i += 1;
    }
    let decoded = if raw.starts_with(&[0xfe, 0xff]) && raw.len() >= 4 {
        let u16s: Vec<u16> = raw[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_be_bytes(c))
            .collect();
        String::from_utf16_lossy(&u16s)
    } else {
        String::from_utf8_lossy(&raw).into_owned()
    };
    (decoded, i)
}

/// Split `text` into heading-aware chunks capped at `chunk_chars` with
/// `overlap_chars` context overlap between split pieces.
pub fn chunk_text(text: &str, chunk_chars: usize, overlap_chars: usize) -> Vec<TextChunk> {
    let chunk_cap = chunk_chars.clamp(256, 16_384);
    let overlap = overlap_chars.min(chunk_cap / 2);

    let mut sections: Vec<(Option<String>, Vec<String>)> = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut current_paras: Vec<String> = Vec::new();
    let mut para_buf = String::new();

    let flush_para = |buf: &mut String, paras: &mut Vec<String>| {
        let t = buf.trim();
        if !t.is_empty() {
            paras.push(t.to_owned());
        }
        buf.clear();
    };

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(heading_text) = parse_markdown_heading(trimmed) {
            flush_para(&mut para_buf, &mut current_paras);
            if !current_paras.is_empty() {
                sections.push((current_heading.take(), std::mem::take(&mut current_paras)));
            }
            current_heading = Some(heading_text.to_owned());
            continue;
        }
        if trimmed.is_empty() {
            flush_para(&mut para_buf, &mut current_paras);
        } else {
            if !para_buf.is_empty() {
                para_buf.push('\n');
            }
            para_buf.push_str(trimmed);
        }
    }
    flush_para(&mut para_buf, &mut current_paras);
    if !current_paras.is_empty() {
        sections.push((current_heading, current_paras));
    }

    let mut chunks = Vec::new();
    for (heading, paras) in sections {
        let mut buf = String::new();
        for para in paras {
            if para.len() > chunk_cap {
                if !buf.trim().is_empty() {
                    chunks.push(TextChunk {
                        heading: heading.clone(),
                        text: buf.trim().to_owned(),
                    });
                    buf.clear();
                }
                for sub in split_long_paragraph(&para, chunk_cap, overlap) {
                    chunks.push(TextChunk {
                        heading: heading.clone(),
                        text: sub,
                    });
                }
                continue;
            }
            let sep = if buf.is_empty() { 0 } else { 2 };
            if buf.len() + sep + para.len() > chunk_cap && !buf.is_empty() {
                chunks.push(TextChunk {
                    heading: heading.clone(),
                    text: buf.trim().to_owned(),
                });
                let tail = overlap_tail(&buf, overlap).to_owned();
                buf.clear();
                if !tail.is_empty() {
                    buf.push_str(&tail);
                    buf.push_str("\n\n");
                }
            }
            if !buf.is_empty() && !buf.ends_with('\n') {
                buf.push_str("\n\n");
            }
            buf.push_str(&para);
        }
        if !buf.trim().is_empty() {
            chunks.push(TextChunk {
                heading: heading.clone(),
                text: buf.trim().to_owned(),
            });
        }
    }

    chunks
}

fn parse_markdown_heading(line: &str) -> Option<&str> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = line[hashes..].strip_prefix(' ')?;
    let title = rest.trim();
    (!title.is_empty()).then_some(title)
}

fn overlap_tail(s: &str, max_bytes: usize) -> &str {
    if max_bytes == 0 || s.is_empty() {
        return "";
    }
    let start = s.len().saturating_sub(max_bytes);
    let mut boundary = start;
    while boundary < s.len() && !s.is_char_boundary(boundary) {
        boundary += 1;
    }
    if let Some(ws) = s[boundary..].find(char::is_whitespace) {
        s[boundary + ws..].trim_start()
    } else {
        &s[boundary..]
    }
}

fn split_long_paragraph(para: &str, cap: usize, overlap: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let step = cap.saturating_sub(overlap).max(128);
    while start < para.len() {
        let mut end = (start + cap).min(para.len());
        while end > start && !para.is_char_boundary(end) {
            end -= 1;
        }
        if end < para.len()
            && let Some(ws) = para[start..end].rfind(char::is_whitespace)
            && ws > cap / 2
        {
            end = start + ws;
        }
        let slice = para[start..end].trim();
        if !slice.is_empty() {
            out.push(slice.to_owned());
        }
        if end >= para.len() {
            break;
        }
        let mut next = end
            .saturating_sub(overlap)
            .max(start + step.min(end - start));
        while next < para.len() && !para.is_char_boundary(next) {
            next += 1;
        }
        start = next;
    }
    out
}

/// Convert raw documents in `inputs` into a JSONL training dataset at `output`.
pub fn build_jsonl_from_documents(
    inputs: &[PathBuf],
    output: &Path,
    opts: &DocIngestOptions,
) -> Result<DocIngestReport> {
    if inputs.is_empty() {
        return Err(PMetalError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "At least one input document is required",
        )));
    }
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(output)?;
    let mut writer = BufWriter::new(file);

    let mut files_processed = 0usize;
    let mut rows_written = 0usize;
    let mut total_chars = 0usize;
    let mut sample_rows = Vec::new();

    for path in inputs {
        let (_fmt, text) = extract_document_text(path)?;
        let source_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document");
        let chunks = chunk_text(&text, opts.chunk_chars, opts.overlap_chars);
        files_processed += 1;

        for (chunk_idx, chunk) in chunks.into_iter().enumerate() {
            total_chars += chunk.text.len();
            let row = format_chunk_row(source_name, chunk_idx, &chunk, opts);
            let line = serde_json::to_string(&row).map_err(|e| {
                PMetalError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    e.to_string(),
                ))
            })?;
            writeln!(writer, "{line}")?;
            if sample_rows.len() < 5 {
                sample_rows.push(row);
            }
            rows_written += 1;
        }
    }

    writer.flush()?;

    Ok(DocIngestReport {
        output_path: output.display().to_string(),
        files_processed,
        rows_written,
        approx_tokens: total_chars / 4,
        sample_rows,
    })
}

fn format_chunk_row(
    source_name: &str,
    chunk_idx: usize,
    chunk: &TextChunk,
    opts: &DocIngestOptions,
) -> Value {
    let prompt = match (&chunk.heading, &opts.topic_hint) {
        (Some(h), Some(topic)) => {
            format!("Regarding {topic}, explain the section \"{h}\" from {source_name}.")
        }
        (Some(h), None) => {
            format!("Explain \"{h}\" based on {source_name}.")
        }
        (None, Some(topic)) => {
            format!(
                "Summarize key details about {topic} from {source_name} (part {}).",
                chunk_idx + 1
            )
        }
        (None, None) => {
            format!(
                "Summarize the following excerpt from {source_name} (part {}).",
                chunk_idx + 1
            )
        }
    };

    match opts.mode {
        DatasetRecipeMode::PretrainText => json!({ "text": chunk.text }),
        DatasetRecipeMode::PromptCompletion => json!({
            "prompt": prompt,
            "completion": chunk.text,
        }),
        DatasetRecipeMode::SectionQa
        | DatasetRecipeMode::SyntheticQa
        | DatasetRecipeMode::SyntheticReasoning => json!({
            "messages": [
                { "role": "user", "content": prompt },
                { "role": "assistant", "content": chunk.text },
            ]
        }),
    }
}

/// Build an LLM prompt to synthesize a Q&A or reasoning training example from `chunk`.
pub fn build_synthetic_prompt(
    chunk: &TextChunk,
    mode: DatasetRecipeMode,
    topic_hint: Option<&str>,
) -> String {
    let context_header = match (&chunk.heading, topic_hint) {
        (Some(h), Some(topic)) => format!("Topic: {topic}\nSection: {h}\n"),
        (Some(h), None) => format!("Section: {h}\n"),
        (None, Some(topic)) => format!("Topic: {topic}\n"),
        (None, None) => String::new(),
    };
    match mode {
        DatasetRecipeMode::SyntheticReasoning => format!(
            "Read the passage carefully and produce one challenging technical question \
             plus a step-by-step reasoning trace wrapped in <think>...</think> followed by the answer.\n\
             Format exactly:\nQuestion: <question>\nReasoning: <think><steps></think>\nAnswer: <answer>\n\n\
             {context_header}Passage:\n{}",
            chunk.text
        ),
        _ => format!(
            "Read the passage carefully and generate one concise, factual question and \
             grounded answer pair based solely on the passage.\n\
             Format exactly:\nQuestion: <question>\nAnswer: <answer>\n\n\
             {context_header}Passage:\n{}",
            chunk.text
        ),
    }
}

/// Parse an LLM response (expected `Question:` / optional `<think>...</think>` / `Answer:`)
/// into a ChatML `{"messages": [...]}` training row, with clean fallback when markers omit.
pub fn parse_synthetic_qa_response(raw: &str, chunk: &TextChunk, mode: DatasetRecipeMode) -> Value {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();

    let extract_after = |marker: &str| -> Option<String> {
        let pos = lower.find(marker)?;
        let after = trimmed[pos + marker.len()..].trim_start();
        Some(after.to_string())
    };

    let (question, remainder) = if let Some(after_q) = extract_after("question:") {
        let after_q_lower = after_q.to_ascii_lowercase();
        if let Some(split_pos) = after_q_lower
            .find("reasoning:")
            .or_else(|| after_q_lower.find("answer:"))
            .or_else(|| after_q_lower.find("<think>"))
        {
            (
                after_q[..split_pos].trim().to_string(),
                after_q[split_pos..].trim().to_string(),
            )
        } else if let Some((first_line, rest)) = after_q.split_once('\n') {
            (first_line.trim().to_string(), rest.trim().to_string())
        } else {
            (after_q.trim().to_string(), chunk.text.clone())
        }
    } else if let Some(h) = &chunk.heading {
        (
            format!("Explain the key concepts in \"{h}\"."),
            trimmed.to_string(),
        )
    } else {
        (
            "Summarize and explain the key details in the passage.".to_string(),
            trimmed.to_string(),
        )
    };

    let assistant_content = match mode {
        DatasetRecipeMode::SyntheticReasoning => {
            if remainder.contains("<think>") && remainder.contains("</think>") {
                remainder
                    .trim_start_matches("Reasoning:")
                    .trim_start_matches("reasoning:")
                    .trim()
                    .to_string()
            } else {
                format!("<think>\nAnalyze the passage carefully.\n</think>\n{remainder}")
            }
        }
        _ => {
            let rem_lower = remainder.to_ascii_lowercase();
            if let Some(ans_pos) = rem_lower.find("answer:") {
                remainder[ans_pos + "answer:".len()..].trim().to_string()
            } else {
                remainder
            }
        }
    };

    let final_answer = if assistant_content.trim().is_empty() {
        chunk.text.clone()
    } else {
        assistant_content
    };

    json!({
        "messages": [
            { "role": "user", "content": question },
            { "role": "assistant", "content": final_answer },
        ]
    })
}

/// Generate LLM-assisted synthetic Q&A or reasoning datasets from documents using a
/// caller-supplied text generation callback `generator(&prompt) -> Result<String, String>`.
pub fn ingest_documents_synthetic<F>(
    inputs: &[PathBuf],
    output: &Path,
    opts: &DocIngestOptions,
    max_examples: usize,
    mut generator: F,
) -> Result<DocIngestReport>
where
    F: FnMut(&str) -> std::result::Result<String, String>,
{
    if inputs.is_empty() {
        return Err(PMetalError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "At least one input document is required",
        )));
    }
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(output)?;
    let mut writer = BufWriter::new(file);

    let mode = match opts.mode {
        DatasetRecipeMode::SyntheticReasoning => DatasetRecipeMode::SyntheticReasoning,
        _ => DatasetRecipeMode::SyntheticQa,
    };

    let mut files_processed = 0usize;
    let mut rows_written = 0usize;
    let mut total_chars = 0usize;
    let mut sample_rows = Vec::new();
    let limit = if max_examples == 0 {
        usize::MAX
    } else {
        max_examples
    };

    'files: for path in inputs {
        let (_fmt, text) = extract_document_text(path)?;
        let chunks = chunk_text(&text, opts.chunk_chars, opts.overlap_chars);
        files_processed += 1;

        for chunk in chunks {
            if rows_written >= limit {
                break 'files;
            }
            let prompt = build_synthetic_prompt(&chunk, mode, opts.topic_hint.as_deref());
            let raw = generator(&prompt).map_err(|e| {
                PMetalError::Io(std::io::Error::other(format!(
                    "synthetic generation failed: {e}"
                )))
            })?;
            let row = parse_synthetic_qa_response(&raw, &chunk, mode);
            let line = serde_json::to_string(&row).map_err(|e| {
                PMetalError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    e.to_string(),
                ))
            })?;
            total_chars += line.len();
            writeln!(writer, "{line}")?;
            if sample_rows.len() < 5 {
                sample_rows.push(row);
            }
            rows_written += 1;
        }
    }

    writer.flush()?;

    Ok(DocIngestReport {
        output_path: output.display().to_string(),
        files_processed,
        rows_written,
        approx_tokens: total_chars / 4,
        sample_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    #[test]
    fn markdown_heading_qa_generation_builds_valid_jsonl() {
        let dir = tempfile::tempdir().unwrap();
        let md = dir.path().join("architecture.md");
        std::fs::write(
            &md,
            "# Attention Kernel\n\nUses fused online softmax in SRAM.\n\n## Residency\n\nKeeps weights pinned in Metal3 residency sets.\n",
        )
        .unwrap();
        let out = dir.path().join("dataset.jsonl");
        let report = build_jsonl_from_documents(
            &[md],
            &out,
            &DocIngestOptions {
                mode: DatasetRecipeMode::SectionQa,
                chunk_chars: 512,
                overlap_chars: 64,
                topic_hint: Some("PMetal internals".into()),
            },
        )
        .unwrap();

        assert_eq!(report.files_processed, 1);
        assert_eq!(report.rows_written, 2);
        let written = std::fs::read_to_string(&out).unwrap();
        let rows: Vec<Value> = written
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert!(
            rows[0]["messages"][0]["content"]
                .as_str()
                .unwrap()
                .contains("Attention Kernel")
        );
        assert!(
            rows[1]["messages"][1]["content"]
                .as_str()
                .unwrap()
                .contains("Metal3")
        );
    }

    #[test]
    fn txt_chunking_respects_size_and_overlap_and_strips_html() {
        let para_a = "Alpha ".repeat(40);
        let para_b = "Beta ".repeat(40);
        let para_c = "Gamma ".repeat(40);
        let body = format!("{para_a}\n\n{para_b}\n\n{para_c}");
        let chunks = chunk_text(&body, 300, 60);
        assert_eq!(chunks.len(), 3, "got {} chunks", chunks.len());
        for chunk in &chunks {
            assert!(
                chunk.text.len() <= 300,
                "chunk exceeded cap: {}",
                chunk.text.len()
            );
        }
        assert!(chunks[1].text.contains("Beta"));
        let overlap_ab = chunks[1].text.split("\n\n").next().unwrap();
        assert!(
            !overlap_ab.is_empty()
                && overlap_ab.len() <= 60
                && chunks[0].text.ends_with(overlap_ab),
            "expected chunk 1 to start with <=60-byte suffix of chunk 0, got {overlap_ab:?}"
        );
        let overlap_bc = chunks[2].text.split("\n\n").next().unwrap();
        assert!(
            !overlap_bc.is_empty()
                && overlap_bc.len() <= 60
                && chunks[1].text.ends_with(overlap_bc),
            "expected chunk 2 to start with <=60-byte suffix of chunk 1, got {overlap_bc:?}"
        );

        let html = "<html><head><style>.x{}</style><script>bad()</script></head><body><h1>Title</h1><p>Hello &amp; welcome.</p></body></html>";
        let stripped = strip_html_basic(html);
        assert!(stripped.contains("Title"));
        assert!(stripped.contains("Hello & welcome."));
        assert!(!stripped.contains("bad()"));
    }

    #[test]
    fn pdf_cumulative_decompression_budget_stops_stream_bomb() {
        let make_stream = |text: &[u8]| {
            let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(text).unwrap();
            let compressed = encoder.finish().unwrap();
            let mut chunk = Vec::new();
            chunk.extend_from_slice(b"1 0 obj\n<< /Filter /FlateDecode >>\nstream\n");
            chunk.extend_from_slice(&compressed);
            chunk.extend_from_slice(b"\nendstream\nendobj\n");
            chunk
        };
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let body_a = format!("BT\n(STREAM_ONE {}) Tj\nET\n", "A".repeat(120));
        let body_b = format!("BT\n(STREAM_TWO {}) Tj\nET\n", "B".repeat(120));
        pdf.extend_from_slice(&make_stream(body_a.as_bytes()));
        pdf.extend_from_slice(&make_stream(body_b.as_bytes()));
        pdf.extend_from_slice(b"%%EOF");

        // Tight budget covers the first stream only; the second stream must not be extracted.
        let extracted = extract_pdf_text_with_limit(&pdf, body_a.len());
        assert!(extracted.contains("STREAM_ONE"), "{extracted:?}");
        assert!(!extracted.contains("STREAM_TWO"), "{extracted:?}");
    }

    #[test]
    fn trusted_binary_lookup_rejects_missing_and_non_path_names() {
        assert!(find_trusted_binary("definitely-not-a-real-binary-xyz").is_none());
    }

    #[test]
    fn flate_decode_pdf_extractor_reads_compressed_text_streams() {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder
            .write_all(b"BT\n/F1 12 Tf\n72 720 Td\n(Hello PMetal PDF!) Tj\nT*\n[(Flate) -20 (Decode Works)] TJ\nET\n")
            .unwrap();
        let compressed = encoder.finish().unwrap();

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Length ");
        pdf.extend_from_slice(compressed.len().to_string().as_bytes());
        pdf.extend_from_slice(b" /Filter /FlateDecode >>\nstream\n");
        pdf.extend_from_slice(&compressed);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF");

        let extracted = extract_pdf_text(&pdf);
        assert!(extracted.contains("Hello PMetal PDF!"), "{extracted:?}");
        assert!(extracted.contains("FlateDecode Works"), "{extracted:?}");
    }

    #[test]
    fn synthetic_qa_and_reasoning_recipes_emit_chatml_jsonl() {
        let dir = tempfile::tempdir().unwrap();
        let md = dir.path().join("notes.md");
        std::fs::write(
            &md,
            "# Metal 4\n\nCooperative tensors run matmuls inside threadgroup SRAM.\n\n# KV Cache\n\nTurboQuant packs attention keys to 2.5 bits per element.\n",
        )
        .unwrap();

        let qa_out = dir.path().join("synth_qa.jsonl");
        let qa_opts = DocIngestOptions {
            mode: DatasetRecipeMode::SyntheticQa,
            chunk_chars: 256,
            overlap_chars: 0,
            topic_hint: Some("Apple Silicon".to_string()),
        };
        let qa_report = ingest_documents_synthetic(std::slice::from_ref(&md), &qa_out, &qa_opts, 1, |prompt| {
            assert!(prompt.contains("Topic: Apple Silicon"));
            Ok("Question: What do cooperative tensors run?\nAnswer: Cooperative tensors run matmuls inside threadgroup SRAM.".to_string())
        })
        .unwrap();
        assert_eq!(qa_report.rows_written, 1);
        let qa_line = std::fs::read_to_string(&qa_out).unwrap();
        let qa_row: Value = serde_json::from_str(qa_line.lines().next().unwrap()).unwrap();
        assert_eq!(
            qa_row["messages"][0]["content"].as_str().unwrap(),
            "What do cooperative tensors run?"
        );
        assert_eq!(
            qa_row["messages"][1]["content"].as_str().unwrap(),
            "Cooperative tensors run matmuls inside threadgroup SRAM."
        );

        let cot_out = dir.path().join("synth_cot.jsonl");
        let cot_opts = DocIngestOptions {
            mode: DatasetRecipeMode::SyntheticReasoning,
            chunk_chars: 256,
            overlap_chars: 0,
            topic_hint: None,
        };
        let cot_report = ingest_documents_synthetic(&[md], &cot_out, &cot_opts, 0, |_prompt| {
            Ok("Question: How tight is KV compression?\nReasoning: <think>TurboQuant rotates before centroid lookup.</think>\nAnswer: 2.5 bits per element.".to_string())
        })
        .unwrap();
        assert_eq!(cot_report.rows_written, 2);
        let cot_line = std::fs::read_to_string(&cot_out).unwrap();
        let cot_row: Value = serde_json::from_str(cot_line.lines().next().unwrap()).unwrap();
        assert!(
            cot_row["messages"][1]["content"]
                .as_str()
                .unwrap()
                .contains("<think>")
        );
    }
}
