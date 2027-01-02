//! Rows of a dataset, whatever file they sit in.
//!
//! A dataset is a file or a directory of files in JSONL, JSON, Parquet, Arrow
//! (IPC file or stream, the `datasets` cache format) or CSV/TSV. [`RowReader`]
//! reads any of them as a stream of JSON objects, one per row, holding one
//! record batch (Parquet, Arrow, CSV) or one line (JSONL) in memory at a time,
//! so every format downstream (chat, instruction, preference, ...) is written
//! once, against [`Row`], and not once per container.
//!
//! [`resolve_files`] decides which files of a directory make up the dataset,
//! the way a Hugging Face dataset repository lays them out: the `train` split,
//! every shard of it, in order.
//!
//! Nested columns arrive as nested JSON (a Parquet `messages` column of
//! `list<struct<role, content>>` is the array an OpenAI-style JSONL row holds),
//! and a null is an absent key. Columns that hold raw bytes (image data) are
//! left out: they have no JSON form and a text pipeline has no use for them.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader, Seek};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::cpu_grid::CpuGrid;
use crate::simd_scan;
use arrow_array::Array as ArrowArray;
use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float16Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use arrow_schema::DataType;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use pmetal_core::{PMetalError, Result};
use serde_json::Value;

/// One row of a dataset: a JSON object, columns in file order.
pub type Row = serde_json::Map<String, Value>;

/// Rows decoded from a record batch at a time.
const BATCH_ROWS: usize = 2048;

/// The container format of a dataset file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FileKind {
    /// One JSON object per line (`.jsonl`, `.ndjson`).
    Jsonl,
    /// A JSON array of objects, or an object wrapping one (`.json`).
    Json,
    /// Apache Parquet (`.parquet`).
    Parquet,
    /// Arrow IPC, file or stream (`.arrow`, `.ipc`, `.feather`).
    Arrow,
    /// Comma-separated values with a header row (`.csv`).
    Csv,
    /// Tab-separated values with a header row (`.tsv`).
    Tsv,
}

impl FileKind {
    /// The kind a file name says, or `None` for an extension that is not data.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        Some(match ext.as_str() {
            "jsonl" | "ndjson" => Self::Jsonl,
            "json" => Self::Json,
            "parquet" => Self::Parquet,
            "arrow" | "ipc" | "feather" => Self::Arrow,
            "csv" => Self::Csv,
            "tsv" => Self::Tsv,
            _ => return None,
        })
    }

    /// Which kind wins when a directory holds several for the same split:
    /// lower is preferred.
    fn priority(self) -> u8 {
        match self {
            Self::Jsonl => 0,
            Self::Json => 1,
            Self::Parquet => 2,
            Self::Arrow => 3,
            Self::Csv => 4,
            Self::Tsv => 5,
        }
    }
}

fn invalid_data(message: impl Into<String>) -> PMetalError {
    PMetalError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

fn io_error(path: &Path, what: &str, e: std::io::Error) -> PMetalError {
    PMetalError::Io(std::io::Error::new(
        e.kind(),
        format!("Failed to {what} '{}': {e}", path.display()),
    ))
}

// -- choosing the files -------------------------------------------------------

/// Which split of a dataset a path belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Split {
    Train,
    Validation,
    Test,
    /// A name that says nothing about a split (`data.jsonl`).
    Unsplit,
}

/// The split a dataset file's path names, by the words Hugging Face's own
/// file-pattern matching reads: `train-00000-of-00004.parquet`,
/// `data/validation.jsonl`, `test/0000.arrow`.
fn split_of(relative: &Path) -> Split {
    let text = relative.to_string_lossy().to_ascii_lowercase();
    let words: Vec<&str> = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let has = |names: &[&str]| words.iter().any(|w| names.contains(w));
    if has(&["train", "training"]) {
        Split::Train
    } else if has(&["validation", "valid", "val", "dev"]) {
        Split::Validation
    } else if has(&["test", "testing", "eval", "evaluation"]) {
        Split::Test
    } else {
        Split::Unsplit
    }
}

/// Files that sit in a dataset directory without being rows.
fn is_metadata(name: &str) -> bool {
    name.starts_with('.')
        || name.starts_with("cache-")
        || matches!(
            name,
            "dataset_info.json"
                | "dataset_infos.json"
                | "state.json"
                | "croissant.json"
                | "metadata.json"
                | "config.json"
        )
}

/// Every candidate data file under `dir`, to `depth` levels, following
/// symlinks (a Hugging Face cache snapshot is a tree of links into `blobs/`).
fn collect_candidates(dir: &Path, depth: usize, out: &mut Vec<(PathBuf, FileKind)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "__pycache__" {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&path) else {
            continue; // a dangling link
        };
        if meta.is_dir() {
            if depth > 0 {
                collect_candidates(&path, depth - 1, out);
            }
        } else if !is_metadata(&name) {
            if let Some(kind) = FileKind::from_path(&path) {
                out.push((path, kind));
            }
        }
    }
}

/// The directory a dataset directory's files are read from: a Hugging Face
/// cache entry (`datasets--org--name/snapshots/<revision>/`) is its most
/// recent snapshot, so two revisions never both load.
fn dataset_root(dir: &Path) -> PathBuf {
    let snapshots = dir.join("snapshots");
    let newest = std::fs::read_dir(&snapshots).ok().and_then(|rd| {
        rd.flatten()
            .filter(|e| e.path().is_dir())
            .max_by_key(|e| {
                e.metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
            })
            .map(|e| e.path())
    });
    newest.unwrap_or_else(|| dir.to_path_buf())
}

/// The files that make up the dataset at `path`, in reading order.
///
/// A file is itself. For a directory, the files under it (to four levels, the
/// depth of `data/<config>/train-0000-of-0004.parquet`) are grouped by split
/// from the words in their paths. The `train` split is chosen, or the files
/// that name no split if there is no `train`; failing both, whatever is there,
/// with a warning. Of the chosen files only the most preferred container kind
/// is kept (JSONL, JSON, Parquet, Arrow, CSV, TSV), so a repository that
/// ships the same rows twice loads them once, and they are read in
/// lexicographic path order, which is shard order.
///
/// # Errors
/// If the path does not exist, or a directory holds no data file.
pub fn resolve_files(path: &Path) -> Result<Vec<PathBuf>> {
    let meta = std::fs::metadata(path).map_err(|e| io_error(path, "read", e))?;
    if !meta.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }

    let root = dataset_root(path);
    let mut candidates = Vec::new();
    collect_candidates(&root, 4, &mut candidates);
    if candidates.is_empty() {
        return Err(PMetalError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "'{}' is a directory with no recognized data files (.jsonl, .json, .parquet, \
                 .arrow, .csv, .tsv). Pass a file path directly instead.",
                path.display()
            ),
        )));
    }

    let relative = |p: &Path| p.strip_prefix(&root).unwrap_or(p).to_path_buf();
    let of_split = |split: Split| -> Vec<(PathBuf, FileKind)> {
        candidates
            .iter()
            .filter(|(p, _)| split_of(&relative(p)) == split)
            .cloned()
            .collect()
    };
    let mut chosen = of_split(Split::Train);
    if chosen.is_empty() {
        chosen = of_split(Split::Unsplit);
    }
    if chosen.is_empty() {
        chosen = of_split(Split::Validation);
        if chosen.is_empty() {
            chosen = of_split(Split::Test);
        }
        tracing::warn!(
            "'{}' has no train split; reading its other files",
            path.display()
        );
    }

    let kind = chosen
        .iter()
        .map(|(_, k)| *k)
        .min_by_key(|k| k.priority())
        .expect("chosen is not empty");
    let mut files: Vec<PathBuf> = chosen
        .into_iter()
        .filter(|(_, k)| *k == kind)
        .map(|(p, _)| p)
        .collect();
    files.sort_by_key(|p| relative(p));
    tracing::info!(
        "Dataset directory '{}': reading {} file(s), first '{}'",
        path.display(),
        files.len(),
        files[0].display()
    );
    Ok(files)
}

// -- reading rows -------------------------------------------------------------

type RowIter = Box<dyn Iterator<Item = Result<Row>> + Send>;

/// Streams the rows of a dataset file or directory; see the [module
/// docs](self).
///
/// Yields `Err` for a file that cannot be opened or a row that cannot be
/// read; the message names the file and, for text formats, the line. A file
/// that cannot be opened ends the stream. A JSONL line that is not a JSON
/// object is reported and skipped over, so a caller that tolerates a few bad
/// lines in a web-scale corpus can call `next` again, and one that does not
/// stops at the first `Err`. Failing to read a file (invalid UTF-8, I/O) or
/// decode a record batch ends that file.
pub struct RowReader {
    files: VecDeque<PathBuf>,
    all_files: Vec<PathBuf>,
    current: Option<RowIter>,
    failed: bool,
}

impl RowReader {
    /// Read the dataset at `path`, a file or a directory (see
    /// [`resolve_files`]).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self::from_files(resolve_files(path.as_ref())?))
    }

    /// Read exactly `files`, in order.
    pub fn from_files(files: Vec<PathBuf>) -> Self {
        Self {
            files: files.iter().cloned().collect(),
            all_files: files,
            current: None,
            failed: false,
        }
    }

    /// The files this reader reads, in order.
    pub fn files(&self) -> &[PathBuf] {
        &self.all_files
    }
}

impl Iterator for RowReader {
    type Item = Result<Row>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        loop {
            if self.current.is_none() {
                let path = self.files.pop_front()?;
                match open_rows(&path) {
                    Ok(rows) => self.current = Some(rows),
                    Err(e) => {
                        self.failed = true;
                        return Some(Err(e));
                    }
                }
            }
            match self.current.as_mut()?.next() {
                Some(item) => return Some(item),
                None => self.current = None,
            }
        }
    }
}

/// The binary container a file's first bytes announce, for a file whose name
/// says nothing (a temp file, a blob in a hub cache).
fn sniff(path: &Path) -> Option<FileKind> {
    use std::io::Read;
    let mut magic = [0u8; 8];
    let n = File::open(path).ok()?.read(&mut magic).ok()?;
    let magic = &magic[..n];
    if magic.starts_with(b"PAR1") {
        Some(FileKind::Parquet)
    } else if magic.starts_with(b"ARROW1") || magic.starts_with(&[0xff; 4]) {
        // The IPC file format, or the stream format's continuation marker.
        Some(FileKind::Arrow)
    } else {
        None
    }
}

fn open_rows(path: &Path) -> Result<RowIter> {
    // A name that says nothing is read by its first bytes: Parquet and Arrow
    // announce themselves, and anything else is JSONL, as it always was.
    let kind = FileKind::from_path(path)
        .or_else(|| sniff(path))
        .unwrap_or(FileKind::Jsonl);
    match kind {
        FileKind::Jsonl => JsonlRows::open(path).map(|r| Box::new(r) as RowIter),
        FileKind::Json => json_rows(path),
        FileKind::Parquet => ParquetRows::open(path).map(|r| Box::new(r) as RowIter),
        FileKind::Arrow => arrow_rows(path),
        FileKind::Csv => csv_rows(path, b','),
        FileKind::Tsv => csv_rows(path, b'\t'),
    }
}

/// Parse one JSON value as a row.
fn to_row(value: Value, location: impl std::fmt::Display) -> Result<Row> {
    match value {
        Value::Object(row) => Ok(row),
        other => Err(invalid_data(format!(
            "{location}: expected a JSON object, found {}",
            match other {
                Value::Array(_) => "an array",
                Value::String(_) => "a string",
                Value::Number(_) => "a number",
                Value::Bool(_) => "a boolean",
                _ => "null",
            }
        ))),
    }
}

/// Buffer size for reading JSONL files (256 KiB amortizes syscalls and lets
/// the 64-byte SWAR newline scanner operate on contiguous cache-warm blocks).
const JSONL_READ_BUF_BYTES: usize = 256 * 1024;

/// Parse one raw JSONL line slice (with 1-based `line` number) into a [`Row`],
/// returning `None` for blank/whitespace-only lines.
fn parse_jsonl_line_bytes(raw: &[u8], path: &Path, line: usize) -> Option<Result<Row>> {
    let text = match std::str::from_utf8(raw) {
        Ok(s) => s,
        Err(e) => {
            return Some(Err(io_error(
                path,
                &format!("read line {line} of"),
                std::io::Error::new(std::io::ErrorKind::InvalidData, e),
            )));
        }
    };
    let mut trimmed = text.trim();
    if line == 1 {
        trimmed = trimmed.trim_start_matches('\u{feff}');
    }
    if trimmed.is_empty() {
        return None;
    }
    Some(
        serde_json::from_str::<Value>(trimmed)
            .map_err(|e| invalid_data(format!("{}:{}: invalid JSON: {e}", path.display(), line)))
            .and_then(|value| to_row(value, format_args!("{}:{}", path.display(), line))),
    )
}

/// Frame and parse an in-memory JSONL buffer in parallel using the 64-byte
/// SWAR newline scanner ([`simd_scan::jsonl_line_ranges`]) and heavy-tail-proof
/// byte-balanced [`CpuGrid`] partitioning.
///
/// Output order and error messages match [`RowReader`] / `JsonlRows` exactly,
/// while preventing huge 100 KB JSONL rows from tail-stalling Rayon workers
/// behind short rows.
pub fn parse_jsonl_bytes_parallel(bytes: &[u8], source_path: &Path) -> Vec<Result<Row>> {
    let ranges = simd_scan::jsonl_line_ranges(bytes);
    if ranges.is_empty() {
        return Vec::new();
    }
    let prefix = CpuGrid::build_prefix_weights(&ranges, |&(_, s, e)| (e - s) as u64 + 1);
    CpuGrid::par_map_from_prefix(&ranges, &prefix, |&(line, start, end)| {
        let slice = &bytes[start..end];
        let text = match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(e) => {
                return Err(io_error(
                    source_path,
                    &format!("read line {line} of"),
                    std::io::Error::new(std::io::ErrorKind::InvalidData, e),
                ));
            }
        };
        serde_json::from_str::<Value>(text)
            .map_err(|e| {
                invalid_data(format!(
                    "{}:{}: invalid JSON: {e}",
                    source_path.display(),
                    line
                ))
            })
            .and_then(|value| to_row(value, format_args!("{}:{}", source_path.display(), line)))
    })
}

/// JSON Lines, read a line at a time via SWAR 64-byte newline framing directly
/// over the buffered reader's internal slice (zero-copy when a line fits inside
/// the 256 KiB buffer, spilling into `scratch` only across buffer refills).
struct JsonlRows {
    path: PathBuf,
    reader: Box<dyn BufRead + Send>,
    scratch: Vec<u8>,
    line: usize,
    done: bool,
}

impl JsonlRows {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| io_error(path, "open dataset file", e))?;
        Ok(Self::from_reader(
            path,
            Box::new(BufReader::with_capacity(JSONL_READ_BUF_BYTES, file)),
        ))
    }

    fn from_reader(path: &Path, reader: Box<dyn BufRead + Send>) -> Self {
        Self {
            path: path.to_path_buf(),
            reader,
            scratch: Vec::new(),
            line: 0,
            done: false,
        }
    }
}

impl Iterator for JsonlRows {
    type Item = Result<Row>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.done {
                return None;
            }
            self.scratch.clear();
            let mut used_scratch = false;

            loop {
                let buf = match self.reader.fill_buf() {
                    Ok(b) => b,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        self.line += 1;
                        self.done = e.kind() != std::io::ErrorKind::InvalidData;
                        return Some(Err(io_error(
                            &self.path,
                            &format!("read line {} of", self.line),
                            e,
                        )));
                    }
                };
                if buf.is_empty() {
                    if !used_scratch || self.scratch.is_empty() {
                        return None;
                    }
                    self.line += 1;
                    if let Some(res) = parse_jsonl_line_bytes(&self.scratch, &self.path, self.line)
                    {
                        return Some(res);
                    }
                    return None;
                }

                if let Some(nl) = simd_scan::find_byte(buf, b'\n') {
                    if !used_scratch {
                        self.line += 1;
                        let parsed = parse_jsonl_line_bytes(&buf[..nl], &self.path, self.line);
                        self.reader.consume(nl + 1);
                        if let Some(res) = parsed {
                            return Some(res);
                        }
                        break;
                    }
                    self.scratch.extend_from_slice(&buf[..nl]);
                    self.reader.consume(nl + 1);
                    self.line += 1;
                    if let Some(res) = parse_jsonl_line_bytes(&self.scratch, &self.path, self.line)
                    {
                        return Some(res);
                    }
                    break;
                }

                used_scratch = true;
                self.scratch.extend_from_slice(buf);
                let len = buf.len();
                self.reader.consume(len);
            }
        }
    }
}

/// Keys under which an object that wraps a dataset keeps its rows.
const WRAPPER_KEYS: &[&str] = &[
    "data",
    "rows",
    "train",
    "examples",
    "items",
    "instances",
    "records",
    "samples",
    "dataset",
];

/// A `.json` file: an array of objects, an object wrapping one (`{"data":
/// [...]}`), or a single object. A file that is several objects in a row (JSON
/// Lines under a `.json` name) is read as such.
fn json_rows(path: &Path) -> Result<RowIter> {
    let text = std::fs::read_to_string(path).map_err(|e| io_error(path, "read", e))?;
    let text_ref = text.trim_start_matches('\u{feff}');
    let value = match serde_json::from_str::<Value>(text_ref) {
        Ok(value) => value,
        Err(_) => {
            // Not one document: JSON Lines.
            let reader = std::io::Cursor::new(text.into_bytes());
            return Ok(Box::new(JsonlRows::from_reader(path, Box::new(reader))));
        }
    };
    let location = path.display().to_string();
    let items = match value {
        Value::Array(items) => items,
        Value::Object(mut map) => {
            // A single array of objects can itself be a column, e.g. messages,
            // conversations or a structured completion. Only unwrap named
            // containers, moving their rows out without cloning the dataset.
            let wrapped = WRAPPER_KEYS.iter().find_map(|&key| {
                if let Some(Value::Array(rows)) = map.get_mut(key) {
                    Some(std::mem::take(rows))
                } else {
                    None
                }
            });
            wrapped.unwrap_or_else(|| vec![Value::Object(map)])
        }
        other => vec![other],
    };
    Ok(Box::new(items.into_iter().enumerate().map(
        move |(i, item)| to_row(item, format_args!("{location}: row {}", i + 1)),
    )))
}

/// Does a column of this type have a JSON form? Raw bytes do not.
fn is_json_representable(data_type: &DataType) -> bool {
    match data_type {
        DataType::Binary
        | DataType::LargeBinary
        | DataType::FixedSizeBinary(_)
        | DataType::BinaryView => false,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::FixedSizeList(f, _)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::Map(f, _) => is_json_representable(f.data_type()),
        DataType::Struct(fields) => fields.iter().all(|f| is_json_representable(f.data_type())),
        DataType::Dictionary(_, value) => is_json_representable(value),
        _ => true,
    }
}

/// Convert a single cell `(col, row)` of an Arrow array directly into a
/// `serde_json::Value` without serializing the batch through `arrow::json`.
/// Returns `Ok(None)` for SQL/Arrow NULLs (and non-finite floats or raw binary).
fn arrow_value_at(col: &dyn ArrowArray, row: usize, location: &str) -> Result<Option<Value>> {
    if col.is_null(row) {
        return Ok(None);
    }
    let val = match col.data_type() {
        DataType::Null => return Ok(None),
        DataType::Boolean => Value::Bool(col.as_boolean().value(row)),
        DataType::Int8 => Value::Number(col.as_primitive::<Int8Type>().value(row).into()),
        DataType::Int16 => Value::Number(col.as_primitive::<Int16Type>().value(row).into()),
        DataType::Int32 => Value::Number(col.as_primitive::<Int32Type>().value(row).into()),
        DataType::Int64 => Value::Number(col.as_primitive::<Int64Type>().value(row).into()),
        DataType::UInt8 => Value::Number(col.as_primitive::<UInt8Type>().value(row).into()),
        DataType::UInt16 => Value::Number(col.as_primitive::<UInt16Type>().value(row).into()),
        DataType::UInt32 => Value::Number(col.as_primitive::<UInt32Type>().value(row).into()),
        DataType::UInt64 => Value::Number(col.as_primitive::<UInt64Type>().value(row).into()),
        DataType::Float16 => {
            let f = f64::from(col.as_primitive::<Float16Type>().value(row).to_f32());
            match serde_json::Number::from_f64(f) {
                Some(n) => Value::Number(n),
                None => return Ok(None),
            }
        }
        DataType::Float32 => {
            let f = f64::from(col.as_primitive::<Float32Type>().value(row));
            match serde_json::Number::from_f64(f) {
                Some(n) => Value::Number(n),
                None => return Ok(None),
            }
        }
        DataType::Float64 => {
            let f = col.as_primitive::<Float64Type>().value(row);
            match serde_json::Number::from_f64(f) {
                Some(n) => Value::Number(n),
                None => return Ok(None),
            }
        }
        DataType::Utf8 => Value::String(col.as_string::<i32>().value(row).to_owned()),
        DataType::LargeUtf8 => Value::String(col.as_string::<i64>().value(row).to_owned()),
        DataType::Utf8View => Value::String(col.as_string_view().value(row).to_owned()),
        DataType::Binary
        | DataType::LargeBinary
        | DataType::FixedSizeBinary(_)
        | DataType::BinaryView => return Ok(None),
        DataType::List(_) => list_value(col.as_list::<i32>(), row, location)?,
        DataType::LargeList(_) => list_value(col.as_list::<i64>(), row, location)?,
        DataType::FixedSizeList(_, _) => {
            let list = col.as_fixed_size_list();
            let start = list.value_offset_at(row);
            arrow_list_value(
                list.values().as_ref(),
                start..list.value_offset_at(row + 1),
                location,
            )?
        }
        DataType::ListView(_) => list_view_value(col.as_list_view::<i32>(), row, location)?,
        DataType::LargeListView(_) => list_view_value(col.as_list_view::<i64>(), row, location)?,
        DataType::Struct(_) => {
            let s = col.as_struct();
            let mut map = Row::with_capacity(s.num_columns());
            for (field, subcol) in s.fields().iter().zip(s.columns()) {
                if let Some(v) = arrow_value_at(subcol.as_ref(), row, location)? {
                    map.insert(field.name().clone(), v);
                }
            }
            Value::Object(map)
        }
        DataType::Map(_, _) => {
            let m = col.as_map();
            let offsets = m.value_offsets();
            let entries = offsets[row] as usize..offsets[row + 1] as usize;
            let keys = m.keys();
            let vals = m.values();
            let mut map = Row::with_capacity(entries.len());
            for i in entries {
                if keys.is_null(i) {
                    continue;
                }
                let key = match arrow_value_at(keys.as_ref(), i, location)? {
                    Some(Value::String(s)) => s,
                    Some(other) => other.to_string(),
                    None => continue,
                };
                let val = arrow_value_at(vals.as_ref(), i, location)?.unwrap_or(Value::Null);
                map.insert(key, val);
            }
            Value::Object(map)
        }
        DataType::Dictionary(key_type, _) => {
            let dict_val = match key_type.as_ref() {
                DataType::Int8 => {
                    let d = col.as_dictionary::<Int8Type>();
                    let idx = usize::try_from(d.keys().value(row)).map_err(|_| {
                        invalid_data(format!("{location}: negative dictionary index"))
                    })?;
                    arrow_value_at(d.values().as_ref(), idx, location)?
                }
                DataType::Int16 => {
                    let d = col.as_dictionary::<Int16Type>();
                    let idx = usize::try_from(d.keys().value(row)).map_err(|_| {
                        invalid_data(format!("{location}: negative dictionary index"))
                    })?;
                    arrow_value_at(d.values().as_ref(), idx, location)?
                }
                DataType::Int32 => {
                    let d = col.as_dictionary::<Int32Type>();
                    let idx = usize::try_from(d.keys().value(row)).map_err(|_| {
                        invalid_data(format!("{location}: negative dictionary index"))
                    })?;
                    arrow_value_at(d.values().as_ref(), idx, location)?
                }
                DataType::Int64 => {
                    let d = col.as_dictionary::<Int64Type>();
                    let idx = usize::try_from(d.keys().value(row)).map_err(|_| {
                        invalid_data(format!("{location}: negative dictionary index"))
                    })?;
                    arrow_value_at(d.values().as_ref(), idx, location)?
                }
                DataType::UInt8 => {
                    let d = col.as_dictionary::<UInt8Type>();
                    let idx = d.keys().value(row) as usize;
                    arrow_value_at(d.values().as_ref(), idx, location)?
                }
                DataType::UInt16 => {
                    let d = col.as_dictionary::<UInt16Type>();
                    let idx = d.keys().value(row) as usize;
                    arrow_value_at(d.values().as_ref(), idx, location)?
                }
                DataType::UInt32 => {
                    let d = col.as_dictionary::<UInt32Type>();
                    let idx = d.keys().value(row) as usize;
                    arrow_value_at(d.values().as_ref(), idx, location)?
                }
                DataType::UInt64 => {
                    let d = col.as_dictionary::<UInt64Type>();
                    let idx = d.keys().value(row) as usize;
                    arrow_value_at(d.values().as_ref(), idx, location)?
                }
                other => {
                    return Err(invalid_data(format!(
                        "{location}: unsupported dictionary key type {other:?}"
                    )));
                }
            };
            return Ok(dict_val);
        }
        _ => {
            let s = arrow_cast::display::array_value_to_string(col, row)
                .map_err(|e| invalid_data(format!("{location}: {e}")))?;
            Value::String(s)
        }
    };
    Ok(Some(val))
}

// Reuse the parent array and its offsets. Calling value(row) would allocate
// a sliced array (and potentially one per nested field) for every list.
fn list_value<O: arrow_array::OffsetSizeTrait>(
    list: &arrow_array::GenericListArray<O>,
    row: usize,
    location: &str,
) -> Result<Value> {
    let offsets = list.value_offsets();
    arrow_list_value(
        list.values().as_ref(),
        offsets[row].as_usize()..offsets[row + 1].as_usize(),
        location,
    )
}

fn list_view_value<O: arrow_array::OffsetSizeTrait>(
    list: &arrow_array::GenericListViewArray<O>,
    row: usize,
    location: &str,
) -> Result<Value> {
    // List views can overlap or appear out of order.
    let start = list.value_offset(row).as_usize();
    let len = list.value_size(row).as_usize();
    arrow_list_value(list.values().as_ref(), start..start + len, location)
}

fn arrow_list_value(
    child: &dyn ArrowArray,
    range: std::ops::Range<usize>,
    location: &str,
) -> Result<Value> {
    let mut items = Vec::with_capacity(range.len());
    for i in range {
        items.push(arrow_value_at(child, i, location)?.unwrap_or(Value::Null));
    }
    Ok(Value::Array(items))
}

fn batch_row(batch: &RecordBatch, index: usize, location: &str) -> Result<Row> {
    let mut map = Row::with_capacity(batch.num_columns());
    for (field, col) in batch.schema_ref().fields().iter().zip(batch.columns()) {
        if let Some(v) = arrow_value_at(col.as_ref(), index, location)? {
            map.insert(field.name().clone(), v);
        }
    }
    Ok(map)
}

/// Keep only the columnar batch. Previewing one row should never materialize
/// the rest of a potentially large IPC batch as owned JSON.
struct BatchRows {
    location: String,
    batches: Box<dyn Iterator<Item = std::result::Result<RecordBatch, String>> + Send>,
    current: Option<RecordBatch>,
    index: usize,
    done: bool,
}

impl BatchRows {
    fn new<I, E>(path: &Path, batches: I) -> Self
    where
        I: Iterator<Item = std::result::Result<RecordBatch, E>> + Send + 'static,
        E: std::fmt::Display,
    {
        Self {
            location: path.display().to_string(),
            batches: Box::new(batches.map(|b| b.map_err(|e| e.to_string()))),
            current: None,
            index: 0,
            done: false,
        }
    }
}

impl Iterator for BatchRows {
    type Item = Result<Row>;

    fn next(&mut self) -> Option<Self::Item> {
        while !self.done {
            if let Some(batch) = &self.current {
                let result = batch_row(batch, self.index, &self.location);
                self.index += 1;
                if self.index == batch.num_rows() {
                    self.current = None;
                }
                return Some(result);
            }
            match self.batches.next() {
                Some(Ok(batch)) if batch.num_rows() == 0 => continue,
                Some(Ok(batch)) => {
                    self.current = Some(batch);
                    self.index = 0;
                }
                Some(Err(e)) => {
                    self.done = true;
                    return Some(Err(invalid_data(format!("{}: {e}", self.location))));
                }
                None => self.done = true,
            }
        }
        None
    }
}

/// Parquet, a row group's worth of batches at a time.
struct ParquetRows;

impl ParquetRows {
    fn open(path: &Path) -> Result<BatchRows> {
        let file = File::open(path).map_err(|e| io_error(path, "open", e))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| {
            invalid_data(format!(
                "{}: not a readable Parquet file: {e}",
                path.display()
            ))
        })?;
        let keep: Vec<usize> = builder
            .schema()
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, f)| is_json_representable(f.data_type()))
            .map(|(i, _)| i)
            .collect();
        let mask = ProjectionMask::roots(builder.parquet_schema(), keep);
        let reader = builder
            .with_projection(mask)
            .with_batch_size(BATCH_ROWS)
            .build()
            .map_err(|e| invalid_data(format!("{}: {e}", path.display())))?;
        Ok(BatchRows::new(path, reader))
    }
}

/// Arrow IPC: the file format, or the stream format `datasets` caches in.
fn arrow_rows(path: &Path) -> Result<RowIter> {
    use arrow_ipc::reader::{FileReader, StreamReader};

    let mut input = BufReader::new(File::open(path).map_err(|e| io_error(path, "open", e))?);
    let file_format = input
        .fill_buf()
        .map_err(|e| io_error(path, "read", e))?
        .starts_with(b"ARROW1");
    // The initial reader is ready to use for text-only datasets. Arrow
    // requires projection at construction, so only rebuild it for binary
    // columns. Rewind the same open file even if the path was replaced.
    let project = |schema: &arrow_schema::Schema| -> Option<Vec<usize>> {
        let fields = schema.fields();
        let first = fields
            .iter()
            .position(|f| !is_json_representable(f.data_type()))?;
        let mut keep: Vec<_> = (0..first).collect();
        keep.extend(
            (first + 1..fields.len()).filter(|&i| is_json_representable(fields[i].data_type())),
        );
        Some(keep)
    };
    let rewind = |input: &BufReader<File>| -> Result<BufReader<File>> {
        let mut file = input
            .get_ref()
            .try_clone()
            .map_err(|e| io_error(path, "duplicate", e))?;
        file.rewind().map_err(|e| io_error(path, "rewind", e))?;
        Ok(BufReader::new(file))
    };
    let invalid = |e| invalid_data(format!("{}: {e}", path.display()));
    if file_format {
        let mut reader = FileReader::try_new(input, None).map_err(invalid)?;
        if let Some(keep) = project(&reader.schema()) {
            reader = FileReader::try_new(rewind(reader.get_ref())?, Some(keep)).map_err(invalid)?;
        }
        return Ok(Box::new(BatchRows::new(path, reader)));
    }
    let mut reader = StreamReader::try_new(input, None)
        .map_err(|e| invalid_data(format!("{}: not an Arrow file: {e}", path.display())))?;
    if let Some(keep) = project(&reader.schema()) {
        reader = StreamReader::try_new(rewind(reader.get_ref())?, Some(keep)).map_err(invalid)?;
    }
    Ok(Box::new(BatchRows::new(path, reader)))
}

/// CSV or TSV with a header row; column types are inferred from the head of
/// the file.
fn csv_rows(path: &Path, delimiter: u8) -> Result<RowIter> {
    use arrow_csv::reader::{Format, ReaderBuilder};

    let format = Format::default()
        .with_header(true)
        .with_delimiter(delimiter);
    let mut file = File::open(path).map_err(|e| io_error(path, "open", e))?;
    let (schema, _) = format
        .infer_schema(BufReader::new(&mut file), Some(1000))
        .map_err(|e| invalid_data(format!("{}: {e}", path.display())))?;
    file.rewind().map_err(|e| io_error(path, "rewind", e))?;
    let reader = ReaderBuilder::new(Arc::new(schema))
        .with_format(format)
        .with_batch_size(BATCH_ROWS)
        .build(file)
        .map_err(|e| invalid_data(format!("{}: {e}", path.display())))?;
    Ok(Box::new(BatchRows::new(path, reader)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write(dir: &Path, name: &str, contents: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, contents).unwrap();
        path
    }

    fn rows_of(path: &Path) -> Vec<Row> {
        RowReader::open(path)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap()
    }

    fn names(files: &[PathBuf], root: &Path) -> Vec<String> {
        files
            .iter()
            .map(|p| p.strip_prefix(root).unwrap().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn jsonl_skips_blank_lines_and_reads_crlf_and_a_bom() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(
            dir.path(),
            "a.jsonl",
            "\u{feff}{\"a\": 1}\r\n\n  \n{\"a\": 2}\r\n{\"a\": 3}",
        );
        let rows = rows_of(&path);
        assert_eq!(
            rows.iter()
                .map(|r| r["a"].as_i64().unwrap())
                .collect::<Vec<_>>(),
            [1, 2, 3]
        );
    }

    #[test]
    fn a_bad_line_is_reported_with_its_file_and_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "a.jsonl", "{\"a\": 1}\n\n{broken\n{\"a\": 3}\n");
        let mut reader = RowReader::open(&path).unwrap();
        assert!(reader.next().unwrap().is_ok());
        let err = reader.next().unwrap().unwrap_err().to_string();
        assert!(err.contains("a.jsonl:3"), "{err}");
        // A bad line is skipped over for a caller that tolerates it.
        assert_eq!(reader.next().unwrap().unwrap()["a"], json!(3));
        assert!(reader.next().is_none());

        let path = write(dir.path(), "b.jsonl", "[1, 2]\n");
        let err = RowReader::open(&path).unwrap().next().unwrap().unwrap_err();
        assert!(err.to_string().contains("b.jsonl:1"), "{err}");
        assert!(err.to_string().contains("array"), "{err}");
    }

    #[test]
    fn json_files_are_arrays_wrapped_arrays_objects_or_json_lines() {
        let dir = tempfile::tempdir().unwrap();
        let array = write(dir.path(), "a.json", r#"[{"x": 1}, {"x": 2}]"#);
        assert_eq!(rows_of(&array).len(), 2);
        let wrapped = write(
            dir.path(),
            "b.json",
            r#"{"version": 1, "data": [{"x": 1}]}"#,
        );
        assert_eq!(rows_of(&wrapped).len(), 1);
        let lone = write(dir.path(), "c.json", r#"{"x": {"y": [1]}}"#);
        assert_eq!(rows_of(&lone).len(), 1);
        let lines = write(dir.path(), "d.json", "{\"x\": 1}\n{\"x\": 2}\n{\"x\": 3}\n");
        assert_eq!(rows_of(&lines).len(), 3);
        let bad = write(dir.path(), "e.json", r#"[{"x": 1}, 7]"#);
        let err = RowReader::open(&bad).unwrap().nth(1).unwrap().unwrap_err();
        assert!(err.to_string().contains("row 2"), "{err}");
    }

    #[test]
    fn nested_chat_and_preference_columns_are_one_json_sample() {
        let dir = tempfile::tempdir().unwrap();
        for sample in [
            json!({"messages": [{"role":"user","content":"q"},{"role":"assistant","content":"a"}]}),
            json!({"conversations": [{"from":"human","value":"hello"}]}),
            json!({"prompt":"q","completion":[{"role":"assistant","content":"a"}]}),
            json!({"prompt":"q","chosen":[{"content":"a"}],"rejected":"b"}),
            json!({"text":"hi","tools":[]}),
        ] {
            let path = write(dir.path(), "sample.json", &sample.to_string());
            assert_eq!(rows_of(&path), vec![sample.as_object().unwrap().clone()]);
        }
        for key in WRAPPER_KEYS {
            let path = write(
                dir.path(),
                "wrapper.json",
                &json!({(*key):[{"text":"one"},{"text":"two"}]}).to_string(),
            );
            assert_eq!(rows_of(&path).len(), 2, "{key}");
        }
    }

    #[test]
    fn columnar_rows_release_each_batch_and_stop_at_reader_errors() {
        let batch = batch_of("{\"x\":1}\n{\"x\":2}\n");
        let weak = Arc::downgrade(batch.column(0));
        let mut rows = BatchRows::new(
            Path::new("input.arrow"),
            [
                Ok(RecordBatch::new_empty(batch.schema())),
                Ok(batch),
                Ok(batch_of("{\"x\":3}\n")),
                Err("read failure"),
                Ok(batch_of("{\"x\":4}\n")),
            ]
            .into_iter(),
        );
        assert_eq!(rows.next().unwrap().unwrap()["x"], 1);
        assert!(
            weak.upgrade().is_some(),
            "the partially consumed batch stays columnar"
        );
        assert_eq!(rows.next().unwrap().unwrap()["x"], 2);
        assert!(
            weak.upgrade().is_none(),
            "release the completed batch before reading more"
        );
        assert_eq!(rows.next().unwrap().unwrap()["x"], 3);
        let err = rows.next().unwrap().unwrap_err();
        assert!(
            err.to_string().contains("input.arrow: read failure"),
            "{err}"
        );
        assert!(rows.next().is_none());
    }

    #[test]
    fn sliced_lists_maps_and_overlapping_views_preserve_nested_nulls() {
        use arrow_array::builder::{Int32Builder, MapBuilder, StringBuilder};
        use arrow_array::{FixedSizeListArray, Int32Array, LargeListViewArray, ListArray};
        use arrow_schema::Field;

        let parts = vec![Some(vec![Some(0), Some(1)]), Some(vec![Some(2), None])];
        let list = ListArray::from_iter_primitive::<Int32Type, _, _>(parts.clone()).slice(1, 1);
        let fixed =
            FixedSizeListArray::from_iter_primitive::<Int32Type, _, _>(parts, 2).slice(1, 1);
        for array in [&list as &dyn ArrowArray, &fixed] {
            assert_eq!(
                arrow_value_at(array, 0, "test").unwrap(),
                Some(json!([2, null]))
            );
        }
        let views = LargeListViewArray::new(
            Arc::new(Field::new("item", DataType::Int32, true)),
            vec![2_i64, 0, 1].into(),
            vec![1_i64, 3, 0].into(),
            Arc::new(Int32Array::from(vec![Some(7), None, Some(9)])),
            None,
        );
        for (i, expected) in [json!([9]), json!([7, null, 9]), json!([])]
            .into_iter()
            .enumerate()
        {
            assert_eq!(arrow_value_at(&views, i, "test").unwrap(), Some(expected));
        }
        let mut map = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
        map.keys().append_value("first");
        map.values().append_value(1);
        map.append(true).unwrap();
        map.keys().append_value("second");
        map.values().append_null();
        map.append(true).unwrap();
        let sliced = map.finish().slice(1, 1);
        assert_eq!(
            arrow_value_at(&sliced, 0, "test").unwrap(),
            Some(json!({"second":null}))
        );
    }

    /// Write `rows` (as JSONL text) out as a record batch.
    fn batch_of(jsonl: &str) -> RecordBatch {
        use arrow_json::ReaderBuilder;
        use arrow_json::reader::infer_json_schema_from_seekable;
        let mut cursor = std::io::Cursor::new(jsonl.as_bytes().to_vec());
        let (schema, _) = infer_json_schema_from_seekable(&mut cursor, None).unwrap();
        ReaderBuilder::new(Arc::new(schema))
            .build(std::io::Cursor::new(jsonl.as_bytes().to_vec()))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
    }

    const NESTED: &str = concat!(
        r#"{"id": 1, "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], "note": "x"}"#,
        "\n",
        r#"{"id": 2, "messages": [{"role": "user", "content": "q"}]}"#,
        "\n",
    );

    #[test]
    fn parquet_rows_keep_nested_columns_and_leave_nulls_out() {
        let dir = tempfile::tempdir().unwrap();
        let batch = batch_of(NESTED);
        let path = dir.path().join("a.parquet");
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            File::create(&path).unwrap(),
            batch.schema(),
            None,
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let rows = rows_of(&path);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["messages"][1]["content"], json!("yo"));
        assert_eq!(rows[0]["note"], json!("x"));
        assert!(!rows[1].contains_key("note"), "a null is an absent key");
    }

    #[test]
    fn binary_columns_are_projected_out_of_parquet_and_both_ipc_formats() {
        use arrow_array::{ArrayRef, BinaryArray, Int64Array};
        use arrow_schema::{Field, Schema};
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("image", DataType::Binary, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![7])) as ArrayRef,
                Arc::new(BinaryArray::from(vec![&b"\x89PNG"[..]])) as ArrayRef,
            ],
        )
        .unwrap();
        let path = dir.path().join("a.parquet");
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(File::create(&path).unwrap(), schema, None)
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let ipc = dir.path().join("file.arrow");
        let mut file =
            arrow_ipc::writer::FileWriter::try_new(File::create(&ipc).unwrap(), batch.schema_ref())
                .unwrap();
        file.write(&batch).unwrap();
        file.finish().unwrap();
        let stream = dir.path().join("stream.arrow");
        let mut writer = arrow_ipc::writer::StreamWriter::try_new(
            File::create(&stream).unwrap(),
            batch.schema_ref(),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        for input in [path, ipc, stream] {
            let rows = rows_of(&input);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["n"], json!(7));
            assert!(!rows[0].contains_key("image"));
        }
    }

    #[test]
    fn arrow_ipc_files_and_streams_are_read() {
        let dir = tempfile::tempdir().unwrap();
        let batch = batch_of(NESTED);

        let file_path = dir.path().join("file.arrow");
        let mut writer = arrow_ipc::writer::FileWriter::try_new(
            File::create(&file_path).unwrap(),
            &batch.schema(),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();

        let stream_path = dir.path().join("stream.arrow");
        let mut writer = arrow_ipc::writer::StreamWriter::try_new(
            File::create(&stream_path).unwrap(),
            &batch.schema(),
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();

        for path in [file_path, stream_path] {
            let rows = rows_of(&path);
            assert_eq!(rows.len(), 2, "{}", path.display());
            assert_eq!(rows[0]["messages"][0]["role"], json!("user"));
        }
    }

    #[test]
    fn csv_and_tsv_have_a_header_and_typed_columns() {
        let dir = tempfile::tempdir().unwrap();
        let csv = write(
            dir.path(),
            "a.csv",
            "q,a,n\nwhy,\"because, so\",3\nhow,by hand,4\n",
        );
        let rows = rows_of(&csv);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["a"], json!("because, so"));
        assert_eq!(rows[1]["n"], json!(4));
        let tsv = write(dir.path(), "a.tsv", "q\ta\nwhy\tbecause, so\n");
        assert_eq!(rows_of(&tsv)[0]["a"], json!("because, so"));
    }

    #[test]
    fn a_reader_goes_through_every_file_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let a = write(dir.path(), "a.jsonl", "{\"i\": 1}\n{\"i\": 2}\n");
        let b = write(dir.path(), "b.jsonl", "{\"i\": 3}\n");
        let reader = RowReader::from_files(vec![a, b]);
        assert_eq!(reader.files().len(), 2);
        let all: Vec<i64> = reader.map(|r| r.unwrap()["i"].as_i64().unwrap()).collect();
        assert_eq!(all, [1, 2, 3]);
    }

    #[test]
    fn a_missing_file_is_an_error_not_an_empty_dataset() {
        let dir = tempfile::tempdir().unwrap();
        assert!(RowReader::open(dir.path().join("nope.jsonl")).is_err());
        assert!(RowReader::open(dir.path()).is_err(), "an empty directory");
    }

    #[test]
    fn the_train_split_is_chosen_and_every_shard_of_it_is_read_in_order() {
        let dir = tempfile::tempdir().unwrap();
        for name in [
            "data/train-00001-of-00003.parquet",
            "data/train-00000-of-00003.parquet",
            "data/train-00002-of-00003.parquet",
            "data/test-00000-of-00001.parquet",
            "data/validation-00000-of-00001.parquet",
            "README.md",
            "dataset_info.json",
        ] {
            write(dir.path(), name, "x");
        }
        let files = resolve_files(dir.path()).unwrap();
        assert_eq!(
            names(&files, dir.path()),
            [
                "data/train-00000-of-00003.parquet",
                "data/train-00001-of-00003.parquet",
                "data/train-00002-of-00003.parquet"
            ]
        );
    }

    #[test]
    fn a_directory_without_a_split_name_is_all_train() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "data.jsonl", "{}");
        write(dir.path(), "extra/more.jsonl", "{}");
        write(dir.path(), "test.jsonl", "{}");
        let files = resolve_files(dir.path()).unwrap();
        assert_eq!(
            names(&files, dir.path()),
            ["data.jsonl", "extra/more.jsonl"]
        );
    }

    #[test]
    fn one_container_kind_is_chosen_per_dataset() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "train.parquet", "x");
        write(dir.path(), "train.jsonl", "{}");
        write(dir.path(), "train.csv", "a\n1\n");
        let files = resolve_files(dir.path()).unwrap();
        assert_eq!(names(&files, dir.path()), ["train.jsonl"]);
    }

    #[test]
    fn a_directory_of_only_other_splits_still_loads() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "test.jsonl", "{}");
        write(dir.path(), "validation.jsonl", "{}");
        let files = resolve_files(dir.path()).unwrap();
        assert_eq!(names(&files, dir.path()), ["validation.jsonl"]);
    }

    #[test]
    fn the_huggingface_cache_reads_its_newest_snapshot_through_links() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let blobs = dir.path().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let old_blob = write(&blobs, "1111", "{\"v\": \"old\"}\n");
        let new_blob = write(&blobs, "2222", "{\"v\": \"new\"}\n");
        let base_time =
            std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        for (i, (rev, blob)) in [("aaa", old_blob), ("bbb", new_blob)]
            .into_iter()
            .enumerate()
        {
            let snap_rev = dir.path().join("snapshots").join(rev);
            let snap = snap_rev.join("data");
            std::fs::create_dir_all(&snap).unwrap();
            symlink(&blob, snap.join("train-00000-of-00001.jsonl")).unwrap();
            // Deterministic modification times for the two snapshot directories.
            let mtime = base_time + std::time::Duration::from_secs((i as u64 + 1) * 10);
            std::fs::File::open(&snap_rev)
                .unwrap()
                .set_modified(mtime)
                .unwrap();
        }
        let rows = rows_of(dir.path());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["v"], json!("new"));
    }

    #[test]
    fn cache_files_and_hidden_files_are_not_data() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "cache-1234.arrow", "x");
        write(dir.path(), ".hidden/train.jsonl", "{}");
        write(dir.path(), "state.json", "{}");
        assert!(resolve_files(dir.path()).is_err());
    }

    #[test]
    fn direct_arrow_batch_conversion_handles_scalars_lists_structs_dicts_and_nulls() {
        use arrow_array::builder::{ListBuilder, StringBuilder, StructBuilder};
        use arrow_array::{
            ArrayRef, BooleanArray, DictionaryArray, Float64Array, Int64Array, StringArray,
        };
        use arrow_schema::{Field, Fields, Schema};

        let msg_fields = Fields::from(vec![
            Field::new("role", DataType::Utf8, false),
            Field::new("content", DataType::Utf8, true),
        ]);
        let mut msg_list = ListBuilder::new(StructBuilder::from_fields(msg_fields.clone(), 2));
        {
            let sb = msg_list.values();
            sb.field_builder::<StringBuilder>(0)
                .unwrap()
                .append_value("user");
            sb.field_builder::<StringBuilder>(1)
                .unwrap()
                .append_value("hello");
            sb.append(true);
            sb.field_builder::<StringBuilder>(0)
                .unwrap()
                .append_value("assistant");
            sb.field_builder::<StringBuilder>(1).unwrap().append_null();
            sb.append(true);
            msg_list.append(true);

            // Second row: null list
            msg_list.append(false);
        }

        let dict_vals = StringArray::from(vec!["alpha", "beta"]);
        let dict_keys = arrow_array::Int32Array::from(vec![Some(1), Some(0)]);
        let dict_col = DictionaryArray::try_new(dict_keys, Arc::new(dict_vals)).unwrap();

        let schema = Arc::new(Schema::new(vec![
            Field::new("text", DataType::Utf8, true),
            Field::new("count", DataType::Int64, true),
            Field::new("score", DataType::Float64, true),
            Field::new("ok", DataType::Boolean, true),
            Field::new(
                "messages",
                DataType::List(Arc::new(Field::new(
                    "item",
                    DataType::Struct(msg_fields),
                    true,
                ))),
                true,
            ),
            Field::new(
                "tag",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                false,
            ),
        ]));

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![Some("hi"), None])) as ArrayRef,
                Arc::new(Int64Array::from(vec![Some(42), None])) as ArrayRef,
                Arc::new(Float64Array::from(vec![Some(1.5), Some(f64::NAN)])) as ArrayRef,
                Arc::new(BooleanArray::from(vec![Some(true), Some(false)])) as ArrayRef,
                Arc::new(msg_list.finish()) as ArrayRef,
                Arc::new(dict_col) as ArrayRef,
            ],
        )
        .unwrap();

        let out = BatchRows::new(
            Path::new("test.arrow"),
            std::iter::once(Ok::<_, String>(batch)),
        )
        .collect::<Result<Vec<_>>>()
        .unwrap();
        assert_eq!(out.len(), 2);

        let r0 = &out[0];
        assert_eq!(r0["text"], json!("hi"));
        assert_eq!(r0["count"], json!(42));
        assert_eq!(r0["score"], json!(1.5));
        assert_eq!(r0["ok"], json!(true));
        assert_eq!(r0["tag"], json!("beta"));
        assert_eq!(
            r0["messages"],
            json!([{"role": "user", "content": "hello"}, {"role": "assistant"}])
        );

        let r1 = &out[1];
        assert!(!r1.contains_key("text"));
        assert!(!r1.contains_key("count"));
        assert!(!r1.contains_key("score")); // NaN maps to omitted
        assert!(!r1.contains_key("messages"));
        assert_eq!(r1["ok"], json!(false));
        assert_eq!(r1["tag"], json!("alpha"));
    }

    #[test]
    fn parallel_jsonl_bytes_parser_matches_streaming_reader_on_skewed_input() {
        let mut raw = String::from("\u{feff}");
        for i in 0..80 {
            let body_len = if i >= 72 { 8192 } else { 16 };
            let text: String = std::iter::repeat_n('x', body_len).collect();
            raw.push_str(&format!("{{\"id\": {i}, \"text\": \"{text}\"}}\r\n"));
            if i % 10 == 0 {
                raw.push_str("   \n");
            }
        }
        raw.push_str("{broken_json\n");
        raw.push_str("{\"id\": 999, \"text\": \"tail\"}");

        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "skewed.jsonl", &raw);
        let serial: Vec<Result<Row>> = RowReader::open(&path).unwrap().collect();
        let parallel = parse_jsonl_bytes_parallel(raw.as_bytes(), &path);
        assert_eq!(serial.len(), parallel.len());
        for (a, b) in serial.iter().zip(parallel.iter()) {
            match (a, b) {
                (Ok(ra), Ok(rb)) => assert_eq!(ra, rb),
                (Err(ea), Err(eb)) => assert_eq!(ea.to_string(), eb.to_string()),
                _ => panic!("serial vs parallel result kind diverged"),
            }
        }
    }
}
