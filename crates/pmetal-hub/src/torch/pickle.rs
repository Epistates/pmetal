//! A restricted unpickler for PyTorch state dicts.
//!
//! A `.pt` / `.bin` file's `data.pkl` is a Python pickle, which in general can
//! run arbitrary code on load. This interpreter understands only the opcodes
//! `torch.save` emits for plain containers and tensors, and builds objects
//! only for a short allow-list of globals (`OrderedDict` and the tensor
//! rebuilders). Anything else is an error, never an execution: there is no
//! path from file bytes to calling anything.

use pmetal_core::{PMetalError, Result};
use std::collections::HashMap;
use std::rc::Rc;

/// Maximum total elements stored across all tuples, lists, and dicts in one
/// pickle document, bounding memory against hostile `DUP`/`MEMO` amplification.
const MAX_CONTAINER_ITEMS: usize = 8_000_000;
/// Maximum tensors a single pickle document may declare (matches `torch::MAX_TENSORS`).
const MAX_TENSORS: usize = 1_000_000;
/// Maximum depth of the unpickler operand stack.
const MAX_STACK_ITEMS: usize = 2_000_000;
/// Maximum distinct entries stored in the memo table.
const MAX_MEMO_ENTRIES: usize = 2_000_000;
/// Maximum tensor rank accepted (matches PyTorch's `TORCH_MAX_DIMS`).
const MAX_TENSOR_RANK: usize = 64;

/// Element type of a tensor storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TorchDtype {
    /// 32-bit float.
    F32,
    /// 64-bit float.
    F64,
    /// 16-bit float.
    F16,
    /// bfloat16.
    Bf16,
    /// 8-bit float, 4 exponent bits (`float8_e4m3fn`).
    F8E4M3,
    /// 8-bit float, 5 exponent bits.
    F8E5M2,
    /// 64-bit integer.
    I64,
    /// 32-bit integer.
    I32,
    /// 16-bit integer.
    I16,
    /// 8-bit integer.
    I8,
    /// Unsigned byte.
    U8,
    /// Boolean (one byte).
    Bool,
}

impl TorchDtype {
    fn from_storage_class(name: &str) -> Option<Self> {
        Some(match name {
            "FloatStorage" => Self::F32,
            "DoubleStorage" => Self::F64,
            "HalfStorage" => Self::F16,
            "BFloat16Storage" => Self::Bf16,
            "Float8_e4m3fnStorage" => Self::F8E4M3,
            "Float8_e5m2Storage" => Self::F8E5M2,
            "LongStorage" => Self::I64,
            "IntStorage" => Self::I32,
            "ShortStorage" => Self::I16,
            "CharStorage" => Self::I8,
            "ByteStorage" => Self::U8,
            "BoolStorage" => Self::Bool,
            _ => return None,
        })
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::Bool | Self::F8E4M3 | Self::F8E5M2 => 1,
        }
    }

    /// The name safetensors uses for this element type.
    pub fn safetensors_name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
        }
    }
}

/// A reference to a storage file inside the archive.
#[derive(Debug, Clone)]
pub(crate) struct StorageRef {
    /// The `data/<key>` entry name.
    pub(crate) key: String,
    /// Element type.
    pub(crate) dtype: TorchDtype,
}

/// A tensor as a view into a storage.
#[derive(Debug, Clone)]
pub(crate) struct TensorRef {
    /// The backing storage.
    pub(crate) storage: StorageRef,
    /// Offset into the storage, in elements.
    pub(crate) offset: usize,
    /// Shape.
    pub(crate) shape: Vec<usize>,
    /// Strides, in elements.
    pub(crate) stride: Vec<usize>,
}

/// A loaded pickle object graph backed by flat arenas.
///
/// Storing tuples, lists, and dicts by arena index instead of `Rc<RefCell<_>>`
/// makes reference-cycle leaks (e.g. `EMPTY_DICT` + `DUP` + `SETITEM`), stack
/// overflow on `Drop`, and `RefCell` borrow conflicts impossible by construction.
#[derive(Debug)]
pub(crate) struct PickleDoc {
    root: Obj,
    #[allow(dead_code)] // Retained so arena indices stay valid while the doc lives.
    tuples: Vec<Vec<Obj>>,
    #[allow(dead_code)] // Retained so arena indices stay valid while the doc lives.
    lists: Vec<Vec<Obj>>,
    dicts: Vec<Vec<(Obj, Obj)>>,
}

impl PickleDoc {
    /// The root value popped by `STOP`.
    pub(crate) fn root(&self) -> &Obj {
        &self.root
    }

    /// The `(key, value)` pairs, if `obj` is a dict.
    pub(crate) fn dict_items(&self, obj: &Obj) -> Option<&[(Obj, Obj)]> {
        match obj {
            Obj::Dict(id) => self.dicts.get(*id).map(Vec::as_slice),
            _ => None,
        }
    }
}

/// Compact 8-byte `Copy` stack/container value with zero drop glue.
#[derive(Debug, Clone, Copy)]
enum Val {
    None,
    Int(i32),
    BigInt(u32),
    Str(u32),
    Tuple(u32),
    List(u32),
    Dict(u32),
    Global(u32),
    Storage(u32),
    Tensor(u32),
    Opaque,
    Mark,
}

#[inline]
fn to_u32(len: usize, what: &'static str) -> Result<u32> {
    u32::try_from(len).map_err(|_| bad(what))
}

#[inline]
fn fnv1a_slot(bytes: &[u8]) -> usize {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    (h as usize) & 127
}

const SPARSE_MEMO_SMALL: usize = 32;

/// Hybrid dense/sparse memo table: PyTorch checkpoints emit dense sequential
/// memo IDs (`MEMOIZE`/`BINPUT`/`LONG_BINPUT`), small sparse bursts stay in a
/// flat `Vec`, and larger sparse hostile IDs fall back to `HashMap`.
#[derive(Default)]
struct MemoTable {
    dense: Vec<Option<Val>>,
    sparse_small: Vec<(u32, Val)>,
    sparse: Option<HashMap<u32, Val>>,
}

impl MemoTable {
    #[inline]
    fn len(&self) -> usize {
        self.dense.len()
            + self
                .sparse
                .as_ref()
                .map_or(self.sparse_small.len(), HashMap::len)
    }

    #[inline]
    fn insert(&mut self, key: u32, val: Val) -> Result<()> {
        let idx = key as usize;
        if idx < self.dense.len() {
            self.dense[idx] = Some(val);
            return Ok(());
        }
        if idx == self.dense.len() {
            if self.len() >= MAX_MEMO_ENTRIES {
                return Err(bad("pickle memo table limit exceeded"));
            }
            self.dense.push(Some(val));
            return Ok(());
        }
        let dense_len = self.dense.len();
        if let Some(map) = &mut self.sparse {
            if !map.contains_key(&key) && dense_len + map.len() >= MAX_MEMO_ENTRIES {
                return Err(bad("pickle memo table limit exceeded"));
            }
            map.insert(key, val);
        } else if let Some(entry) = self.sparse_small.iter_mut().find(|(k, _)| *k == key) {
            entry.1 = val;
        } else {
            if self.len() >= MAX_MEMO_ENTRIES {
                return Err(bad("pickle memo table limit exceeded"));
            }
            if self.sparse_small.len() < SPARSE_MEMO_SMALL {
                self.sparse_small.push((key, val));
            } else {
                let mut map = HashMap::with_capacity(SPARSE_MEMO_SMALL + 1);
                for (k, v) in self.sparse_small.drain(..) {
                    map.insert(k, v);
                }
                map.insert(key, val);
                self.sparse = Some(map);
            }
        }
        Ok(())
    }

    #[inline]
    fn get(&self, key: u32) -> Option<Val> {
        let idx = key as usize;
        if idx < self.dense.len() {
            self.dense[idx]
        } else if let Some(map) = &self.sparse {
            map.get(&key).copied()
        } else {
            self.sparse_small
                .iter()
                .find_map(|&(k, v)| (k == key).then_some(v))
        }
    }
}

#[derive(Clone, Copy)]
enum StorageKey {
    Str(u32),
    Int(i32),
    BigInt(u32),
}

struct RawStorage {
    key: StorageKey,
    dtype: TorchDtype,
}

struct RawTensor {
    storage_id: u32,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

const TUPLE_PAGE_CAP: usize = 256;
const LIST_CHUNK_CAP: usize = 256;
const TENSOR_PAGE_CAP: usize = 64;
const NO_CHUNK: u32 = u32::MAX;

#[derive(Default, Clone, Copy)]
struct ListHead {
    first: u32,
    last: u32,
}

struct ListChunk {
    next: u32,
    items: Vec<Val>,
}

/// Arena storing container bodies, a flat string byte arena, and raw payloads.
struct Arena {
    /// Paged backing store for immutable tuples: `(page, offset, len)` slices.
    tuple_pages: Vec<Vec<Val>>,
    tuples: Vec<(u32, u32, u32)>,
    /// Linked fixed-cap chunk lists: avoids realloc/copy storms on large lists.
    list_heads: Vec<ListHead>,
    list_chunks: Vec<ListChunk>,
    dicts: Vec<Vec<(Val, Val)>>,
    /// Side table for integers outside `i32::MIN..=i32::MAX`.
    big_ints: Vec<i64>,
    /// Flat UTF-8 byte buffer for all interned strings.
    str_bytes: String,
    /// `(offset, len)` byte spans into `str_bytes`.
    str_spans: Vec<(u32, u32)>,
    str_cache: [u32; 128],
    globals: Vec<(u32, u32)>,
    storages: Vec<RawStorage>,
    /// Paged tensor table to avoid power-of-two realloc copies of `RawTensor`.
    tensor_pages: Vec<Vec<Option<RawTensor>>>,
    tensor_refs: Vec<u32>,
    tensor_len: usize,
    total_items: usize,
}

impl Default for Arena {
    fn default() -> Self {
        Self {
            tuple_pages: Vec::new(),
            tuples: Vec::new(),
            list_heads: Vec::new(),
            list_chunks: Vec::new(),
            dicts: Vec::new(),
            big_ints: Vec::new(),
            str_bytes: String::new(),
            str_spans: Vec::new(),
            str_cache: [u32::MAX; 128],
            globals: Vec::new(),
            storages: Vec::new(),
            tensor_pages: Vec::new(),
            tensor_refs: Vec::new(),
            tensor_len: 0,
            total_items: 0,
        }
    }
}

impl Arena {
    #[inline]
    fn push_int(&mut self, v: i64) -> Result<Val> {
        if let Ok(small) = i32::try_from(v) {
            Ok(Val::Int(small))
        } else {
            let id = to_u32(self.big_ints.len(), "pickle integer limit exceeded")?;
            self.big_ints.push(v);
            Ok(Val::BigInt(id))
        }
    }

    #[inline]
    fn int_of(&self, val: Val) -> Option<i64> {
        match val {
            Val::Int(v) => Some(i64::from(v)),
            Val::BigInt(id) => self.big_ints.get(id as usize).copied(),
            _ => None,
        }
    }

    #[inline]
    fn str_of(&self, id: u32) -> &str {
        let (off, len) = self.str_spans[id as usize];
        let start = off as usize;
        &self.str_bytes[start..start + len as usize]
    }

    fn intern_str(&mut self, s: &str) -> Result<u32> {
        let slot = fnv1a_slot(s.as_bytes());
        let cached = self.str_cache[slot];
        if cached != u32::MAX && self.str_of(cached) == s {
            return Ok(cached);
        }
        let off = to_u32(self.str_bytes.len(), "pickle string arena limit exceeded")?;
        let len = to_u32(s.len(), "pickle string limit exceeded")?;
        let id = to_u32(self.str_spans.len(), "pickle string limit exceeded")?;
        self.str_bytes.push_str(s);
        self.str_spans.push((off, len));
        self.str_cache[slot] = id;
        Ok(id)
    }

    fn intern_global(&mut self, module: u32, name: u32) -> Result<u32> {
        if let Some(pos) = self
            .globals
            .iter()
            .position(|&(m, n)| m == module && n == name)
        {
            return Ok(pos as u32);
        }
        let id = to_u32(self.globals.len(), "pickle global limit exceeded")?;
        self.globals.push((module, name));
        Ok(id)
    }

    fn reserve_items(&mut self, count: usize) -> Result<()> {
        self.total_items = self
            .total_items
            .checked_add(count)
            .filter(|&n| n <= MAX_CONTAINER_ITEMS)
            .ok_or_else(|| bad("pickle container item limit exceeded"))?;
        Ok(())
    }

    fn alloc_tuple_slot(&mut self, len: usize) -> Result<(u32, u32)> {
        if len == 0 {
            return Ok((0, 0));
        }
        let fit = self
            .tuple_pages
            .last()
            .is_some_and(|p| p.capacity() - p.len() >= len);
        if !fit {
            let cap = if len > TUPLE_PAGE_CAP {
                len
            } else if self.tuple_pages.is_empty() {
                32.max(len)
            } else {
                TUPLE_PAGE_CAP
            };
            self.tuple_pages.push(Vec::with_capacity(cap));
        }
        let page_id = to_u32(self.tuple_pages.len() - 1, "pickle tuple limit exceeded")?;
        let offset = to_u32(
            self.tuple_pages[page_id as usize].len(),
            "pickle tuple limit exceeded",
        )?;
        Ok((page_id, offset))
    }

    fn new_tuple_slice(&mut self, items: &[Val]) -> Result<Val> {
        self.reserve_items(items.len().max(1))?;
        let len = to_u32(items.len(), "pickle tuple limit exceeded")?;
        let (page_id, offset) = self.alloc_tuple_slot(items.len())?;
        if !items.is_empty() {
            self.tuple_pages[page_id as usize].extend_from_slice(items);
        }
        let id = to_u32(self.tuples.len(), "pickle tuple limit exceeded")?;
        self.tuples.push((page_id, offset, len));
        Ok(Val::Tuple(id))
    }

    fn new_tuple_drain(&mut self, stack: &mut Vec<Val>, start: usize) -> Result<Val> {
        let count = stack.len() - start;
        self.reserve_items(count.max(1))?;
        let len = to_u32(count, "pickle tuple limit exceeded")?;
        let (page_id, offset) = self.alloc_tuple_slot(count)?;
        if count > 0 {
            self.tuple_pages[page_id as usize].extend(stack.drain(start..));
        }
        let id = to_u32(self.tuples.len(), "pickle tuple limit exceeded")?;
        self.tuples.push((page_id, offset, len));
        Ok(Val::Tuple(id))
    }

    fn new_empty_list(&mut self) -> Result<Val> {
        self.reserve_items(1)?;
        let id = to_u32(self.list_heads.len(), "pickle list limit exceeded")?;
        self.list_heads.push(ListHead {
            first: NO_CHUNK,
            last: NO_CHUNK,
        });
        Ok(Val::List(id))
    }

    fn new_list_drain(&mut self, stack: &mut Vec<Val>, start: usize) -> Result<Val> {
        let id = to_u32(self.list_heads.len(), "pickle list limit exceeded")?;
        let count = stack.len() - start;
        self.reserve_items(count.max(1))?;
        if count == 0 {
            self.list_heads.push(ListHead {
                first: NO_CHUNK,
                last: NO_CHUNK,
            });
            return Ok(Val::List(id));
        }
        let chunk_id = to_u32(self.list_chunks.len(), "pickle list limit exceeded")?;
        let mut items = Vec::with_capacity(count);
        items.extend(stack.drain(start..));
        self.list_chunks.push(ListChunk {
            next: NO_CHUNK,
            items,
        });
        self.list_heads.push(ListHead {
            first: chunk_id,
            last: chunk_id,
        });
        Ok(Val::List(id))
    }

    fn list_append_slice(&mut self, list_id: u32, items: &[Val]) -> Result<()> {
        let mut remaining = items;
        while !remaining.is_empty() {
            let head = self.list_heads[list_id as usize];
            if head.last != NO_CHUNK {
                let chunk = &mut self.list_chunks[head.last as usize];
                let avail = chunk.items.capacity() - chunk.items.len();
                if avail > 0 {
                    let take = avail.min(remaining.len());
                    chunk.items.extend_from_slice(&remaining[..take]);
                    remaining = &remaining[take..];
                    continue;
                }
            }
            let cap = if remaining.len() >= LIST_CHUNK_CAP {
                LIST_CHUNK_CAP
            } else if head.first == NO_CHUNK {
                remaining.len().max(4)
            } else {
                let prev_cap = self.list_chunks[head.last as usize].items.capacity();
                (prev_cap * 4)
                    .clamp(16, LIST_CHUNK_CAP)
                    .max(remaining.len())
            };
            let take = cap.min(remaining.len());
            let new_id = to_u32(self.list_chunks.len(), "pickle list limit exceeded")?;
            let mut vec = Vec::with_capacity(cap);
            vec.extend_from_slice(&remaining[..take]);
            self.list_chunks.push(ListChunk {
                next: NO_CHUNK,
                items: vec,
            });
            if head.first == NO_CHUNK {
                self.list_heads[list_id as usize] = ListHead {
                    first: new_id,
                    last: new_id,
                };
            } else {
                self.list_chunks[head.last as usize].next = new_id;
                self.list_heads[list_id as usize].last = new_id;
            }
            remaining = &remaining[take..];
        }
        Ok(())
    }

    fn new_dict(&mut self, pairs: Vec<(Val, Val)>) -> Result<Val> {
        self.reserve_items(pairs.len().saturating_mul(2).max(1))?;
        self.push_dict_precharged(pairs)
    }

    fn push_dict_precharged(&mut self, pairs: Vec<(Val, Val)>) -> Result<Val> {
        let id = to_u32(self.dicts.len(), "pickle dict limit exceeded")?;
        self.dicts.push(pairs);
        Ok(Val::Dict(id))
    }

    #[inline]
    fn tuple_by_id(&self, id: u32) -> &[Val] {
        let (page_id, off, len) = self.tuples[id as usize];
        if len == 0 {
            return &[];
        }
        let start = off as usize;
        &self.tuple_pages[page_id as usize][start..start + len as usize]
    }

    fn tuple_slice(&self, val: Val) -> Option<&[Val]> {
        match val {
            Val::Tuple(id) => self.tuples.get(id as usize).map(|&(page_id, off, len)| {
                if len == 0 {
                    &[]
                } else {
                    let start = off as usize;
                    &self.tuple_pages[page_id as usize][start..start + len as usize]
                }
            }),
            _ => None,
        }
    }

    fn dict_set_one(&mut self, dict: Val, k: Val, v: Val) -> Result<()> {
        let Val::Dict(id) = dict else {
            return Err(bad("SETITEM(S) on a non-dict"));
        };
        self.reserve_items(2)?;
        self.dicts[id as usize].push((k, v));
        Ok(())
    }

    fn dict_set_drain(&mut self, dict: Val, stack: &mut Vec<Val>, start: usize) -> Result<()> {
        let Val::Dict(id) = dict else {
            return Err(bad("SETITEM(S) on a non-dict"));
        };
        let count = stack.len() - start;
        if count % 2 != 0 {
            return Err(bad(
                "SETITEMS/DICT expects an even number of key/value items",
            ));
        }
        self.reserve_items(count)?;
        let d = &mut self.dicts[id as usize];
        d.reserve_exact(count / 2);
        let mut iter = stack.drain(start..);
        while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
            d.push((k, v));
        }
        Ok(())
    }

    fn list_push(&mut self, list: Val, item: Val) -> Result<()> {
        let Val::List(id) = list else {
            return Err(bad("APPEND(S) on a non-list"));
        };
        self.reserve_items(1)?;
        self.list_append_slice(id, &[item])
    }

    fn list_extend_drain(&mut self, list: Val, stack: &mut Vec<Val>, start: usize) -> Result<()> {
        let Val::List(id) = list else {
            return Err(bad("APPEND(S) on a non-list"));
        };
        let count = stack.len() - start;
        self.reserve_items(count)?;
        if count == 0 {
            return Ok(());
        }
        let mut cursor = start;
        let end = stack.len();
        while cursor < end {
            let head = self.list_heads[id as usize];
            if head.last != NO_CHUNK {
                let chunk = &mut self.list_chunks[head.last as usize];
                let avail = chunk.items.capacity() - chunk.items.len();
                if avail > 0 {
                    let take = avail.min(end - cursor);
                    chunk.items.extend_from_slice(&stack[cursor..cursor + take]);
                    cursor += take;
                    continue;
                }
            }
            let rem = end - cursor;
            let cap = if rem >= LIST_CHUNK_CAP {
                LIST_CHUNK_CAP
            } else if head.first == NO_CHUNK {
                rem.max(4)
            } else {
                let prev_cap = self.list_chunks[head.last as usize].items.capacity();
                (prev_cap * 4).clamp(16, LIST_CHUNK_CAP).max(rem)
            };
            let take = cap.min(rem);
            let new_id = to_u32(self.list_chunks.len(), "pickle list limit exceeded")?;
            let mut vec = Vec::with_capacity(cap);
            vec.extend_from_slice(&stack[cursor..cursor + take]);
            self.list_chunks.push(ListChunk {
                next: NO_CHUNK,
                items: vec,
            });
            if head.first == NO_CHUNK {
                self.list_heads[id as usize] = ListHead {
                    first: new_id,
                    last: new_id,
                };
            } else {
                self.list_chunks[head.last as usize].next = new_id;
                self.list_heads[id as usize].last = new_id;
            }
            cursor += take;
        }
        stack.truncate(start);
        Ok(())
    }

    fn push_tensor(&mut self, t: RawTensor) -> Result<Val> {
        if self.tensor_len >= MAX_TENSORS {
            return Err(bad("pickle tensor limit exceeded"));
        }
        let cost = t
            .shape
            .len()
            .checked_add(t.stride.len())
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| bad("pickle container item limit exceeded"))?;
        self.reserve_items(cost)?;
        let id = to_u32(self.tensor_len, "pickle tensor limit exceeded")?;
        let need_page = self
            .tensor_pages
            .last()
            .is_none_or(|p| p.len() == p.capacity());
        if need_page {
            let cap = match self.tensor_pages.len() {
                0 => 16,
                1 => 32,
                _ => TENSOR_PAGE_CAP,
            };
            self.tensor_pages.push(Vec::with_capacity(cap));
        }
        if let Some(page) = self.tensor_pages.last_mut() {
            page.push(Some(t));
        }
        self.tensor_refs.push(0);
        self.tensor_len += 1;
        Ok(Val::Tensor(id))
    }

    fn tensor_slot_mut(&mut self, id: u32) -> &mut Option<RawTensor> {
        let mut idx = id as usize;
        for page in &mut self.tensor_pages {
            if idx < page.len() {
                return &mut page[idx];
            }
            idx -= page.len();
        }
        unreachable!("tensor id out of bounds")
    }

    fn count_tensor_ref(&mut self, val: Val) {
        if let Val::Tensor(id) = val {
            self.tensor_refs[id as usize] = self.tensor_refs[id as usize].saturating_add(1);
        }
    }

    fn storage_ref(&self, id: u32) -> StorageRef {
        let raw = &self.storages[id as usize];
        let key = match raw.key {
            StorageKey::Str(s_id) => self.str_of(s_id).to_owned(),
            StorageKey::Int(i) => i.to_string(),
            StorageKey::BigInt(b_id) => self.big_ints[b_id as usize].to_string(),
        };
        StorageRef {
            key,
            dtype: raw.dtype,
        }
    }

    fn take_tensor(&mut self, id: u32) -> TensorRef {
        let idx = id as usize;
        let rem = self.tensor_refs[idx];
        if rem <= 1
            && let Some(t) = self.tensor_slot_mut(id).take()
        {
            return TensorRef {
                storage: self.storage_ref(t.storage_id),
                offset: t.offset,
                shape: t.shape,
                stride: t.stride,
            };
        }
        if rem > 1 {
            self.tensor_refs[idx] = rem - 1;
        }
        let mut slot_idx = idx;
        for page in &self.tensor_pages {
            if slot_idx < page.len() {
                return match page[slot_idx].as_ref() {
                    Some(t) => TensorRef {
                        storage: self.storage_ref(t.storage_id),
                        offset: t.offset,
                        shape: t.shape.clone(),
                        stride: t.stride.clone(),
                    },
                    None => unreachable!("tensor refcount mismatch"),
                };
            }
            slot_idx -= page.len();
        }
        unreachable!("tensor id out of bounds")
    }

    fn get_or_alloc_rc(&self, id: u32, cache: &mut [Option<Rc<str>>]) -> Rc<str> {
        let idx = id as usize;
        if let Some(rc) = &cache[idx] {
            return rc.clone();
        }
        let rc: Rc<str> = Rc::from(self.str_of(id));
        cache[idx] = Some(rc.clone());
        rc
    }

    fn materialize(&mut self, val: Val, str_rc: &mut [Option<Rc<str>>]) -> Obj {
        match val {
            Val::None => Obj::None,
            Val::Int(i) => Obj::Int(i64::from(i)),
            Val::BigInt(id) => Obj::Int(self.big_ints[id as usize]),
            Val::Str(id) => Obj::Str(self.get_or_alloc_rc(id, str_rc)),
            Val::Tuple(id) => Obj::Tuple(id as usize),
            Val::List(id) => Obj::List(id as usize),
            Val::Dict(id) => Obj::Dict(id as usize),
            Val::Global(id) => {
                let (m, n) = self.globals[id as usize];
                Obj::Global(
                    self.get_or_alloc_rc(m, str_rc),
                    self.get_or_alloc_rc(n, str_rc),
                )
            }
            Val::Storage(id) => Obj::Storage(self.storage_ref(id)),
            Val::Tensor(id) => Obj::Tensor(self.take_tensor(id)),
            Val::Opaque => Obj::Opaque,
            Val::Mark => Obj::Mark,
        }
    }

    fn into_doc(mut self, root: Val) -> PickleDoc {
        // Free parsing-only tuple/list buffers before materializing outputs.
        self.tuple_pages = Vec::new();
        self.tuples = Vec::new();
        self.list_heads = Vec::new();
        self.list_chunks = Vec::new();
        self.count_tensor_ref(root);
        let raw_dicts = std::mem::take(&mut self.dicts);
        let mut need_str_rc = false;
        let check_val = |v: Val| matches!(v, Val::Str(_) | Val::Global(_));
        if check_val(root) {
            need_str_rc = true;
        }
        for d in &raw_dicts {
            for &(k, v) in d {
                self.count_tensor_ref(k);
                self.count_tensor_ref(v);
                if check_val(k) || check_val(v) {
                    need_str_rc = true;
                }
            }
        }
        let mut str_rc = if need_str_rc {
            vec![None; self.str_spans.len()]
        } else {
            Vec::new()
        };
        let root_obj = self.materialize(root, &mut str_rc);
        let mut dicts = Vec::with_capacity(raw_dicts.len());
        for d in raw_dicts {
            let mut out = Vec::with_capacity(d.len());
            for (k, v) in d {
                out.push((
                    self.materialize(k, &mut str_rc),
                    self.materialize(v, &mut str_rc),
                ));
            }
            dicts.push(out);
        }
        PickleDoc {
            root: root_obj,
            tuples: Vec::new(),
            lists: Vec::new(),
            dicts,
        }
    }
}

/// A value on the unpickler's stack.
#[derive(Debug, Clone)]
pub(crate) enum Obj {
    None,
    #[allow(dead_code)]
    Int(i64),
    Str(Rc<str>),
    #[allow(dead_code)]
    Tuple(usize),
    #[allow(dead_code)]
    List(usize),
    Dict(usize),
    #[allow(dead_code)]
    Global(Rc<str>, Rc<str>),
    #[allow(dead_code)]
    Storage(StorageRef),
    Tensor(TensorRef),
    /// An object of a class we do not model (kept only so loading continues).
    Opaque,
    Mark,
}

impl Obj {
    /// The string, if this is one.
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Obj::Str(s) => Some(s),
            _ => None,
        }
    }
}

fn bad(msg: impl Into<String>) -> PMetalError {
    PMetalError::Serialization(format!(
        "unsupported PyTorch checkpoint pickle: {}",
        msg.into()
    ))
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        let end = end.ok_or_else(|| bad("truncated pickle"))?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    fn line(&mut self) -> Result<&'a str> {
        let rest = &self.data[self.pos..];
        let n = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| bad("unterminated text line"))?;
        let s = std::str::from_utf8(&rest[..n]).map_err(|_| bad("non-UTF-8 text"))?;
        self.pos += n + 1;
        Ok(s)
    }

    fn string(&mut self, arena: &mut Arena, n: usize) -> Result<Val> {
        let b = self.take(n)?;
        let s = std::str::from_utf8(b).map_err(|_| bad("non-UTF-8 string"))?;
        Ok(Val::Str(arena.intern_str(s)?))
    }
}

/// Unpickle `data` into an object tree (tensors stay references).
pub(crate) fn load(data: &[u8]) -> Result<PickleDoc> {
    let mut r = Reader { data, pos: 0 };
    let mut arena = Arena::default();
    let mut stack: Vec<Val> = Vec::new();
    let mut memo = MemoTable::default();
    let mut next_memo = 0u32;

    #[inline]
    fn push(stack: &mut Vec<Val>, val: Val) -> Result<()> {
        if stack.len() >= MAX_STACK_ITEMS {
            return Err(bad("pickle stack limit exceeded"));
        }
        stack.push(val);
        Ok(())
    }
    fn pop(stack: &mut Vec<Val>) -> Result<Val> {
        stack.pop().ok_or_else(|| bad("stack underflow"))
    }
    fn find_mark(stack: &[Val]) -> Result<usize> {
        stack
            .iter()
            .rposition(|o| matches!(o, Val::Mark))
            .ok_or_else(|| bad("missing MARK"))
    }

    loop {
        let op = r.u8()?;
        match op {
            0x80 => {
                r.u8()?; // PROTO
            }
            0x95 => {
                r.u64()?; // FRAME
            }
            b'.' => {
                let root = pop(&mut stack)?;
                return Ok(arena.into_doc(root));
            }
            b'(' => push(&mut stack, Val::Mark)?,
            b'N' => push(&mut stack, Val::None)?,
            // Booleans and floats only appear in optimizer state, which is not read.
            0x88 | 0x89 => push(&mut stack, Val::Opaque)?,
            b'K' => push(&mut stack, Val::Int(i32::from(r.u8()?)))?,
            b'M' => push(&mut stack, Val::Int(i32::from(r.u16()?)))?,
            b'J' => push(&mut stack, Val::Int(r.u32()? as i32))?,
            0x8a => {
                let n = r.u8()? as usize;
                if n > 8 {
                    return Err(bad("integer wider than 64 bits"));
                }
                let b = r.take(n)?;
                let mut v: i64 = 0;
                for (i, &byte) in b.iter().enumerate() {
                    v |= i64::from(byte) << (8 * i);
                }
                if n > 0 && n < 8 && b[n - 1] & 0x80 != 0 {
                    v |= -1i64 << (8 * n);
                }
                let val = arena.push_int(v)?;
                push(&mut stack, val)?;
            }
            b'G' => {
                r.take(8)?;
                push(&mut stack, Val::Opaque)?;
            }
            b'X' => {
                let n = r.u32()? as usize;
                let s = r.string(&mut arena, n)?;
                push(&mut stack, s)?;
            }
            0x8c => {
                let n = r.u8()? as usize;
                let s = r.string(&mut arena, n)?;
                push(&mut stack, s)?;
            }
            0x8d => {
                let n = usize::try_from(r.u64()?).map_err(|_| bad("string too long"))?;
                let s = r.string(&mut arena, n)?;
                push(&mut stack, s)?;
            }
            b'U' => {
                let n = r.u8()? as usize;
                let s = r.string(&mut arena, n)?;
                push(&mut stack, s)?;
            }
            b'T' => {
                let n = r.u32()? as usize;
                let s = r.string(&mut arena, n)?;
                push(&mut stack, s)?;
            }
            b'B' => {
                let n = r.u32()? as usize;
                r.take(n)?;
                push(&mut stack, Val::Opaque)?;
            }
            b'C' => {
                let n = r.u8()? as usize;
                r.take(n)?;
                push(&mut stack, Val::Opaque)?;
            }
            b')' => {
                let t = arena.new_tuple_slice(&[])?;
                push(&mut stack, t)?;
            }
            0x85 => {
                let a = pop(&mut stack)?;
                let t = arena.new_tuple_slice(&[a])?;
                push(&mut stack, t)?;
            }
            0x86 => {
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                let t = arena.new_tuple_slice(&[a, b])?;
                push(&mut stack, t)?;
            }
            0x87 => {
                let c = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                let t = arena.new_tuple_slice(&[a, b, c])?;
                push(&mut stack, t)?;
            }
            b't' => {
                let at = find_mark(&stack)?;
                let t = arena.new_tuple_drain(&mut stack, at + 1)?;
                stack.pop(); // remove MARK
                push(&mut stack, t)?;
            }
            b']' => {
                let l = arena.new_empty_list()?;
                push(&mut stack, l)?;
            }
            b'l' => {
                let at = find_mark(&stack)?;
                let l = arena.new_list_drain(&mut stack, at + 1)?;
                stack.pop(); // remove MARK
                push(&mut stack, l)?;
            }
            b'a' => {
                let item = pop(&mut stack)?;
                let list = *stack.last().ok_or_else(|| bad("stack underflow"))?;
                arena.list_push(list, item)?;
            }
            b'e' => {
                let at = find_mark(&stack)?;
                let list = at
                    .checked_sub(1)
                    .and_then(|i| stack.get(i))
                    .copied()
                    .ok_or_else(|| bad("stack underflow"))?;
                arena.list_extend_drain(list, &mut stack, at + 1)?;
                stack.pop(); // remove MARK
            }
            b'}' => {
                let d = arena.new_dict(Vec::new())?;
                push(&mut stack, d)?;
            }
            b'd' => {
                let at = find_mark(&stack)?;
                let count = stack.len() - (at + 1);
                if count % 2 != 0 {
                    return Err(bad(
                        "SETITEMS/DICT expects an even number of key/value items",
                    ));
                }
                arena.reserve_items(count)?;
                let mut pairs = Vec::with_capacity(count / 2);
                {
                    let mut iter = stack.drain(at + 1..);
                    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
                        pairs.push((k, v));
                    }
                }
                stack.pop(); // remove MARK
                let id = to_u32(arena.dicts.len(), "pickle dict limit exceeded")?;
                arena.dicts.push(pairs);
                push(&mut stack, Val::Dict(id))?;
            }
            b's' => {
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                let dict = *stack.last().ok_or_else(|| bad("stack underflow"))?;
                arena.dict_set_one(dict, k, v)?;
            }
            b'u' => {
                let at = find_mark(&stack)?;
                let dict = at
                    .checked_sub(1)
                    .and_then(|i| stack.get(i))
                    .copied()
                    .ok_or_else(|| bad("stack underflow"))?;
                arena.dict_set_drain(dict, &mut stack, at + 1)?;
                stack.pop(); // remove MARK
            }
            b'q' => {
                let k = u32::from(r.u8()?);
                let top = *stack.last().ok_or_else(|| bad("stack underflow"))?;
                memo.insert(k, top)?;
            }
            b'r' => {
                let k = r.u32()?;
                let top = *stack.last().ok_or_else(|| bad("stack underflow"))?;
                memo.insert(k, top)?;
            }
            0x94 => {
                let top = *stack.last().ok_or_else(|| bad("stack underflow"))?;
                memo.insert(next_memo, top)?;
                next_memo = next_memo
                    .checked_add(1)
                    .ok_or_else(|| bad("pickle memo index overflow"))?;
            }
            b'h' => {
                let k = u32::from(r.u8()?);
                let val = memo.get(k).ok_or_else(|| bad("bad memo index"))?;
                push(&mut stack, val)?;
            }
            b'j' => {
                let k = r.u32()?;
                let val = memo.get(k).ok_or_else(|| bad("bad memo index"))?;
                push(&mut stack, val)?;
            }
            b'c' => {
                let module = arena.intern_str(r.line()?)?;
                let name = arena.intern_str(r.line()?)?;
                let g = arena.intern_global(module, name)?;
                push(&mut stack, Val::Global(g))?;
            }
            0x93 => {
                let name = pop(&mut stack)?;
                let module = pop(&mut stack)?;
                match (module, name) {
                    (Val::Str(m), Val::Str(n)) => {
                        let g = arena.intern_global(m, n)?;
                        push(&mut stack, Val::Global(g))?;
                    }
                    _ => return Err(bad("STACK_GLOBAL with non-string operands")),
                }
            }
            b'Q' => {
                let pid = pop(&mut stack)?;
                let val = persistent_load(&mut arena, pid)?;
                push(&mut stack, val)?;
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let callable = pop(&mut stack)?;
                let val = reduce(&mut arena, callable, args)?;
                push(&mut stack, val)?;
            }
            0x81 => {
                pop(&mut stack)?; // args
                pop(&mut stack)?; // class
                push(&mut stack, Val::Opaque)?;
            }
            b'b' => {
                // BUILD: the state of OrderedDict is only its `_metadata`.
                pop(&mut stack)?;
            }
            b'0' => {
                pop(&mut stack)?;
            }
            b'2' => {
                let top = *stack.last().ok_or_else(|| bad("stack underflow"))?;
                push(&mut stack, top)?;
            }
            other => {
                return Err(bad(format!("opcode 0x{other:02x} at byte {}", r.pos - 1)));
            }
        }
    }
}

/// `('storage', <class>, key, location, numel)` -> a storage reference.
fn persistent_load(arena: &mut Arena, pid: Val) -> Result<Val> {
    let Some(items) = arena.tuple_slice(pid) else {
        return Err(bad("persistent id is not a tuple"));
    };
    match items {
        [Val::Str(tag_id), class, key, _location, ..] if arena.str_of(*tag_id) == "storage" => {
            let class_name = match *class {
                Val::Global(gid) => {
                    let (_, n) = arena.globals[gid as usize];
                    arena.str_of(n)
                }
                _ => return Err(bad("storage class is not a global")),
            };
            let dtype = TorchDtype::from_storage_class(class_name)
                .ok_or_else(|| bad(format!("storage type `{class_name}`")))?;
            let key = match *key {
                Val::Str(s_id) => StorageKey::Str(s_id),
                Val::Int(i) => StorageKey::Int(i),
                Val::BigInt(b_id) => StorageKey::BigInt(b_id),
                _ => return Err(bad("storage key")),
            };
            let id = to_u32(arena.storages.len(), "pickle storage limit exceeded")?;
            arena.storages.push(RawStorage { key, dtype });
            Ok(Val::Storage(id))
        }
        _ => Err(bad("persistent id is not a storage")),
    }
}

fn usize_tuple(arena: &Arena, o: Val) -> Result<Vec<usize>> {
    let Some(items) = arena.tuple_slice(o) else {
        return Err(bad("expected a tuple of integers"));
    };
    if items.len() > MAX_TENSOR_RANK {
        return Err(bad("tensor rank limit exceeded"));
    }
    let mut out = Vec::with_capacity(items.len());
    for i in items {
        match arena.int_of(*i) {
            Some(v) if v >= 0 => out.push(v as usize),
            _ => return Err(bad("expected a non-negative integer")),
        }
    }
    Ok(out)
}

/// The allow-listed calls: everything else is refused.
fn reduce(arena: &mut Arena, callable: Val, args: Val) -> Result<Val> {
    let Val::Global(gid) = callable else {
        return Err(bad("call of a non-global"));
    };
    let Val::Tuple(argv_id) = args else {
        return Err(bad("call arguments are not a tuple"));
    };
    let (m_id, n_id) = arena.globals[gid as usize];
    let module = arena.str_of(m_id);
    let name = arena.str_of(n_id);
    match (module, name) {
        ("collections", "OrderedDict") => {
            let mut pairs = Vec::new();
            let mut pair_count = 0usize;
            if let Some(&Val::List(list_id)) = arena.tuple_by_id(argv_id).first() {
                let mut cid = arena.list_heads[list_id as usize].first;
                while cid != NO_CHUNK {
                    let chunk = &arena.list_chunks[cid as usize];
                    for &pair in &chunk.items {
                        if let Val::Tuple(kv_id) = pair
                            && matches!(arena.tuple_by_id(kv_id), [_, _])
                        {
                            pair_count = pair_count.saturating_add(1);
                        }
                    }
                    cid = chunk.next;
                }
                arena.reserve_items(pair_count.saturating_mul(2).max(1))?;
                pairs.reserve_exact(pair_count);
                let mut cid = arena.list_heads[list_id as usize].first;
                while cid != NO_CHUNK {
                    let chunk = &arena.list_chunks[cid as usize];
                    for &pair in &chunk.items {
                        if let Val::Tuple(kv_id) = pair
                            && let [k, v] = arena.tuple_by_id(kv_id)
                        {
                            pairs.push((*k, *v));
                        }
                    }
                    cid = chunk.next;
                }
                arena.push_dict_precharged(pairs)
            } else {
                arena.new_dict(pairs)
            }
        }
        ("torch._utils", "_rebuild_tensor_v2" | "_rebuild_tensor") => {
            let argv = arena.tuple_by_id(argv_id);
            let [Val::Storage(storage_id), offset_val, size, stride, ..] = argv else {
                return Err(bad("malformed tensor rebuild call"));
            };
            let storage_id = *storage_id;
            let raw_offset = arena
                .int_of(*offset_val)
                .ok_or_else(|| bad("malformed tensor rebuild call"))?;
            let offset = usize::try_from(raw_offset).map_err(|_| bad("negative storage offset"))?;
            let shape = usize_tuple(arena, *size)?;
            let stride = usize_tuple(arena, *stride)?;
            if shape.len() != stride.len() {
                return Err(bad("tensor shape and stride differ in rank"));
            }
            arena.push_tensor(RawTensor {
                storage_id,
                offset,
                shape,
                stride,
            })
        }
        ("torch._utils", "_rebuild_parameter" | "_rebuild_parameter_with_state") => arena
            .tuple_by_id(argv_id)
            .first()
            .copied()
            .ok_or_else(|| bad("parameter rebuild without data")),
        ("torch", "Size") => arena
            .tuple_by_id(argv_id)
            .first()
            .copied()
            .ok_or_else(|| bad("torch.Size without data")),
        (m, n) => Err(bad(format!("call of `{m}.{n}`"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_execution_globals_are_refused() {
        // `os.system("echo")` as a pickle: GLOBAL os system, a string
        // argument, TUPLE1, REDUCE. The call is never made.
        let mut p = vec![0x80, 2];
        p.extend_from_slice(b"cos\nsystem\n");
        p.extend_from_slice(&[0x8c, 4]);
        p.extend_from_slice(b"echo");
        p.extend_from_slice(&[0x85, b'R', b'.']);
        let err = load(&p).unwrap_err().to_string();
        assert!(err.contains("os.system"), "{err}");
    }

    #[test]
    fn builtins_eval_and_getattr_are_refused() {
        for (module, name) in [
            ("builtins", "eval"),
            ("builtins", "getattr"),
            ("subprocess", "Popen"),
        ] {
            let mut p = vec![0x80, 2];
            p.extend_from_slice(format!("c{module}\n{name}\n").as_bytes());
            p.extend_from_slice(b")R.");
            assert!(load(&p).is_err(), "{module}.{name}");
        }
    }

    #[test]
    fn unknown_opcodes_and_truncation_are_errors() {
        assert!(load(&[0x80, 2, 0xfe]).is_err());
        assert!(load(&[0x80, 2]).is_err());
        assert!(load(&[]).is_err());
        // A string that claims more bytes than exist.
        assert!(load(&[0x80, 2, b'X', 0xff, 0xff, 0xff, 0x7f, b'a']).is_err());
    }

    #[test]
    fn a_plain_dict_of_strings_loads() {
        // {"a": "b"}: EMPTY_DICT, SHORT_BINUNICODE a, SHORT_BINUNICODE b, SETITEM, STOP
        let p = [0x80, 2, b'}', 0x8c, 1, b'a', 0x8c, 1, b'b', b's', b'.'];
        let doc = load(&p).unwrap();
        let items = doc.dict_items(doc.root()).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].0.as_str(), Some("a"));
        assert_eq!(items[0].1.as_str(), Some("b"));
    }

    #[test]
    fn self_referential_containers_do_not_leak_or_panic() {
        // Fuzz reproducer: EMPTY_DICT + DUP + DUP + SETITEM inserts the dict
        // into itself, which previously created an Rc<RefCell<_>> leak cycle.
        let fuzz_input = b"}22222222222sssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss)22)Q";
        assert!(load(fuzz_input).is_err());

        // Validly terminated self-referential dict and list must also drop cleanly.
        let self_dict = b"}22s.";
        let doc = load(self_dict).unwrap();
        assert_eq!(doc.dict_items(doc.root()).unwrap().len(), 1);

        let self_list = b"]2a.";
        assert!(load(self_list).is_ok());
    }

    #[test]
    fn dtype_names_and_widths() {
        assert_eq!(TorchDtype::Bf16.safetensors_name(), "BF16");
        assert_eq!(TorchDtype::Bf16.size(), 2);
        assert_eq!(TorchDtype::F8E4M3.size(), 1);
        assert_eq!(
            TorchDtype::from_storage_class("LongStorage"),
            Some(TorchDtype::I64)
        );
        assert_eq!(TorchDtype::from_storage_class("ComplexFloatStorage"), None);
    }

    #[test]
    fn tensor_rank_and_shape_stride_ram_dos_are_rejected() {
        // Memoized 65-element shape tuple exceeds MAX_TENSOR_RANK (64) before allocating.
        let mut p = vec![0x80, 2];
        p.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n");
        p.push(b'(');
        // Storage persistent id
        p.extend_from_slice(b"(\x8c\x07storagectorch\nFloatStorage\n\x8c\x010\x8c\x03cpuK\x01tQ");
        p.extend_from_slice(b"K\x00"); // offset
        p.push(b'(');
        for _ in 0..65 {
            p.extend_from_slice(b"K\x01");
        }
        p.extend_from_slice(b"tq\x00"); // memo 0 = 65-dim tuple
        p.extend_from_slice(b"h\x00"); // stride = memo 0
        p.extend_from_slice(b"\x89}tR.");
        let err = load(&p).unwrap_err().to_string();
        assert!(err.contains("rank limit"), "{err}");

        // Direct Arena::push_tensor charges shape + stride + 1 against MAX_CONTAINER_ITEMS
        // and enforces MAX_TENSORS.
        let mut arena = Arena::default();
        let storage_id = 0;
        arena.total_items = MAX_CONTAINER_ITEMS - 4;
        let err = arena
            .push_tensor(RawTensor {
                storage_id,
                offset: 0,
                shape: vec![1, 2, 3],
                stride: vec![6, 3, 1],
            })
            .expect_err("push_tensor must reject when shape+stride exceeds budget")
            .to_string();
        assert!(err.contains("container item limit"), "{err}");

        let mut arena2 = Arena {
            tensor_len: MAX_TENSORS,
            ..Arena::default()
        };
        let err2 = arena2
            .push_tensor(RawTensor {
                storage_id,
                offset: 0,
                shape: vec![1],
                stride: vec![1],
            })
            .expect_err("push_tensor must enforce MAX_TENSORS")
            .to_string();
        assert!(err2.contains("tensor limit"), "{err2}");
    }

    #[test]
    fn memo_table_limit_is_enforced_and_updates_remain_allowed() {
        let mut memo = MemoTable::default();
        for i in 0..10u32 {
            memo.insert(i, Val::None).unwrap();
        }
        // Existing dense and sparse updates work.
        memo.insert(5, Val::Opaque).unwrap();
        memo.insert(999, Val::Int(1)).unwrap();
        memo.insert(999, Val::Int(2)).unwrap();
        assert!(matches!(memo.get(999), Some(Val::Int(2))));
    }

    #[test]
    fn ordered_dict_dos_with_memoized_none_list_is_bounded() {
        let mut arena = Arena::default();
        let mod_id = arena.intern_str("collections").unwrap();
        let name_id = arena.intern_str("OrderedDict").unwrap();
        let gid = arena.intern_global(mod_id, name_id).unwrap();
        let callable = Val::Global(gid);

        // Build a list full of `None` (non-pair) entries and call OrderedDict(list)
        // repeatedly while near MAX_CONTAINER_ITEMS: it must NOT reserve memory for
        // `None` entries, and it must charge at least 1 item per OrderedDict call.
        let list = arena.new_empty_list().unwrap();
        let Val::List(list_id) = list else {
            panic!("expected list");
        };
        let nones = vec![Val::None; 1024];
        arena.list_append_slice(list_id, &nones).unwrap();
        let args = arena.new_tuple_slice(&[list]).unwrap();

        let before = arena.total_items;
        let dict = reduce(&mut arena, callable, args).unwrap();
        assert_eq!(arena.total_items, before + 1);
        let Val::Dict(did) = dict else {
            panic!("expected dict");
        };
        assert!(arena.dicts[did as usize].is_empty());

        // Exhaust item budget and confirm another OrderedDict call is rejected.
        arena.total_items = MAX_CONTAINER_ITEMS;
        let err = reduce(&mut arena, callable, args)
            .expect_err("empty OrderedDict must still respect container item limit")
            .to_string();
        assert!(err.contains("container item limit"), "{err}");

        // Empty tuple and empty list also charge at least 1 item each.
        arena.total_items = MAX_CONTAINER_ITEMS;
        assert!(arena.new_tuple_slice(&[]).is_err());
        assert!(arena.new_empty_list().is_err());
    }

    #[test]
    fn stack_limit_rejects_excessive_dups() {
        // Test pushing past MAX_STACK_ITEMS via an explicit small check isn't
        // feasible without 2M bytes, so verify MAX_STACK_ITEMS constant guards
        // the helper directly via a tiny loop on a pickle with many DUPs.
        let mut p = Vec::with_capacity(MAX_STACK_ITEMS + 3);
        p.push(b'N');
        p.resize(MAX_STACK_ITEMS + 1, b'2');
        p.push(b'.');
        let err = load(&p).unwrap_err().to_string();
        assert!(err.contains("stack limit"), "{err}");
    }
}
