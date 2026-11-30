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

/// Arena storing container bodies during unpickling.
#[derive(Default)]
struct Arena {
    tuples: Vec<Vec<Obj>>,
    lists: Vec<Vec<Obj>>,
    dicts: Vec<Vec<(Obj, Obj)>>,
    total_items: usize,
}

impl Arena {
    fn reserve_items(&mut self, count: usize) -> Result<()> {
        self.total_items = self
            .total_items
            .checked_add(count)
            .filter(|&n| n <= MAX_CONTAINER_ITEMS)
            .ok_or_else(|| bad("pickle container item limit exceeded"))?;
        Ok(())
    }

    fn new_tuple(&mut self, items: Vec<Obj>) -> Result<Obj> {
        self.reserve_items(items.len())?;
        let id = self.tuples.len();
        self.tuples.push(items);
        Ok(Obj::Tuple(id))
    }

    fn new_list(&mut self, items: Vec<Obj>) -> Result<Obj> {
        self.reserve_items(items.len())?;
        let id = self.lists.len();
        self.lists.push(items);
        Ok(Obj::List(id))
    }

    fn new_dict(&mut self, pairs: Vec<(Obj, Obj)>) -> Result<Obj> {
        self.reserve_items(pairs.len().saturating_mul(2))?;
        let id = self.dicts.len();
        self.dicts.push(pairs);
        Ok(Obj::Dict(id))
    }

    fn tuple_slice(&self, obj: &Obj) -> Option<&[Obj]> {
        match obj {
            Obj::Tuple(id) => self.tuples.get(*id).map(Vec::as_slice),
            _ => None,
        }
    }

    fn dict_set(&mut self, dict: &Obj, items: Vec<Obj>) -> Result<()> {
        let Obj::Dict(id) = *dict else {
            return Err(bad("SETITEM(S) on a non-dict"));
        };
        if items.len() % 2 != 0 {
            return Err(bad(
                "SETITEMS/DICT expects an even number of key/value items",
            ));
        }
        self.reserve_items(items.len())?;
        let d = &mut self.dicts[id];
        let mut iter = items.into_iter();
        while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
            d.push((k, v));
        }
        Ok(())
    }

    fn list_append(&mut self, list: &Obj, items: Vec<Obj>) -> Result<()> {
        let Obj::List(id) = *list else {
            return Err(bad("APPEND(S) on a non-list"));
        };
        self.reserve_items(items.len())?;
        self.lists[id].extend(items);
        Ok(())
    }
}

/// A value on the unpickler's stack.
#[derive(Debug, Clone)]
pub(crate) enum Obj {
    None,
    Int(i64),
    Str(Rc<str>),
    Tuple(usize),
    List(usize),
    Dict(usize),
    Global(Rc<str>, Rc<str>),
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

    fn string(&mut self, n: usize) -> Result<Obj> {
        let b = self.take(n)?;
        let s = std::str::from_utf8(b).map_err(|_| bad("non-UTF-8 string"))?;
        Ok(Obj::Str(Rc::from(s)))
    }
}

/// Unpickle `data` into an object tree (tensors stay references).
pub(crate) fn load(data: &[u8]) -> Result<PickleDoc> {
    let mut r = Reader { data, pos: 0 };
    let mut arena = Arena::default();
    let mut stack: Vec<Obj> = Vec::new();
    let mut memo: HashMap<u32, Obj> = HashMap::new();
    let mut next_memo = 0u32;

    fn pop(stack: &mut Vec<Obj>) -> Result<Obj> {
        stack.pop().ok_or_else(|| bad("stack underflow"))
    }
    fn pop_mark(stack: &mut Vec<Obj>) -> Result<Vec<Obj>> {
        let at = stack
            .iter()
            .rposition(|o| matches!(o, Obj::Mark))
            .ok_or_else(|| bad("missing MARK"))?;
        let items = stack.split_off(at + 1);
        stack.pop();
        Ok(items)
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
                return Ok(PickleDoc {
                    root,
                    tuples: arena.tuples,
                    lists: arena.lists,
                    dicts: arena.dicts,
                });
            }
            b'(' => stack.push(Obj::Mark),
            b'N' => stack.push(Obj::None),
            // Booleans and floats only appear in optimizer state, which is not read.
            0x88 | 0x89 => stack.push(Obj::Opaque),
            b'K' => stack.push(Obj::Int(i64::from(r.u8()?))),
            b'M' => stack.push(Obj::Int(i64::from(r.u16()?))),
            b'J' => stack.push(Obj::Int(i64::from(r.u32()? as i32))),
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
                stack.push(Obj::Int(v));
            }
            b'G' => {
                r.take(8)?;
                stack.push(Obj::Opaque);
            }
            b'X' => {
                let n = r.u32()? as usize;
                stack.push(r.string(n)?);
            }
            0x8c => {
                let n = r.u8()? as usize;
                stack.push(r.string(n)?);
            }
            0x8d => {
                let n = usize::try_from(r.u64()?).map_err(|_| bad("string too long"))?;
                stack.push(r.string(n)?);
            }
            b'U' => {
                let n = r.u8()? as usize;
                stack.push(r.string(n)?);
            }
            b'T' => {
                let n = r.u32()? as usize;
                stack.push(r.string(n)?);
            }
            b'B' => {
                let n = r.u32()? as usize;
                r.take(n)?;
                stack.push(Obj::Opaque);
            }
            b'C' => {
                let n = r.u8()? as usize;
                r.take(n)?;
                stack.push(Obj::Opaque);
            }
            b')' => {
                let t = arena.new_tuple(Vec::new())?;
                stack.push(t);
            }
            0x85 => {
                let a = pop(&mut stack)?;
                let t = arena.new_tuple(vec![a])?;
                stack.push(t);
            }
            0x86 => {
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                let t = arena.new_tuple(vec![a, b])?;
                stack.push(t);
            }
            0x87 => {
                let c = pop(&mut stack)?;
                let b = pop(&mut stack)?;
                let a = pop(&mut stack)?;
                let t = arena.new_tuple(vec![a, b, c])?;
                stack.push(t);
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                let t = arena.new_tuple(items)?;
                stack.push(t);
            }
            b']' => {
                let l = arena.new_list(Vec::new())?;
                stack.push(l);
            }
            b'l' => {
                let items = pop_mark(&mut stack)?;
                let l = arena.new_list(items)?;
                stack.push(l);
            }
            b'a' => {
                let item = pop(&mut stack)?;
                let list = stack.last().ok_or_else(|| bad("stack underflow"))?;
                arena.list_append(list, vec![item])?;
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                let list = stack.last().ok_or_else(|| bad("stack underflow"))?;
                arena.list_append(list, items)?;
            }
            b'}' => {
                let d = arena.new_dict(Vec::new())?;
                stack.push(d);
            }
            b'd' => {
                let items = pop_mark(&mut stack)?;
                let dict = arena.new_dict(Vec::new())?;
                arena.dict_set(&dict, items)?;
                stack.push(dict);
            }
            b's' => {
                let v = pop(&mut stack)?;
                let k = pop(&mut stack)?;
                let dict = stack.last().ok_or_else(|| bad("stack underflow"))?;
                arena.dict_set(dict, vec![k, v])?;
            }
            b'u' => {
                let items = pop_mark(&mut stack)?;
                let dict = stack.last().ok_or_else(|| bad("stack underflow"))?;
                arena.dict_set(dict, items)?;
            }
            b'q' => {
                let k = u32::from(r.u8()?);
                let top = stack.last().ok_or_else(|| bad("stack underflow"))?.clone();
                memo.insert(k, top);
            }
            b'r' => {
                let k = r.u32()?;
                let top = stack.last().ok_or_else(|| bad("stack underflow"))?.clone();
                memo.insert(k, top);
            }
            0x94 => {
                let top = stack.last().ok_or_else(|| bad("stack underflow"))?.clone();
                memo.insert(next_memo, top);
                next_memo += 1;
            }
            b'h' => {
                let k = u32::from(r.u8()?);
                stack.push(memo.get(&k).cloned().ok_or_else(|| bad("bad memo index"))?);
            }
            b'j' => {
                let k = r.u32()?;
                stack.push(memo.get(&k).cloned().ok_or_else(|| bad("bad memo index"))?);
            }
            b'c' => {
                let module = r.line()?;
                let name = r.line()?;
                stack.push(Obj::Global(Rc::from(module), Rc::from(name)));
            }
            0x93 => {
                let name = pop(&mut stack)?;
                let module = pop(&mut stack)?;
                match (module.as_str(), name.as_str()) {
                    (Some(m), Some(n)) => stack.push(Obj::Global(Rc::from(m), Rc::from(n))),
                    _ => return Err(bad("STACK_GLOBAL with non-string operands")),
                }
            }
            b'Q' => {
                let pid = pop(&mut stack)?;
                stack.push(persistent_load(&arena, &pid)?);
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let callable = pop(&mut stack)?;
                stack.push(reduce(&mut arena, &callable, &args)?);
            }
            0x81 => {
                pop(&mut stack)?; // args
                pop(&mut stack)?; // class
                stack.push(Obj::Opaque);
            }
            b'b' => {
                // BUILD: the state of OrderedDict is only its `_metadata`.
                pop(&mut stack)?;
            }
            b'0' => {
                pop(&mut stack)?;
            }
            b'2' => {
                let top = stack.last().ok_or_else(|| bad("stack underflow"))?.clone();
                stack.push(top);
            }
            other => {
                return Err(bad(format!("opcode 0x{other:02x} at byte {}", r.pos - 1)));
            }
        }
    }
}

/// `('storage', <class>, key, location, numel)` -> a storage reference.
fn persistent_load(arena: &Arena, pid: &Obj) -> Result<Obj> {
    let Some(items) = arena.tuple_slice(pid) else {
        return Err(bad("persistent id is not a tuple"));
    };
    match items {
        [tag, class, key, _location, ..] if tag.as_str() == Some("storage") => {
            let class_name = match class {
                Obj::Global(_, name) => name.to_string(),
                _ => return Err(bad("storage class is not a global")),
            };
            let dtype = TorchDtype::from_storage_class(&class_name)
                .ok_or_else(|| bad(format!("storage type `{class_name}`")))?;
            let key = match key {
                Obj::Str(s) => s.to_string(),
                Obj::Int(i) => i.to_string(),
                _ => return Err(bad("storage key")),
            };
            Ok(Obj::Storage(StorageRef { key, dtype }))
        }
        _ => Err(bad("persistent id is not a storage")),
    }
}

fn usize_tuple(arena: &Arena, o: &Obj) -> Result<Vec<usize>> {
    let Some(items) = arena.tuple_slice(o) else {
        return Err(bad("expected a tuple of integers"));
    };
    items
        .iter()
        .map(|i| match i {
            Obj::Int(v) if *v >= 0 => Ok(*v as usize),
            _ => Err(bad("expected a non-negative integer")),
        })
        .collect()
}

/// The allow-listed calls: everything else is refused.
fn reduce(arena: &mut Arena, callable: &Obj, args: &Obj) -> Result<Obj> {
    let Obj::Global(module, name) = callable else {
        return Err(bad("call of a non-global"));
    };
    let Obj::Tuple(argv_id) = *args else {
        return Err(bad("call arguments are not a tuple"));
    };
    match (&**module, &**name) {
        ("collections", "OrderedDict") => {
            let mut pairs = Vec::new();
            if let Some(Obj::List(list_id)) = arena.tuples[argv_id].first().cloned() {
                for pair in &arena.lists[list_id] {
                    if let Obj::Tuple(kv_id) = *pair {
                        if let [k, v] = arena.tuples[kv_id].as_slice() {
                            pairs.push((k.clone(), v.clone()));
                        }
                    }
                }
            }
            arena.new_dict(pairs)
        }
        ("torch._utils", "_rebuild_tensor_v2" | "_rebuild_tensor") => {
            let argv = &arena.tuples[argv_id];
            let [Obj::Storage(storage), Obj::Int(offset), size, stride, ..] = argv.as_slice()
            else {
                return Err(bad("malformed tensor rebuild call"));
            };
            let storage = storage.clone();
            let offset = usize::try_from(*offset).map_err(|_| bad("negative storage offset"))?;
            let shape = usize_tuple(arena, size)?;
            let stride = usize_tuple(arena, stride)?;
            if shape.len() != stride.len() {
                return Err(bad("tensor shape and stride differ in rank"));
            }
            Ok(Obj::Tensor(TensorRef {
                storage,
                offset,
                shape,
                stride,
            }))
        }
        ("torch._utils", "_rebuild_parameter" | "_rebuild_parameter_with_state") => arena.tuples
            [argv_id]
            .first()
            .cloned()
            .ok_or_else(|| bad("parameter rebuild without data")),
        ("torch", "Size") => arena.tuples[argv_id]
            .first()
            .cloned()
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
}
