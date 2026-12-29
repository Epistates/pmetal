//! Count requested heap bytes parsing valid PyTorch storage/tensor pickle
//! streams and rejecting hostile DUP/MEMO/oversized/malformed bombs without
//! OOM, leaks, or panics.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

pub use pmetal_core::{PMetalError, Result};

#[path = "../../crates/pmetal-core/src/torch/pickle.rs"]
mod pickle;
use pickle::{Obj, PickleDoc, TorchDtype, load};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

struct PickleBuilder {
    buf: Vec<u8>,
    next_memo: u32,
}

impl PickleBuilder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            next_memo: 0,
        }
    }

    fn proto(&mut self, v: u8) {
        self.buf.extend_from_slice(&[0x80, v]);
    }

    fn frame(&mut self, len: u64) {
        self.buf.push(0x95);
        self.buf.extend_from_slice(&len.to_le_bytes());
    }

    fn patch_frame_len(&mut self, offset: usize) {
        let len = (self.buf.len() - (offset + 9)) as u64;
        self.buf[offset + 1..offset + 9].copy_from_slice(&len.to_le_bytes());
    }

    fn mark(&mut self) {
        self.buf.push(b'(');
    }

    fn none(&mut self) {
        self.buf.push(b'N');
    }

    fn bool_(&mut self, v: bool) {
        self.buf.push(if v { 0x88 } else { 0x89 });
    }

    fn int(&mut self, v: i64) {
        if (0..=255).contains(&v) {
            self.buf.extend_from_slice(&[b'K', v as u8]);
        } else if (0..=65535).contains(&v) {
            self.buf.push(b'M');
            self.buf.extend_from_slice(&(v as u16).to_le_bytes());
        } else if i64::from(i32::MIN) <= v && v <= i64::from(i32::MAX) {
            self.buf.push(b'J');
            self.buf.extend_from_slice(&(v as i32).to_le_bytes());
        } else {
            self.buf.extend_from_slice(&[0x8a, 8]);
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn long1(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(&[0x8a, bytes.len() as u8]);
        self.buf.extend_from_slice(bytes);
    }

    fn binfloat(&mut self, v: f64) {
        self.buf.push(b'G');
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn short_binunicode(&mut self, s: &str) {
        assert!(s.len() <= 255);
        self.buf.extend_from_slice(&[0x8c, s.len() as u8]);
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn binunicode(&mut self, s: &str) {
        self.buf.push(b'X');
        self.buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn binunicode8(&mut self, s: &str) {
        self.buf.push(0x8d);
        self.buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn short_binstring(&mut self, s: &str) {
        assert!(s.len() <= 255);
        self.buf.extend_from_slice(&[b'U', s.len() as u8]);
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn binstring(&mut self, s: &str) {
        self.buf.push(b'T');
        self.buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn binbytes(&mut self, b: &[u8]) {
        self.buf.push(b'B');
        self.buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
        self.buf.extend_from_slice(b);
    }

    fn short_binbytes(&mut self, b: &[u8]) {
        assert!(b.len() <= 255);
        self.buf.extend_from_slice(&[b'C', b.len() as u8]);
        self.buf.extend_from_slice(b);
    }

    fn global(&mut self, module: &str, name: &str) {
        self.buf.push(b'c');
        self.buf.extend_from_slice(module.as_bytes());
        self.buf.push(b'\n');
        self.buf.extend_from_slice(name.as_bytes());
        self.buf.push(b'\n');
    }

    fn stack_global(&mut self, module: &str, name: &str) {
        self.short_binunicode(module);
        self.short_binunicode(name);
        self.buf.push(0x93);
    }

    fn binput(&mut self, k: u8) {
        self.buf.extend_from_slice(&[b'q', k]);
    }

    fn binget(&mut self, k: u8) {
        self.buf.extend_from_slice(&[b'h', k]);
    }

    fn long_binput(&mut self, k: u32) {
        self.buf.push(b'r');
        self.buf.extend_from_slice(&k.to_le_bytes());
    }

    fn long_binget(&mut self, k: u32) {
        self.buf.push(b'j');
        self.buf.extend_from_slice(&k.to_le_bytes());
    }

    fn memoize(&mut self) -> u32 {
        self.buf.push(0x94);
        let id = self.next_memo;
        self.next_memo += 1;
        id
    }

    fn empty_tuple(&mut self) {
        self.buf.push(b')');
    }

    fn tuple1(&mut self) {
        self.buf.push(0x85);
    }

    fn tuple2(&mut self) {
        self.buf.push(0x86);
    }

    fn tuple3(&mut self) {
        self.buf.push(0x87);
    }

    fn tuple(&mut self) {
        self.buf.push(b't');
    }

    fn empty_list(&mut self) {
        self.buf.push(b']');
    }

    fn list(&mut self) {
        self.buf.push(b'l');
    }

    fn append(&mut self) {
        self.buf.push(b'a');
    }

    fn appends(&mut self) {
        self.buf.push(b'e');
    }

    fn empty_dict(&mut self) {
        self.buf.push(b'}');
    }

    fn dict(&mut self) {
        self.buf.push(b'd');
    }

    fn setitem(&mut self) {
        self.buf.push(b's');
    }

    fn setitems(&mut self) {
        self.buf.push(b'u');
    }

    fn binpersid(&mut self) {
        self.buf.push(b'Q');
    }

    fn reduce(&mut self) {
        self.buf.push(b'R');
    }

    fn newobj(&mut self) {
        self.buf.push(0x81);
    }

    fn build(&mut self) {
        self.buf.push(b'b');
    }

    fn pop(&mut self) {
        self.buf.push(b'0');
    }

    fn dup(&mut self) {
        self.buf.push(b'2');
    }

    fn stop(&mut self) {
        self.buf.push(b'.');
    }

    fn push_usize_tuple(&mut self, dims: &[usize]) {
        match dims {
            [] => self.empty_tuple(),
            [a] => {
                self.int(*a as i64);
                self.tuple1();
            }
            [a, b] => {
                self.int(*a as i64);
                self.int(*b as i64);
                self.tuple2();
            }
            [a, b, c] => {
                self.int(*a as i64);
                self.int(*b as i64);
                self.int(*c as i64);
                self.tuple3();
            }
            _ => {
                self.mark();
                for &d in dims {
                    self.int(d as i64);
                }
                self.tuple();
            }
        }
    }
}

const STORAGE_CLASSES: &[(&str, TorchDtype, usize, &str)] = &[
    ("FloatStorage", TorchDtype::F32, 4, "F32"),
    ("DoubleStorage", TorchDtype::F64, 8, "F64"),
    ("HalfStorage", TorchDtype::F16, 2, "F16"),
    ("BFloat16Storage", TorchDtype::Bf16, 2, "BF16"),
    ("Float8_e4m3fnStorage", TorchDtype::F8E4M3, 1, "F8_E4M3"),
    ("Float8_e5m2Storage", TorchDtype::F8E5M2, 1, "F8_E5M2"),
    ("LongStorage", TorchDtype::I64, 8, "I64"),
    ("IntStorage", TorchDtype::I32, 4, "I32"),
    ("ShortStorage", TorchDtype::I16, 2, "I16"),
    ("CharStorage", TorchDtype::I8, 1, "I8"),
    ("ByteStorage", TorchDtype::U8, 1, "U8"),
    ("BoolStorage", TorchDtype::Bool, 1, "BOOL"),
];

struct ExpectedTensor {
    name: String,
    key: String,
    dtype: TorchDtype,
    offset: usize,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

fn row_major_stride(shape: &[usize]) -> Vec<usize> {
    let mut stride = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
    stride
}

fn build_proto2_state_dict(seed: u64, count: usize) -> (Vec<u8>, Vec<ExpectedTensor>) {
    let mut rng = SplitMix64(seed);
    let mut p = PickleBuilder::new();
    let mut expected = Vec::with_capacity(count);

    p.proto(2);
    p.global("collections", "OrderedDict");
    p.binput(0);
    p.global("torch._utils", "_rebuild_tensor_v2");
    p.binput(1);
    for (i, &(class_name, dtype, width, sf_name)) in STORAGE_CLASSES.iter().enumerate() {
        assert_eq!(dtype.size(), width);
        assert_eq!(dtype.safetensors_name(), sf_name);
        p.global("torch", class_name);
        p.binput((2 + i) as u8);
        p.pop();
    }
    p.short_binunicode("storage");
    p.binput(15);
    p.pop();
    p.short_binunicode("cpu");
    p.binput(16);
    p.pop();
    p.pop(); // pop _rebuild_tensor_v2 (still in memo 1)

    // Root OrderedDict()
    p.empty_tuple();
    p.reduce();
    p.binput(17);

    p.mark();
    for i in 0..count {
        let dtype_idx = i % STORAGE_CLASSES.len();
        let (_, dtype, _, _) = STORAGE_CLASSES[dtype_idx];
        let name = format!("model.layers.{}.self_attn.proj_{}.weight", i / 8, i % 8);
        let key = format!("{i}");
        let rank = 1 + rng.next_usize(4);
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(1 + rng.next_usize(64));
        }
        let stride = row_major_stride(&shape);
        let numel: usize = shape.iter().product();
        let offset = rng.next_usize(1024);

        if i % 3 == 0 {
            p.short_binunicode(&name);
        } else if i % 3 == 1 {
            p.binunicode(&name);
        } else {
            p.short_binstring(&name);
        }

        // _rebuild_tensor_v2((storage, offset, shape, stride, False, OrderedDict()))
        p.binget(1);
        p.mark();
        // Persistent storage id
        p.mark();
        p.binget(15); // "storage"
        p.binget((2 + dtype_idx) as u8);
        if i % 2 == 0 {
            p.short_binunicode(&key);
        } else {
            p.int(i as i64);
        }
        p.binget(16); // "cpu"
        p.int((numel + offset) as i64);
        p.tuple();
        p.binpersid();

        p.int(offset as i64);
        p.push_usize_tuple(&shape);
        p.push_usize_tuple(&stride);
        p.bool_(false);
        p.binget(0);
        p.empty_tuple();
        p.reduce();
        p.tuple();
        p.reduce();

        expected.push(ExpectedTensor {
            name,
            key,
            dtype,
            offset,
            shape,
            stride,
        });
    }
    p.setitems();
    // _metadata BUILD
    p.empty_dict();
    p.build();
    p.stop();
    (p.buf, expected)
}

fn build_proto4_state_dict(seed: u64, count: usize) -> (Vec<u8>, Vec<ExpectedTensor>) {
    let mut rng = SplitMix64(seed);
    let mut p = PickleBuilder::new();
    let mut expected = Vec::with_capacity(count);

    p.proto(4);
    let frame_pos = p.buf.len();
    p.frame(0);

    // Prime MEMOIZE slots and high LONG_BINPUT slots (>= 1000).
    p.stack_global("collections", "OrderedDict");
    let m_od = p.memoize();
    p.pop();

    p.stack_global("torch._utils", "_rebuild_tensor_v2");
    let m_rt2 = p.memoize();
    p.pop();

    p.stack_global("torch._utils", "_rebuild_tensor");
    let m_rt1 = p.memoize();
    p.pop();

    p.stack_global("torch._utils", "_rebuild_parameter");
    let m_param = p.memoize();
    p.pop();

    p.stack_global("torch", "Size");
    let m_size = p.memoize();
    p.pop();

    for (i, &(class_name, _, _, _)) in STORAGE_CLASSES.iter().enumerate() {
        p.stack_global("torch", class_name);
        p.long_binput(1000 + i as u32);
        p.pop();
    }

    p.short_binunicode("storage");
    let m_storage_tag = p.memoize();
    p.pop();

    p.short_binunicode("cuda:0");
    let m_loc = p.memoize();
    p.pop();

    // Build root OrderedDict from a list of (k, v) pairs!
    p.long_binget(m_od);
    p.empty_list();
    for i in 0..count {
        let dtype_idx = (i * 5 + 3) % STORAGE_CLASSES.len();
        let (_, dtype, _, _) = STORAGE_CLASSES[dtype_idx];
        let name = format!("transformer.h.{}.mlp.w_{}", i / 6, i % 6);
        let key = format!("storage_{i}");
        let rank = 1 + rng.next_usize(4);
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            shape.push(1 + rng.next_usize(48));
        }
        let stride = row_major_stride(&shape);
        let numel: usize = shape.iter().product();
        let offset = if i % 7 == 0 {
            0x1_0000usize // tests LONG1 positive 3-byte int
        } else {
            rng.next_usize(512)
        };

        if i % 3 == 0 {
            p.binunicode8(&name);
        } else if i % 3 == 1 {
            p.binstring(&name);
        } else {
            p.short_binunicode(&name);
        }

        let wrap_param = i % 4 == 0;
        if wrap_param {
            p.long_binget(m_param);
            p.mark();
        }

        p.long_binget(if i % 5 == 0 { m_rt1 } else { m_rt2 });
        p.mark();

        p.mark();
        p.long_binget(m_storage_tag);
        p.long_binget(1000 + dtype_idx as u32);
        p.short_binunicode(&key);
        p.long_binget(m_loc);
        p.int((numel + offset) as i64);
        p.tuple();
        p.binpersid();

        if offset == 0x1_0000 {
            p.long1(&[0x00, 0x00, 0x01]);
        } else {
            p.int(offset as i64);
        }

        if i % 3 == 0 {
            p.long_binget(m_size);
            p.push_usize_tuple(&shape);
            p.tuple1();
            p.reduce();
        } else {
            p.push_usize_tuple(&shape);
        }
        p.push_usize_tuple(&stride);
        p.bool_(i % 2 == 1);
        p.long_binget(m_od);
        p.empty_tuple();
        p.reduce();
        p.tuple();
        p.reduce();

        if wrap_param {
            p.bool_(false);
            p.empty_dict();
            p.tuple();
            p.reduce();
        }

        p.tuple2();
        p.append();

        expected.push(ExpectedTensor {
            name,
            key,
            dtype,
            offset,
            shape,
            stride,
        });
    }

    p.tuple1();
    p.reduce();

    // Add a "__meta__" entry exercising None, BINFLOAT, BINBYTES, SHORT_BINBYTES,
    // NEWOBJ, DICT, LIST, APPENDS, SETITEM, and DUP.
    p.short_binunicode("__meta__");
    p.mark();
    p.short_binunicode("none");
    p.none();
    p.short_binunicode("lr");
    p.binfloat(3e-4);
    p.short_binunicode("blob");
    p.binbytes(&[1, 2, 3, 4, 5, 6, 7, 8]);
    p.short_binunicode("tag");
    p.short_binbytes(&[0xde, 0xad, 0xbe, 0xef]);
    p.short_binunicode("opaque_obj");
    p.stack_global("custom.mod", "Ignored");
    p.empty_tuple();
    p.newobj();
    p.short_binunicode("steps");
    p.mark();
    p.int(1);
    p.int(2);
    p.list();
    p.mark();
    p.int(3);
    p.int(4);
    p.appends();
    p.dict();
    p.setitem();

    p.stop();
    p.patch_frame_len(frame_pos);
    (p.buf, expected)
}

fn verify_doc(doc: &PickleDoc, expected: &[ExpectedTensor], allow_meta: bool) {
    let items = doc.dict_items(doc.root()).expect("root must be a dict");
    let mut seen = 0usize;
    let mut saw_meta = false;
    for (k, v) in items {
        let name = k.as_str().expect("tensor key must be a string");
        if allow_meta && name == "__meta__" {
            saw_meta = true;
            assert!(doc.dict_items(v).is_some(), "__meta__ must be a dict");
            continue;
        }
        let exp = &expected[seen];
        assert_eq!(name, exp.name, "key mismatch at index {seen}");
        match v {
            Obj::Tensor(t) => {
                assert_eq!(t.storage.key, exp.key, "storage key mismatch for {name}");
                assert_eq!(t.storage.dtype, exp.dtype, "dtype mismatch for {name}");
                assert_eq!(t.offset, exp.offset, "offset mismatch for {name}");
                assert_eq!(t.shape, exp.shape, "shape mismatch for {name}");
                assert_eq!(t.stride, exp.stride, "stride mismatch for {name}");
            }
            other => panic!("expected Tensor for {name}, got {other:?}"),
        }
        seen += 1;
    }
    assert_eq!(seen, expected.len(), "tensor count mismatch");
    if allow_meta {
        assert!(saw_meta, "missing __meta__ entry");
    }
}

fn build_memo_dup_stress() -> Vec<u8> {
    let mut p = PickleBuilder::new();
    p.proto(4);
    p.short_binunicode("payload_item_ref");
    let m = p.memoize();
    p.pop();
    p.empty_list();
    for _ in 0..8 {
        p.mark();
        for _ in 0..256 {
            p.long_binget(m);
        }
        p.appends();
    }
    // Self-referential entry at the tail via DUP + APPEND.
    p.dup();
    p.append();
    p.stop();
    p.buf
}

fn build_code_exec(module: &str, name: &str) -> Vec<u8> {
    let mut p = PickleBuilder::new();
    p.proto(2);
    p.global(module, name);
    p.short_binunicode("echo");
    p.tuple1();
    p.reduce();
    p.stop();
    p.buf
}

fn build_bad_tensor(neg_offset: bool, bad_rank: bool, bad_storage: bool) -> Vec<u8> {
    let mut p = PickleBuilder::new();
    p.proto(2);
    p.global("torch._utils", "_rebuild_tensor_v2");
    p.mark();
    p.mark();
    p.short_binunicode("storage");
    p.global(
        "torch",
        if bad_storage {
            "ComplexFloatStorage"
        } else {
            "FloatStorage"
        },
    );
    p.short_binunicode("0");
    p.short_binunicode("cpu");
    p.int(16);
    p.tuple();
    p.binpersid();
    if neg_offset {
        p.long1(&[0xff]); // -1
    } else {
        p.int(0);
    }
    p.push_usize_tuple(&[4, 4]);
    if bad_rank {
        p.push_usize_tuple(&[4]);
    } else {
        p.push_usize_tuple(&[4, 1]);
    }
    p.bool_(false);
    p.empty_dict();
    p.tuple();
    p.reduce();
    p.stop();
    p.buf
}

#[inline(never)]
fn run_valid_and_self_ref_round(seed: u64, proto4: bool, count: usize) -> usize {
    let (payload, expected) = if proto4 {
        build_proto4_state_dict(seed, count)
    } else {
        build_proto2_state_dict(seed, count)
    };
    let live_before = LIVE.load(Relaxed);
    let mut bytes = 0usize;

    {
        let before = BYTES.load(Relaxed);
        let doc = load(black_box(&payload)).expect("valid PyTorch pickle must load");
        bytes += BYTES.load(Relaxed) - before;
        verify_doc(&doc, &expected, proto4);
    }
    assert!(
        LIVE.load(Relaxed) <= live_before,
        "heap leak detected after valid state dict drop"
    );

    // Validly terminated self-referential dict & list must drop without leaks.
    for (label, bytes_in) in [
        ("self_dict", b"}22s.".as_slice()),
        ("self_list", b"]2a.".as_slice()),
    ] {
        let before = BYTES.load(Relaxed);
        let doc = load(black_box(bytes_in)).expect("self-referential container must load");
        bytes += BYTES.load(Relaxed) - before;
        if label == "self_dict" {
            assert_eq!(doc.dict_items(doc.root()).unwrap().len(), 1);
        }
        drop(doc);
        assert!(
            LIVE.load(Relaxed) <= live_before,
            "heap leak detected after {label} drop"
        );
    }

    // Dense MEMO/DUP stress document must load and drop cleanly.
    let stress = build_memo_dup_stress();
    {
        let before = BYTES.load(Relaxed);
        let doc = load(black_box(&stress)).expect("memo/dup stress pickle must load");
        bytes += BYTES.load(Relaxed) - before;
        black_box(doc.root());
    }
    drop(stress);
    assert!(
        LIVE.load(Relaxed) <= live_before,
        "heap leak detected after memo/dup stress drop"
    );

    bytes
}

#[inline(never)]
fn run_hostile_bombs() -> usize {
    let cases: &[(&str, Vec<u8>, &str)] = &[
        ("os_system", build_code_exec("os", "system"), "os.system"),
        ("builtins_eval", build_code_exec("builtins", "eval"), "builtins.eval"),
        ("subprocess_popen", build_code_exec("subprocess", "Popen"), "subprocess.Popen"),
        (
            "fuzz_dup_setitem",
            b"}22222222222sssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss)22)Q".to_vec(),
            "Serialization error:",
        ),
        ("dup_empty_stack", b"2.".to_vec(), "stack underflow"),
        ("bad_binget", b"\x80\x02h\x63.".to_vec(), "bad memo index"),
        ("bad_long_binget", b"\x80\x04j\x99\x99\x00\x00.".to_vec(), "bad memo index"),
        (
            "oversized_binunicode",
            vec![0x80, 2, b'X', 0xff, 0xff, 0xff, 0x7f, b'a'],
            "truncated pickle",
        ),
        (
            "oversized_binunicode8",
            vec![0x80, 4, 0x8d, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
            "truncated pickle",
        ),
        (
            "oversized_binbytes",
            vec![0x80, 4, b'B', 0xff, 0xff, 0xff, 0x7f],
            "truncated pickle",
        ),
        (
            "wide_long1",
            vec![0x80, 2, 0x8a, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, b'.'],
            "wider than 64 bits",
        ),
        ("unknown_opcode", vec![0x80, 2, 0xfe], "opcode 0xfe"),
        ("empty_input", Vec::new(), "truncated pickle"),
        ("truncated_proto", vec![0x80, 2], "truncated pickle"),
        ("unterminated_global", b"cos\nsystem".to_vec(), "unterminated"),
        ("non_utf8_string", vec![0x80, 4, 0x8c, 2, 0xff, 0xfe, b'.'], "non-UTF-8"),
        ("stack_global_non_str", vec![0x80, 4, b'K', 1, b'K', 2, 0x93, b'.'], "non-string"),
        ("missing_mark", vec![0x80, 2, b'K', 1, b't', b'.'], "missing MARK"),
        ("odd_setitems", vec![0x80, 2, b'}', b'(', b'K', 1, b'u', b'.'], "even"),
        ("setitem_non_dict", vec![0x80, 2, b']', b'K', 1, b'K', 2, b's', b'.'], "non-dict"),
        ("append_non_list", vec![0x80, 2, b'}', b'K', 1, b'a', b'.'], "non-list"),
        ("neg_offset", build_bad_tensor(true, false, false), "negative storage offset"),
        ("rank_mismatch", build_bad_tensor(false, true, false), "rank"),
        ("unknown_storage", build_bad_tensor(false, false, true), "ComplexFloatStorage"),
    ];

    let live_before = LIVE.load(Relaxed);
    let mut bytes = 0usize;

    for (label, payload, expected_substr) in cases {
        let before = BYTES.load(Relaxed);
        let res = load(black_box(payload));
        bytes += BYTES.load(Relaxed) - before;
        let err = res
            .expect_err(&format!("{label}: hostile payload must be rejected"))
            .to_string();
        assert!(
            err.contains(expected_substr),
            "{label}: unexpected error message: {err}"
        );
        drop(err);
        assert!(
            LIVE.load(Relaxed) <= live_before,
            "{label}: heap leak detected after rejection"
        );
    }

    bytes
}

fn main() {
    // Initialize thread-local HashMap RandomState before measuring live bytes.
    let mut warmup: HashMap<u64, u64> = HashMap::new();
    warmup.insert(1, 2);
    black_box(warmup);

    // Two independent valid state-dict rounds (proto 2 + proto 4) plus hostile bombs.
    let mut bytes = run_valid_and_self_ref_round(0x51a7_c0de_1234_5678, false, 96);
    bytes += run_valid_and_self_ref_round(0xd1b5_4a32_d192_ed03, true, 140);
    bytes += run_hostile_bombs();
    println!("{{\"score\":{bytes}}}");
}
