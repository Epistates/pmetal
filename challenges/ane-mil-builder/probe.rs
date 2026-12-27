//! Count requested heap bytes while constructing ANE MIL 1.3 programs, with an
//! independent byte-for-byte reference oracle.
use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-metal/src/ane/mil.rs"]
mod mil;
use mil::MilProgram;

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

const REF_HEADER: &str = "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n";
const REF_CONV_CONST: &str = concat!(
    "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n",
    "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n",
    "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n",
    "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n",
    "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n",
);

fn ref_shape(out: &mut String, shape: &[usize]) {
    out.push('[');
    for (i, d) in shape.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write!(out, "{d}").unwrap();
    }
    out.push(']');
}

fn ref_shape_str(shape: &[usize]) -> String {
    let mut s = String::new();
    ref_shape(&mut s, shape);
    s
}

#[inline(never)]
fn build_transformer_block(c: usize, s: usize, h: usize, layers: usize, seed: u64) -> usize {
    let mut rng = SplitMix64(seed);
    let mut bytes = 0usize;

    let shape = [1, c, 1, s];
    let head_shape = [1, h, s, c / h];
    let w_shape = [c, c, 1, 1];
    let s_ref = ref_shape_str(&shape);
    let h_ref = ref_shape_str(&head_shape);
    let w_ref = ref_shape_str(&w_shape);

    // Pre-build expected MIL text and layer metadata before measuring live bytes.
    let mut expected = String::new();
    expected.push_str(REF_HEADER);
    writeln!(expected, "    func main<ios18>(tensor<fp16, [1, {c}, 1, {s}]> x) {{").unwrap();
    expected.push_str(REF_CONV_CONST);
    writeln!(expected, "        int32 ax_c = const()[name=string(\"ax_c\"), val=int32(1)];").unwrap();
    writeln!(expected, "        bool kd = const()[name=string(\"kd\"), val=bool(true)];").unwrap();
    writeln!(expected, "        bool f_false = const()[name=string(\"f_false\"), val=bool(false)];").unwrap();
    writeln!(expected, "        tensor<int32, [4]> perm = const()[name=string(\"perm\"), val=tensor<int32, [4]>([0,2,1,3])];").unwrap();
    writeln!(expected, "        tensor<int32, [4]> rsh = const()[name=string(\"rsh\"), val=tensor<int32, [4]>([1,{h},{s},{}])];", c / h).unwrap();

    struct LayerSpec {
        use_int8: bool,
        use_lut: bool,
        wname: String,
        wpath: String,
        spath: String,
        prev: String,
        rs: String,
    }
    let mut specs = Vec::with_capacity(layers);
    let mut prev = String::from("x");
    let mut var_idx = 0usize;
    let mut next_ref = |prefix: &str| {
        var_idx += 1;
        format!("{prefix}_{var_idx}")
    };
    for l in 0..layers {
        let wname = format!("w_{l}");
        let wpath = format!("@model_path/weights/l{l}.bin");
        let spath = format!("@model_path/weights/l{l}_s.bin");
        let q = next_ref("q");
        let a = next_ref("a");
        let b = next_ref("b");
        let r = next_ref("r");
        let t = next_ref("t");
        let m = next_ref("m");
        let sm = next_ref("sm");
        let sg = next_ref("sg");
        let un = next_ref("un");
        let bi = next_ref("bi");
        let rs = next_ref("rs");

        let use_int8 = (rng.next_usize(3)) == 0;
        let use_lut = !use_int8 && (rng.next_usize(3)) == 0;
        if use_int8 {
            let sc_ref = ref_shape_str(&[w_shape[0], 1, 1, 1]);
            writeln!(expected, "        tensor<fp16, {w_ref}> {wname} = constexpr_blockwise_shift_scale(data=tensor<int8, {w_ref}>(BLOBFILE(path=string(\"{wpath}\"), offset=uint64(64))), scale=tensor<fp16, {sc_ref}>(BLOBFILE(path=string(\"{spath}\"), offset=uint64(64))))[name=string(\"{wname}\")];").unwrap();
        } else if use_lut {
            let lut_ref = ref_shape_str(&[c, 1, 1, 16]);
            writeln!(expected, "        tensor<fp16, {w_ref}> {wname} = constexpr_lut_to_dense(indices=tensor<uint4, {w_ref}>(BLOBFILE(path=string(\"{wpath}\"), offset=uint64(64))), lut=tensor<fp16, {lut_ref}>(BLOBFILE(path=string(\"{spath}\"), offset=uint64(64))))[name=string(\"{wname}\")];").unwrap();
        } else {
            writeln!(expected, "        tensor<fp16, {w_ref}> {wname} = const()[name=string(\"{wname}\"), val=tensor<fp16, {w_ref}>(BLOBFILE(path=string(\"{wpath}\"), offset=uint64(64)))];").unwrap();
        }
        writeln!(expected, "        tensor<fp16, {s_ref}> {q} = conv(dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight={wname},x={prev})[name=string(\"{q}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {s_ref}> {a} = mul(x={q},y={prev})[name=string(\"{a}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {s_ref}> {b} = add(x={a},y={q})[name=string(\"{b}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {s_ref}> {un} = silu(x={b})[name=string(\"{un}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {s_ref}> {bi} = real_div(x={un},y={a})[name=string(\"{bi}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {s_ref}> {sg} = sigmoid(x={bi})[name=string(\"{sg}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {s_ref}> {sm} = softmax(axis=ax_c,x={sg})[name=string(\"{sm}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {h_ref}> {r} = reshape(shape=rsh,x={sm})[name=string(\"{r}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {h_ref}> {t} = transpose(perm=perm,x={r})[name=string(\"{t}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {h_ref}> {m} = matmul(transpose_x=f_false,transpose_y=f_false,x={r},y={t})[name=string(\"{m}\")];").unwrap();
        writeln!(expected, "        tensor<fp16, {s_ref}> {rs} = reduce_sum(x={sm},axes=perm,keep_dims=kd)[name=string(\"{rs}\")];").unwrap();
        specs.push(LayerSpec {
            use_int8,
            use_lut,
            wname,
            wpath,
            spath,
            prev,
            rs: rs.clone(),
        });
        prev = rs;
    }
    writeln!(expected, "    }} -> ({prev});\n}}").unwrap();

    let live_before = LIVE.load(Relaxed);
    let before = BYTES.load(Relaxed);
    let mut prog = MilProgram::new(black_box(c), black_box(s));
    prog.emit_conv_constants();
    prog.emit_int32_scalar("ax_c", 1);
    prog.emit_bool_scalar("kd", true);
    prog.emit_bool_scalar("f_false", false);
    prog.emit_int32_1d("perm", &[0, 2, 1, 3]);
    let rsh_vals = [1, h as i32, s as i32, (c / h) as i32];
    prog.emit_int32_1d("rsh", &rsh_vals);

    for spec in &specs {
        if spec.use_int8 {
            prog.emit_int8_weight_const(&spec.wname, &w_shape, &spec.wpath, &spec.spath);
        } else if spec.use_lut {
            prog.emit_lut_weight_const(
                &spec.wname,
                &w_shape,
                "uint4",
                &spec.wpath,
                &[c, 1, 1, 16],
                &spec.spath,
            );
        } else {
            prog.emit_weight_const(&spec.wname, &w_shape, &spec.wpath);
        }
        let vq = prog.next_var("q");
        let va = prog.next_var("a");
        let vb = prog.next_var("b");
        let vr = prog.next_var("r");
        let vt = prog.next_var("t");
        let vm = prog.next_var("m");
        let vsm = prog.next_var("sm");
        let vsg = prog.next_var("sg");
        let vun = prog.next_var("un");
        let vbi = prog.next_var("bi");
        let vrs = prog.next_var("rs");
        prog.emit_conv(&vq, &shape, &spec.wname, &spec.prev);
        prog.emit_mul(&va, &shape, &vq, &spec.prev);
        prog.emit_add(&vb, &shape, &va, &vq);
        prog.emit_unary("silu", &vun, &shape, &vb);
        prog.emit_binary("real_div", &vbi, &shape, &vun, &va);
        prog.emit_sigmoid(&vsg, &shape, &vbi);
        prog.emit_softmax(&vsm, &shape, "ax_c", &vsg);
        prog.emit_reshape(&vr, &head_shape, "rsh", &vsm);
        prog.emit_transpose(&vt, &head_shape, "perm", &vr);
        prog.emit_matmul(&vm, &head_shape, "f_false", "f_false", &vr, &vt);
        prog.emit_reduce_sum(&vrs, &shape, &vsm, "perm", "kd");
        assert_eq!(vrs, spec.rs);
    }

    let actual = prog.finalize(&prev);
    bytes += BYTES.load(Relaxed) - before;

    assert_eq!(actual, expected, "transformer MIL mismatch");
    drop(actual);

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

#[inline(never)]
fn build_small_and_multi(c: usize, s: usize) -> usize {
    let mut bytes = 0usize;

    // 1. Small fp32 program with cast, sub, pow, slice, concat, reduce_argmax, finalize_multi.
    let shape = [1, c, 1, s];
    let cat_shape = [1, c * 2, 1, s];
    let s_ref = ref_shape_str(&shape);
    let cat_ref = ref_shape_str(&cat_shape);

    let mut exp = String::new();
    exp.push_str(REF_HEADER);
    writeln!(exp, "    func main<ios18>(tensor<fp32, [1, {c}, 1, {s}]> x) {{").unwrap();
    writeln!(exp, "        tensor<fp16, {s_ref}> x16 = cast(dtype=string(\"fp16\"),x=x)[name=string(\"x16\")];").unwrap();
    writeln!(exp, "        tensor<fp16, {s_ref}> d = sub(x=x16,y=x16)[name=string(\"d\")];").unwrap();
    writeln!(exp, "        tensor<fp16, {s_ref}> pw = pow(x=d,y=d)[name=string(\"pw\")];").unwrap();
    writeln!(exp, "        int32 ax = const()[name=string(\"ax\"), val=int32(1)];").unwrap();
    writeln!(exp, "        bool il = const()[name=string(\"il\"), val=bool(false)];").unwrap();
    writeln!(exp, "        tensor<int32, [4]> beg = const()[name=string(\"beg\"), val=tensor<int32, [4]>([0,0,0,0])];").unwrap();
    writeln!(exp, "        tensor<fp16, {s_ref}> sl = slice_by_size(x=pw,begin=beg,size=beg)[name=string(\"sl\")];").unwrap();
    writeln!(exp, "        tensor<fp16, {cat_ref}> ct = concat(axis=ax,interleave=il,values=(sl,x16))[name=string(\"ct\")];").unwrap();
    writeln!(exp, "        tensor<fp16, {s_ref}> rm = reduce_max(x=ct,axes=ax,keep_dims=il)[name=string(\"rm\")];").unwrap();
    writeln!(exp, "        tensor<int32, {s_ref}> am = reduce_argmax(x=rm,axis=ax,keep_dims=il)[name=string(\"am\")];").unwrap();
    writeln!(exp, "        // trailer").unwrap();
    writeln!(exp, "    }} -> (am, rm);\n}}").unwrap();

    let mut mexp = String::new();
    mexp.push_str(REF_HEADER);
    writeln!(
        mexp,
        "    func main<ios18>(tensor<fp16, {s_ref}> a_x, tensor<fp16, {s_ref}> b_cos, tensor<fp16, {s_ref}> c_sin) {{"
    )
    .unwrap();
    writeln!(mexp, "        tensor<fp16, {s_ref}> y = mul(x=a_x,y=b_cos)[name=string(\"y\")];").unwrap();
    writeln!(mexp, "        tensor<fp16, {s_ref}> z = add(x=y,y=c_sin)[name=string(\"z\")];").unwrap();
    writeln!(mexp, "    }} -> (z);\n}}").unwrap();

    let live_before = LIVE.load(Relaxed);

    let before = BYTES.load(Relaxed);
    let mut p = MilProgram::new_fp32(black_box(c), black_box(s));
    p.emit_cast("x16", &shape, "x", "fp16");
    p.emit_sub("d", &shape, "x16", "x16");
    p.emit_pow("pw", &shape, "d", "d");
    p.emit_scalar_const("ax", "int32", "1");
    p.emit_scalar_const("il", "bool", "false");
    p.emit_tensor_const("beg", &[4], "int32", "[0,0,0,0]");
    p.emit_slice_by_size("sl", &shape, "pw", "beg", "beg");
    p.emit_concat("ct", &cat_shape, "ax", "il", &["sl", "x16"]);
    p.emit_reduce("reduce_max", "rm", &shape, "ct", "ax", "il");
    p.emit_reduce_argmax_i32("am", &shape, "rm", "ax", "il");
    p.emit_raw("        // trailer");
    let out = p.finalize_multi(&["am", "rm"]);
    bytes += BYTES.load(Relaxed) - before;
    assert_eq!(out, exp, "fp32 multi-output MIL mismatch");
    drop(out);

    // 2. Multi-input program (alphabetically ordered names).
    let inputs: [(&str, &[usize]); 3] = [("a_x", &shape), ("b_cos", &shape), ("c_sin", &shape)];
    let before = BYTES.load(Relaxed);
    let mut mp = MilProgram::with_inputs(black_box(&inputs));
    mp.emit_mul("y", &shape, "a_x", "b_cos");
    mp.emit_add("z", &shape, "y", "c_sin");
    let mout = mp.finalize("z");
    bytes += BYTES.load(Relaxed) - before;
    assert_eq!(mout, mexp, "multi-input MIL mismatch");
    drop(mout);

    let live_after = LIVE.load(Relaxed);
    assert!(
        live_after <= live_before,
        "heap leak detected: live_before={live_before}, live_after={live_after}"
    );
    bytes
}

fn main() {
    // Two independent passes with distinct dimensions and op selections.
    let mut bytes = build_transformer_block(768, 256, 12, 16, 0x9e37_79b9_7f4a_7c15);
    bytes += build_small_and_multi(512, 128);
    bytes += build_transformer_block(1024, 512, 16, 12, 0xbf58_476d_1ce4_e5b9);
    bytes += build_small_and_multi(256, 64);
    println!("{{\"score\":{bytes}}}");
}
