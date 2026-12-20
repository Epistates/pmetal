//! MIL 1.3 program builder for Apple Neural Engine.
//!
//! Provides a safe, composable builder pattern for generating MIL (Machine
//! Learning Intermediate Language) programs. Each kernel generator produces
//! a complete MIL text string that can be compiled by the ANE runtime.
//!
//! MIL programs follow the format:
//! ```text
//! program(1.3)
//! [buildInfo = dict<string, string>({...})]
//! {
//!     func main<ios18>(tensor<fp16, [1, C, 1, S]> x) {
//!         ...
//!     } -> (output);
//! }
//! ```

use std::fmt::Write;

/// MIL program header with build info matching the ANE reference.
/// Note: MIL dict literals require double-brace wrapping: `dict<K,V>({{k1,v1},{k2,v2}})`.
const MIL_HEADER: &str = concat!(
    "program(1.3)\n",
    "[buildInfo = dict<string, string>({{",
    "\"coremlc-component-MIL\", \"3510.2.1\"}, ",
    "{\"coremlc-version\", \"3505.4.1\"}, ",
    "{\"coremltools-component-milinternal\", \"\"}, ",
    "{\"coremltools-version\", \"9.0\"}})]",
    "\n{\n"
);

/// Shared conv constants used by all kernel generators.
const CONV_CONST: &str = concat!(
    "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n",
    "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n",
    "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n",
    "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n",
    "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n",
);

/// A MIL program under construction.
pub struct MilProgram {
    text: String,
    var_counter: usize,
}

impl MilProgram {
    /// Create a new MIL program with header and fp16 function signature.
    ///
    /// Input is `tensor<fp16, [1, C, 1, S]> x`.
    pub fn new(input_channels: usize, seq_len: usize) -> Self {
        let mut text = String::with_capacity(8192);
        text.push_str(MIL_HEADER);
        writeln!(
            text,
            "    func main<ios18>(tensor<fp16, [1, {}, 1, {}]> x) {{",
            input_channels, seq_len
        )
        .expect("fmt::Write for String is infallible");
        Self {
            text,
            var_counter: 0,
        }
    }

    /// Create a new MIL program with fp32 input signature.
    ///
    /// Input is `tensor<fp32, [1, C, 1, S]> x`. Used for dynamic weight
    /// pipeline where activations + weights are packed in fp32 IOSurfaces.
    pub fn new_fp32(input_channels: usize, spatial: usize) -> Self {
        let mut text = String::with_capacity(16384);
        text.push_str(MIL_HEADER);
        writeln!(
            text,
            "    func main<ios18>(tensor<fp32, [1, {}, 1, {}]> x) {{",
            input_channels, spatial
        )
        .expect("fmt::Write for String is infallible");
        Self {
            text,
            var_counter: 0,
        }
    }

    /// Create a MIL program whose inputs are fp16 tensors with the given
    /// names and shapes.
    ///
    /// The ANE binds inputs in the alphabetical order of their names, not the
    /// order they're declared in, so callers name them to sort the way they
    /// pass surfaces (`a_x`, `b_cos`, ...).
    pub fn with_inputs(inputs: &[(&str, &[usize])]) -> Self {
        debug_assert!(
            inputs.windows(2).all(|w| w[0].0 < w[1].0),
            "inputs must be named in alphabetical order"
        );
        let mut text = String::with_capacity(65536);
        text.push_str(MIL_HEADER);
        let params: Vec<String> = inputs
            .iter()
            .map(|(name, shape)| format!("tensor<fp16, {}> {}", format_shape(shape), name))
            .collect();
        writeln!(text, "    func main<ios18>({}) {{", params.join(", "))
            .expect("fmt::Write for String is infallible");
        Self {
            text,
            var_counter: 0,
        }
    }

    /// Emit an int8 weight, quantized per output channel, as a constant the
    /// ANE dequantizes as it reads it: `w[o, ..] = scale[o] * data[o, ..]`.
    ///
    /// `shape` is the weight's `[O, I, 1, 1]`; the int8 data and the fp16
    /// `[O, 1, 1, 1]` scales are separate blobs.
    pub fn emit_int8_weight_const(
        &mut self,
        name: &str,
        shape: &[usize],
        data_path: &str,
        scale_path: &str,
    ) {
        let shape_str = format_shape(shape);
        let scale_shape = format_shape(&[shape[0], 1, 1, 1]);
        writeln!(
            self.text,
            "        tensor<fp16, {shape_str}> {name} = constexpr_blockwise_shift_scale(data=tensor<int8, {shape_str}>(BLOBFILE(path=string(\"{data_path}\"), offset=uint64(64))), scale=tensor<fp16, {scale_shape}>(BLOBFILE(path=string(\"{scale_path}\"), offset=uint64(64))))[name=string(\"{name}\")];"
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a unary op (`exp`, `abs`, `sqrt`, `silu`, ...).
    pub fn emit_unary(&mut self, op: &str, result_name: &str, shape: &[usize], x: &str) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {shape_str}> {result_name} = {op}(x={x})[name=string(\"{result_name}\")];"
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a binary elementwise op (`real_div`, `maximum`, ...).
    pub fn emit_binary(&mut self, op: &str, result_name: &str, shape: &[usize], x: &str, y: &str) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {shape_str}> {result_name} = {op}(x={x},y={y})[name=string(\"{result_name}\")];"
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a reduction (`reduce_max`, `reduce_sum`, ...) over `axes_name`.
    pub fn emit_reduce(
        &mut self,
        op: &str,
        result_name: &str,
        shape: &[usize],
        input: &str,
        axes_name: &str,
        keep_dims_name: &str,
    ) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {shape_str}> {result_name} = {op}(x={input},axes={axes_name},keep_dims={keep_dims_name})[name=string(\"{result_name}\")];"
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit shared conv constants (pad, strides, dilations, groups).
    pub fn emit_conv_constants(&mut self) {
        self.text.push_str(CONV_CONST);
    }

    /// Emit a const declaration for a BLOBFILE weight.
    ///
    /// The `offset=uint64(64)` points to the blob descriptor header (DEADBEEF magic)
    /// at byte 64, which contains the actual data offset (128) in its own fields.
    pub fn emit_weight_const(&mut self, name: &str, shape: &[usize], blob_path: &str) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = const()[name=string(\"{}\"), val=tensor<fp16, {}>(BLOBFILE(path=string(\"{}\"), offset=uint64(64)))];",
            shape_str, name, name, shape_str, blob_path
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a const scalar value.
    pub fn emit_scalar_const(&mut self, name: &str, dtype: &str, value: &str) {
        writeln!(
            self.text,
            "        {} {} = const()[name=string(\"{}\"), val={}({})];",
            dtype, name, name, dtype, value
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a const tensor value (inline, not BLOBFILE).
    pub fn emit_tensor_const(&mut self, name: &str, shape: &[usize], dtype: &str, value: &str) {
        let shape_str = format_shape_dtype(shape, dtype);
        writeln!(
            self.text,
            "        {} {} = const()[name=string(\"{}\"), val={}({})];",
            shape_str, name, name, shape_str, value
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a 1x1 convolution (linear layer on ANE).
    pub fn emit_conv(
        &mut self,
        result_name: &str,
        result_shape: &[usize],
        weight_name: &str,
        input_name: &str,
    ) {
        let shape_str = format_shape(result_shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = conv(dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight={},x={})[name=string(\"{}\")];",
            shape_str, result_name, weight_name, input_name, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit element-wise multiply.
    pub fn emit_mul(&mut self, result_name: &str, shape: &[usize], x: &str, y: &str) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = mul(x={},y={})[name=string(\"{}\")];",
            shape_str, result_name, x, y, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit element-wise add.
    pub fn emit_add(&mut self, result_name: &str, shape: &[usize], x: &str, y: &str) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = add(x={},y={})[name=string(\"{}\")];",
            shape_str, result_name, x, y, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit element-wise subtract.
    pub fn emit_sub(&mut self, result_name: &str, shape: &[usize], x: &str, y: &str) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = sub(x={},y={})[name=string(\"{}\")];",
            shape_str, result_name, x, y, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit reduce_sum along specified axes.
    pub fn emit_reduce_sum(
        &mut self,
        result_name: &str,
        shape: &[usize],
        input: &str,
        axes_name: &str,
        keep_dims_name: &str,
    ) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = reduce_sum(x={},axes={},keep_dims={})[name=string(\"{}\")];",
            shape_str, result_name, input, axes_name, keep_dims_name, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit pow operation.
    pub fn emit_pow(&mut self, result_name: &str, shape: &[usize], x: &str, y: &str) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = pow(x={},y={})[name=string(\"{}\")];",
            shape_str, result_name, x, y, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit reshape.
    pub fn emit_reshape(
        &mut self,
        result_name: &str,
        shape: &[usize],
        shape_var: &str,
        input: &str,
    ) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = reshape(shape={},x={})[name=string(\"{}\")];",
            shape_str, result_name, shape_var, input, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit transpose.
    pub fn emit_transpose(
        &mut self,
        result_name: &str,
        shape: &[usize],
        perm_var: &str,
        input: &str,
    ) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = transpose(perm={},x={})[name=string(\"{}\")];",
            shape_str, result_name, perm_var, input, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit matmul.
    pub fn emit_matmul(
        &mut self,
        result_name: &str,
        shape: &[usize],
        transpose_x: &str,
        transpose_y: &str,
        x: &str,
        y: &str,
    ) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = matmul(transpose_x={},transpose_y={},x={},y={})[name=string(\"{}\")];",
            shape_str, result_name, transpose_x, transpose_y, x, y, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit softmax.
    pub fn emit_softmax(
        &mut self,
        result_name: &str,
        shape: &[usize],
        axis_var: &str,
        input: &str,
    ) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = softmax(axis={},x={})[name=string(\"{}\")];",
            shape_str, result_name, axis_var, input, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit sigmoid.
    pub fn emit_sigmoid(&mut self, result_name: &str, shape: &[usize], input: &str) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = sigmoid(x={})[name=string(\"{}\")];",
            shape_str, result_name, input, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit concat along axis.
    pub fn emit_concat(
        &mut self,
        result_name: &str,
        shape: &[usize],
        axis_var: &str,
        interleave_var: &str,
        values: &[&str],
    ) {
        let shape_str = format_shape(shape);
        let vals = values.join(",");
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = concat(axis={},interleave={},values=({}))[name=string(\"{}\")];",
            shape_str, result_name, axis_var, interleave_var, vals, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit slice_by_size.
    pub fn emit_slice_by_size(
        &mut self,
        result_name: &str,
        shape: &[usize],
        input: &str,
        begin_var: &str,
        size_var: &str,
    ) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<fp16, {}> {} = slice_by_size(x={},begin={},size={})[name=string(\"{}\")];",
            shape_str, result_name, input, begin_var, size_var, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a dtype cast operation.
    ///
    /// `from_dtype` / `to_dtype` are MIL dtype strings like `"fp16"`, `"fp32"`.
    pub fn emit_cast(&mut self, result_name: &str, shape: &[usize], input: &str, to_dtype: &str) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<{}, {}> {} = cast(dtype=string(\"{}\"),x={})[name=string(\"{}\")];",
            to_dtype, shape_str, result_name, to_dtype, input, result_name
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a palettized LUT4 or LUT6 weight constant dequantized on-chip via
    /// MIL 1.3 `constexpr_lut_to_dense(indices=..., lut=...)`.
    pub fn emit_lut_weight_const(
        &mut self,
        name: &str,
        shape: &[usize],
        index_dtype: &str,
        indices_path: &str,
        lut_shape: &[usize],
        lut_path: &str,
    ) {
        let shape_str = format_shape(shape);
        let lut_shape_str = format_shape(lut_shape);
        writeln!(
            self.text,
            "        tensor<fp16, {shape_str}> {name} = constexpr_lut_to_dense(indices=tensor<{index_dtype}, {shape_str}>(BLOBFILE(path=string(\"{indices_path}\"), offset=uint64(64))), lut=tensor<fp16, {lut_shape_str}>(BLOBFILE(path=string(\"{lut_path}\"), offset=uint64(64))))[name=string(\"{name}\")];"
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit an `int32` scalar constant.
    pub fn emit_int32_scalar(&mut self, name: &str, value: i32) {
        writeln!(
            self.text,
            "        int32 {name} = const()[name=string(\"{name}\"), val=int32({value})];"
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a `bool` scalar constant.
    pub fn emit_bool_scalar(&mut self, name: &str, value: bool) {
        writeln!(
            self.text,
            "        bool {name} = const()[name=string(\"{name}\"), val=bool({value})];"
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a 1D `int32` constant tensor (used for `axes` in reductions).
    pub fn emit_int32_1d(&mut self, name: &str, values: &[i32]) {
        let elems: Vec<String> = values.iter().map(i32::to_string).collect();
        writeln!(
            self.text,
            "        tensor<int32, [{}]> {name} = const()[name=string(\"{name}\"), val=tensor<int32, [{}]>([{}])];",
            values.len(),
            values.len(),
            elems.join(",")
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit an in-graph `reduce_argmax` producing `int32` winner indices along
    /// scalar `axis_var`.
    pub fn emit_reduce_argmax_i32(
        &mut self,
        result_name: &str,
        shape: &[usize],
        input: &str,
        axis_var: &str,
        keep_dims_var: &str,
    ) {
        let shape_str = format_shape(shape);
        writeln!(
            self.text,
            "        tensor<int32, {shape_str}> {result_name} = reduce_argmax(x={input},axis={axis_var},keep_dims={keep_dims_var})[name=string(\"{result_name}\")];"
        )
        .expect("fmt::Write for String is infallible");
    }

    /// Emit a raw line of MIL text.
    pub fn emit_raw(&mut self, line: &str) {
        self.text.push_str(line);
        if !line.ends_with('\n') {
            self.text.push('\n');
        }
    }

    /// Finalize the program with the output variable.
    pub fn finalize(mut self, output_name: &str) -> String {
        write!(self.text, "    }} -> ({});\n}}\n", output_name)
            .expect("fmt::Write for String is infallible");
        self.text
    }

    /// Finalize the program with multiple output variables (tuple output).
    pub fn finalize_multi(mut self, output_names: &[&str]) -> String {
        let outs = output_names.join(", ");
        write!(self.text, "    }} -> ({});\n}}\n", outs)
            .expect("fmt::Write for String is infallible");
        self.text
    }

    /// Generate a unique variable name.
    pub fn next_var(&mut self, prefix: &str) -> String {
        self.var_counter += 1;
        format!("{}_{}", prefix, self.var_counter)
    }
}

/// Format a shape array as MIL tensor dimension string: `[1, 768, 1, 256]`.
fn format_shape(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    format!("[{}]", dims.join(", "))
}

/// Format a shape with dtype: `tensor<fp16, [1, 768, 1, 256]>`.
fn format_shape_dtype(shape: &[usize], dtype: &str) -> String {
    format!("tensor<{}, {}>", dtype, format_shape(shape))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mil_program_basic() {
        let mut prog = MilProgram::new(768, 256);
        prog.emit_mul("sq", &[1, 768, 1, 256], "x", "x");
        let text = prog.finalize("sq");

        assert!(text.contains("program(1.3)"));
        assert!(text.contains("func main<ios18>"));
        assert!(text.contains("tensor<fp16, [1, 768, 1, 256]> x"));
        assert!(text.contains("mul(x=x,y=x)"));
        assert!(text.contains("} -> (sq);"));
    }

    #[test]
    fn test_mil_conv_constants() {
        let mut prog = MilProgram::new(768, 256);
        prog.emit_conv_constants();
        let text = prog.finalize("x");
        assert!(
            text.contains("string pt"),
            "should contain pad_type var 'pt'"
        );
        assert!(
            text.contains("st = const()"),
            "should contain strides var 'st'"
        );
        assert!(
            text.contains("dl = const()"),
            "should contain dilations var 'dl'"
        );
    }

    #[test]
    fn test_mil_weight_const() {
        let mut prog = MilProgram::new(768, 256);
        prog.emit_weight_const("Wq", &[768, 768, 1, 1], "@model_path/weights/wq.bin");
        let text = prog.finalize("x");
        assert!(text.contains("BLOBFILE(path=string(\"@model_path/weights/wq.bin\")"));
        assert!(text.contains("[768, 768, 1, 1]"));
    }

    #[test]
    fn test_mil_fp32_input() {
        let prog = MilProgram::new_fp32(768, 512);
        let text = prog.finalize("x");
        assert!(text.contains("tensor<fp32, [1, 768, 1, 512]> x"));
    }

    #[test]
    fn test_mil_cast() {
        let mut prog = MilProgram::new_fp32(768, 512);
        prog.emit_cast("x16", &[1, 768, 1, 512], "x", "fp16");
        let text = prog.finalize("x16");
        assert!(text.contains("cast(dtype=string(\"fp16\"),x=x)"));
        assert!(text.contains("tensor<fp16, [1, 768, 1, 512]> x16"));
    }

    #[test]
    fn test_mil_concat() {
        let mut prog = MilProgram::new(768, 256);
        prog.emit_scalar_const("cax", "int32", "1");
        prog.emit_scalar_const("cid", "bool", "false");
        prog.emit_concat("out", &[1, 1536, 1, 256], "cax", "cid", &["a", "b"]);
        let text = prog.finalize("out");
        assert!(text.contains("concat(axis=cax,interleave=cid,values=(a,b))"));
    }
}
