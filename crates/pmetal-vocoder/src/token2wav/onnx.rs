//! Minimal zero-dependency ONNX protobuf reader for loading initializers
//! and graph node wiring directly into MLX arrays (no ONNXRuntime).

use std::collections::HashMap;
use std::path::Path;

use pmetal_runtime::compat::Array;

use crate::error::{Result, VocoderError};

/// ONNX `TensorProto.DataType` values we decode.
pub const ONNX_FLOAT: i32 = 1;
pub const ONNX_INT64: i32 = 7;
pub const ONNX_FLOAT16: i32 = 10;

/// Raw tensor extracted from an ONNX `GraphProto.initializer`.
#[derive(Debug, Clone)]
pub struct OnnxTensor {
    /// Tensor name.
    pub name: String,
    /// ONNX `TensorProto.data_type`.
    pub data_type: i32,
    /// Dimension sizes.
    pub dims: Vec<i64>,
    /// Raw little-endian bytes (from `raw_data` or `float_data`).
    pub raw_data: Vec<u8>,
}

impl OnnxTensor {
    /// Element count.
    pub fn numel(&self) -> usize {
        self.dims.iter().map(|&d| d.max(0) as usize).product()
    }

    /// Shape as `i32` slice suitable for MLX.
    pub fn shape_i32(&self) -> Result<Vec<i32>> {
        self.dims
            .iter()
            .map(|&d| {
                i32::try_from(d).map_err(|_| {
                    VocoderError::WeightLoad(format!(
                        "ONNX tensor `{}` dim {d} overflows i32",
                        self.name
                    ))
                })
            })
            .collect()
    }

    /// Decode a floating-point ONNX initializer (`FLOAT` or `FLOAT16`) into an
    /// MLX float32 [`Array`].
    pub fn to_f32_array(&self) -> Result<Array> {
        let shape = self.shape_i32()?;
        let numel = self.numel();
        let vals: Vec<f32> = match self.data_type {
            ONNX_FLOAT => {
                let expected = numel.checked_mul(4).ok_or_else(|| {
                    VocoderError::WeightLoad(format!("ONNX tensor `{}` size overflow", self.name))
                })?;
                if self.raw_data.len() != expected {
                    return Err(VocoderError::WeightLoad(format!(
                        "ONNX float tensor `{}` has {} bytes, expected {expected}",
                        self.name,
                        self.raw_data.len()
                    )));
                }
                self.raw_data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            }
            ONNX_FLOAT16 => {
                let expected = numel.checked_mul(2).ok_or_else(|| {
                    VocoderError::WeightLoad(format!("ONNX tensor `{}` size overflow", self.name))
                })?;
                if self.raw_data.len() != expected {
                    return Err(VocoderError::WeightLoad(format!(
                        "ONNX fp16 tensor `{}` has {} bytes, expected {expected}",
                        self.name,
                        self.raw_data.len()
                    )));
                }
                self.raw_data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| half::f16::from_le_bytes(*b).to_f32())
                    .collect()
            }
            other => {
                return Err(VocoderError::WeightLoad(format!(
                    "ONNX tensor `{}` has unsupported float dtype {other}",
                    self.name
                )));
            }
        };
        Ok(Array::from_f32_slice(&vals, &shape))
    }
}

/// Decoded ONNX `NodeProto` metadata.
#[derive(Debug, Clone)]
pub struct OnnxNode {
    /// Node name (e.g. `"/head/conv1/Conv"`).
    pub name: String,
    /// Operator type (e.g. `"Conv"`, `"BatchNormalization"`, `"MatMul"`).
    pub op_type: String,
    /// Input tensor/initializer names.
    pub inputs: Vec<String>,
    /// Output tensor names.
    pub outputs: Vec<String>,
    /// Float node attributes (e.g. `"epsilon"`).
    pub float_attrs: HashMap<String, f32>,
    /// Integer node attributes (e.g. `"group"`).
    pub int_attrs: HashMap<String, i64>,
}

/// Decoded ONNX `GraphProto` containing nodes and initializers.
#[derive(Debug, Clone)]
pub struct OnnxGraph {
    /// Graph nodes in topological order.
    pub nodes: Vec<OnnxNode>,
    /// Initializer tensors keyed by name.
    pub initializers: HashMap<String, OnnxTensor>,
}

impl OnnxGraph {
    /// Load and parse an `.onnx` file from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::parse(&bytes)
    }

    /// Parse ONNX protobuf wire bytes (`ModelProto`).
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut graph_range = None;
        for (field, wire, val) in FieldIter::new(data, 0, data.len()) {
            if field == 7 && wire == 2 {
                graph_range = Some(val);
                break;
            }
        }
        let Some(WireValue::Bytes(gs, ge)) = graph_range else {
            return Err(VocoderError::WeightLoad(
                "ONNX file missing ModelProto.graph (field 7)".into(),
            ));
        };

        let mut nodes = Vec::new();
        let mut initializers = HashMap::new();
        for (field, wire, val) in FieldIter::new(data, gs, ge) {
            match (field, wire, val) {
                (1, 2, WireValue::Bytes(ns, ne)) => {
                    nodes.push(parse_node(data, ns, ne)?);
                }
                (5, 2, WireValue::Bytes(ts, te)) => {
                    let tensor = parse_tensor(data, ts, te)?;
                    initializers.insert(tensor.name.clone(), tensor);
                }
                _ => {}
            }
        }
        Ok(Self {
            nodes,
            initializers,
        })
    }

    /// Helper to convert an initializer directly into a float32 MLX array.
    pub fn tensor_f32(&self, name: &str) -> Result<Array> {
        self.initializers
            .get(name)
            .ok_or_else(|| VocoderError::WeightLoad(format!("ONNX missing initializer `{name}`")))?
            .to_f32_array()
    }
}

fn parse_node(data: &[u8], start: usize, end: usize) -> Result<OnnxNode> {
    let mut name = String::new();
    let mut op_type = String::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut float_attrs = HashMap::new();
    let mut int_attrs = HashMap::new();

    for (field, wire, val) in FieldIter::new(data, start, end) {
        match (field, wire, val) {
            (1, 2, WireValue::Bytes(s, e)) => inputs.push(decode_str(&data[s..e])),
            (2, 2, WireValue::Bytes(s, e)) => outputs.push(decode_str(&data[s..e])),
            (3, 2, WireValue::Bytes(s, e)) => name = decode_str(&data[s..e]),
            (4, 2, WireValue::Bytes(s, e)) => op_type = decode_str(&data[s..e]),
            (5, 2, WireValue::Bytes(s, e)) => {
                let mut attr_name = String::new();
                let mut attr_f = None;
                let mut attr_i = None;
                for (af, aw, av) in FieldIter::new(data, s, e) {
                    match (af, aw, av) {
                        (1, 2, WireValue::Bytes(as_, ae)) => attr_name = decode_str(&data[as_..ae]),
                        (2, 5, WireValue::Fixed32(b)) => attr_f = Some(f32::from_le_bytes(b)),
                        (3, 0, WireValue::Varint(v)) => attr_i = Some(v as i64),
                        _ => {}
                    }
                }
                if !attr_name.is_empty() {
                    if let Some(f) = attr_f {
                        float_attrs.insert(attr_name, f);
                    } else if let Some(i) = attr_i {
                        int_attrs.insert(attr_name, i);
                    }
                }
            }
            _ => {}
        }
    }
    Ok(OnnxNode {
        name,
        op_type,
        inputs,
        outputs,
        float_attrs,
        int_attrs,
    })
}

fn parse_tensor(data: &[u8], start: usize, end: usize) -> Result<OnnxTensor> {
    let mut dims = Vec::new();
    let mut data_type = 0i32;
    let mut name = String::new();
    let mut raw_data = Vec::new();
    let mut float_data = Vec::new();

    for (field, wire, val) in FieldIter::new(data, start, end) {
        match (field, wire, val) {
            (1, 0, WireValue::Varint(v)) => dims.push(v as i64),
            (1, 2, WireValue::Bytes(s, e)) => {
                let mut pos = s;
                while pos < e {
                    let (v, next) = read_varint(data, pos, e)?;
                    dims.push(v as i64);
                    pos = next;
                }
            }
            (2, 0, WireValue::Varint(v)) => data_type = v as i32,
            (4, 5, WireValue::Fixed32(b)) => float_data.extend_from_slice(&b),
            (4, 2, WireValue::Bytes(s, e)) => float_data.extend_from_slice(&data[s..e]),
            (8, 2, WireValue::Bytes(s, e)) => name = decode_str(&data[s..e]),
            (9, 2, WireValue::Bytes(s, e)) => raw_data = data[s..e].to_vec(),
            _ => {}
        }
    }
    if raw_data.is_empty() && !float_data.is_empty() {
        raw_data = float_data;
    }
    Ok(OnnxTensor {
        name,
        data_type,
        dims,
        raw_data,
    })
}

fn decode_str(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[derive(Clone, Copy)]
enum WireValue {
    Varint(u64),
    Fixed64,
    Bytes(usize, usize),
    Fixed32([u8; 4]),
}

struct FieldIter<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> FieldIter<'a> {
    fn new(data: &'a [u8], start: usize, end: usize) -> Self {
        Self {
            data,
            pos: start,
            end: end.min(data.len()),
        }
    }
}

impl Iterator for FieldIter<'_> {
    type Item = (u64, u8, WireValue);

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.end {
            return None;
        }
        let (tag, after_tag) = read_varint(self.data, self.pos, self.end).ok()?;
        self.pos = after_tag;
        let field = tag >> 3;
        let wire = (tag & 7) as u8;
        let val = match wire {
            0 => {
                let (v, next) = read_varint(self.data, self.pos, self.end).ok()?;
                self.pos = next;
                WireValue::Varint(v)
            }
            1 => {
                if self.pos + 8 > self.end {
                    return None;
                }
                self.pos += 8;
                WireValue::Fixed64
            }
            2 => {
                let (len, after_len) = read_varint(self.data, self.pos, self.end).ok()?;
                let len = len as usize;
                let end = after_len.checked_add(len)?;
                if end > self.end {
                    return None;
                }
                self.pos = end;
                WireValue::Bytes(after_len, end)
            }
            5 => {
                if self.pos + 4 > self.end {
                    return None;
                }
                let mut b = [0u8; 4];
                b.copy_from_slice(&self.data[self.pos..self.pos + 4]);
                self.pos += 4;
                WireValue::Fixed32(b)
            }
            _ => return None,
        };
        Some((field, wire, val))
    }
}

fn read_varint(data: &[u8], mut pos: usize, end: usize) -> Result<(u64, usize)> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while pos < end && shift < 64 {
        let b = data[pos];
        pos += 1;
        result |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok((result, pos));
        }
        shift += 7;
    }
    Err(VocoderError::WeightLoad(
        "truncated or malformed protobuf varint in ONNX file".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn push_bytes(out: &mut Vec<u8>, field: u64, bytes: &[u8]) {
        push_varint(out, (field << 3) | 2);
        push_varint(out, bytes.len() as u64);
        out.extend_from_slice(bytes);
    }

    #[test]
    fn parses_synthetic_onnx_model_graph() {
        // TensorProto: dims=[2], data_type=1 (FLOAT), name="w", raw_data=[1.5, -2.5]
        let mut tensor = Vec::new();
        push_bytes(&mut tensor, 1, &[2]);
        push_varint(&mut tensor, 2 << 3);
        push_varint(&mut tensor, ONNX_FLOAT as u64);
        push_bytes(&mut tensor, 8, b"w");
        let mut raw = Vec::new();
        raw.extend_from_slice(&1.5f32.to_le_bytes());
        raw.extend_from_slice(&(-2.5f32).to_le_bytes());
        push_bytes(&mut tensor, 9, &raw);

        // NodeProto: input=["x","w"], output=["y"], name="/conv/Conv", op_type="Conv"
        let mut node = Vec::new();
        push_bytes(&mut node, 1, b"x");
        push_bytes(&mut node, 1, b"w");
        push_bytes(&mut node, 2, b"y");
        push_bytes(&mut node, 3, b"/conv/Conv");
        push_bytes(&mut node, 4, b"Conv");
        // Attr epsilon=1e-5
        let mut attr = Vec::new();
        push_bytes(&mut attr, 1, b"epsilon");
        push_varint(&mut attr, (2 << 3) | 5);
        attr.extend_from_slice(&1e-5f32.to_le_bytes());
        push_bytes(&mut node, 5, &attr);

        let mut graph = Vec::new();
        push_bytes(&mut graph, 1, &node);
        push_bytes(&mut graph, 5, &tensor);

        let mut model = Vec::new();
        push_bytes(&mut model, 7, &graph);

        let parsed = OnnxGraph::parse(&model).expect("parse onnx");
        assert_eq!(parsed.nodes.len(), 1);
        assert_eq!(parsed.nodes[0].op_type, "Conv");
        assert_eq!(parsed.nodes[0].inputs, vec!["x", "w"]);
        assert!((parsed.nodes[0].float_attrs["epsilon"] - 1e-5).abs() < 1e-9);
        let w = parsed.tensor_f32("w").expect("w");
        w.eval();
        assert_eq!(w.shape(), &[2]);
        assert_eq!(w.as_slice::<f32>(), &[1.5, -2.5]);
    }
}
