use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use pmetal_runtime::compat::{Array, Dtype};
use pmetal_runtime::exlr8_kernel::{
    EXLR8_TILE_SIZE, Exlr8Version, default_codebook, exlr8_payload_sha256, exlr8_quantize_cpu,
};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use safetensors::{SafeTensors, serialize};

use super::format::{Exlr8Error, Exlr8Header, Exlr8LayerMeta};
use super::linear::Exlr8Linear;
use super::{
    EXLR8_META_FORMAT_KEY, EXLR8_META_FORMAT_VALUE, EXLR8_META_MANIFEST_KEY, EXLR8_META_VERSION_KEY,
};

fn check_float_tensor_view(
    tensor_name: &str,
    view: &TensorView<'_>,
    expected_shape: &[usize],
) -> Result<(), Exlr8Error> {
    if !matches!(view.dtype(), StDtype::F32 | StDtype::F16 | StDtype::BF16) {
        return Err(Exlr8Error::InvalidDtype {
            tensor: tensor_name.to_string(),
            expected: "F32 | F16 | BF16",
            actual: format!("{:?}", view.dtype()),
        });
    }
    if view.shape() != expected_shape {
        return Err(Exlr8Error::InvalidShape {
            tensor: tensor_name.to_string(),
            expected: expected_shape.to_vec(),
            actual: view.shape().to_vec(),
        });
    }
    let data = view.data();
    match view.dtype() {
        StDtype::F32 => {
            if !data.len().is_multiple_of(4) {
                return Err(Exlr8Error::SafeTensors(format!(
                    "tensor {tensor_name} byte length {} not divisible by 4",
                    data.len()
                )));
            }
            for &chunk in data.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                if !v.is_finite() {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: tensor_name.to_string(),
                    });
                }
            }
        }
        StDtype::F16 => {
            if !data.len().is_multiple_of(2) {
                return Err(Exlr8Error::SafeTensors(format!(
                    "tensor {tensor_name} byte length {} not divisible by 2",
                    data.len()
                )));
            }
            for &chunk in data.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if (bits & 0x7C00) == 0x7C00 {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: tensor_name.to_string(),
                    });
                }
            }
        }
        StDtype::BF16 => {
            if !data.len().is_multiple_of(2) {
                return Err(Exlr8Error::SafeTensors(format!(
                    "tensor {tensor_name} byte length {} not divisible by 2",
                    data.len()
                )));
            }
            for &chunk in data.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                if (bits & 0x7F80) == 0x7F80 {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: tensor_name.to_string(),
                    });
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn tensor_view_to_array(tensor_name: &str, view: &TensorView<'_>) -> Result<Array, Exlr8Error> {
    let shape: Vec<i32> = view
        .shape()
        .iter()
        .map(|&d| {
            i32::try_from(d).map_err(|_| {
                Exlr8Error::InvalidHeader(format!("tensor {tensor_name} dim {d} exceeds i32::MAX"))
            })
        })
        .collect::<Result<_, _>>()?;
    let data = view.data();
    match view.dtype() {
        StDtype::U32 => {
            let vals: Vec<u32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            Ok(Array::from_u32_slice(&vals, &shape))
        }
        StDtype::F32 => {
            let vals: Vec<f32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            Ok(Array::from_f32_slice(&vals, &shape))
        }
        StDtype::F16 => {
            let bits: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            Ok(Array::from_u16_bits_slice(
                &bits,
                &shape,
                Dtype::Float16.as_i32(),
            ))
        }
        StDtype::BF16 => {
            let bits: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            Ok(Array::from_u16_bits_slice(
                &bits,
                &shape,
                Dtype::Bfloat16.as_i32(),
            ))
        }
        other => Err(Exlr8Error::InvalidDtype {
            tensor: tensor_name.to_string(),
            expected: "U32 | F32 | F16 | BF16",
            actual: format!("{other:?}"),
        }),
    }
}

/// Validated EXLR8 v2/v4 SafeTensors checkpoint reader.
///
/// Construction validates the EXLR8 header, version, all tensor dtypes/shapes,
/// finiteness, and per-layer SHA-256 digests fail-closed before any layer can
/// be materialized onto Metal.
#[derive(Debug, Clone)]
pub struct Exlr8Checkpoint {
    header: Exlr8Header,
    bytes: Vec<u8>,
}

impl Exlr8Checkpoint {
    /// Open and fully validate an EXLR8 SafeTensors checkpoint from disk.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Exlr8Error> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(bytes)
    }

    /// Parse and fully validate an EXLR8 SafeTensors checkpoint from bytes.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, Exlr8Error> {
        let header = Exlr8Header::read_from_bytes(&bytes)?;
        let st =
            SafeTensors::deserialize(&bytes).map_err(|e| Exlr8Error::SafeTensors(e.to_string()))?;

        for (layer_name, meta) in &header.layers {
            let packed_key = format!("{layer_name}.packed");
            let scales_key = format!("{layer_name}.scales");
            let cb_key = format!("{layer_name}.codebook");
            let bias_key = format!("{layer_name}.bias");

            let packed_view = st
                .tensor(&packed_key)
                .map_err(|_| Exlr8Error::MissingTensor(packed_key.clone()))?;
            let scales_view = st
                .tensor(&scales_key)
                .map_err(|_| Exlr8Error::MissingTensor(scales_key.clone()))?;
            let cb_view = st
                .tensor(&cb_key)
                .map_err(|_| Exlr8Error::MissingTensor(cb_key.clone()))?;
            let bias_view = if meta.has_bias {
                Some(
                    st.tensor(&bias_key)
                        .map_err(|_| Exlr8Error::MissingTensor(bias_key.clone()))?,
                )
            } else {
                None
            };

            let expected_words = header
                .version
                .expected_words_per_row(meta.in_features)
                .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
            if packed_view.dtype() != StDtype::U32 {
                return Err(Exlr8Error::InvalidDtype {
                    tensor: packed_key,
                    expected: "U32",
                    actual: format!("{:?}", packed_view.dtype()),
                });
            }
            if packed_view.shape() != [meta.out_features, expected_words] {
                return Err(Exlr8Error::InvalidShape {
                    tensor: packed_key,
                    expected: vec![meta.out_features, expected_words],
                    actual: packed_view.shape().to_vec(),
                });
            }

            let expected_groups = meta.in_features / meta.group_size;
            check_float_tensor_view(
                &scales_key,
                &scales_view,
                &[meta.out_features, expected_groups],
            )?;
            check_float_tensor_view(&cb_key, &cb_view, &[header.version.codebook_len()])?;
            if let Some(ref bv) = bias_view {
                check_float_tensor_view(&bias_key, bv, &[meta.out_features])?;
            }

            let actual_sha = exlr8_payload_sha256(
                header.version,
                meta.out_features,
                meta.in_features,
                meta.group_size,
                packed_view.data(),
                scales_view.data(),
                cb_view.data(),
                bias_view.as_ref().map(TensorView::data),
            );
            if actual_sha != meta.sha256 {
                return Err(Exlr8Error::ChecksumMismatch {
                    layer: layer_name.clone(),
                    expected: meta.sha256.clone(),
                    actual: actual_sha,
                });
            }
        }

        Ok(Self { header, bytes })
    }

    /// Validated EXLR8 checkpoint header.
    pub fn header(&self) -> &Exlr8Header {
        &self.header
    }

    /// Iterate over every validated layer name in the checkpoint.
    pub fn layer_names(&self) -> impl Iterator<Item = &str> {
        self.header.layers.keys().map(String::as_str)
    }

    /// Materialize a validated [`Exlr8Linear`] layer onto the compute device.
    pub fn load_linear(
        &self,
        layer_name: &str,
        compute_dtype: Dtype,
    ) -> Result<Exlr8Linear, Exlr8Error> {
        let meta = self.header.layers.get(layer_name).ok_or_else(|| {
            Exlr8Error::MissingTensor(format!("layer {layer_name:?} not found in EXLR8 manifest"))
        })?;
        let st = SafeTensors::deserialize(&self.bytes)
            .map_err(|e| Exlr8Error::SafeTensors(e.to_string()))?;

        let packed_key = format!("{layer_name}.packed");
        let scales_key = format!("{layer_name}.scales");
        let cb_key = format!("{layer_name}.codebook");
        let bias_key = format!("{layer_name}.bias");

        let packed = tensor_view_to_array(
            &packed_key,
            &st.tensor(&packed_key)
                .map_err(|_| Exlr8Error::MissingTensor(packed_key.clone()))?,
        )?;
        let scales = tensor_view_to_array(
            &scales_key,
            &st.tensor(&scales_key)
                .map_err(|_| Exlr8Error::MissingTensor(scales_key.clone()))?,
        )?;
        let codebook = tensor_view_to_array(
            &cb_key,
            &st.tensor(&cb_key)
                .map_err(|_| Exlr8Error::MissingTensor(cb_key.clone()))?,
        )?;
        let bias = if meta.has_bias {
            Some(tensor_view_to_array(
                &bias_key,
                &st.tensor(&bias_key)
                    .map_err(|_| Exlr8Error::MissingTensor(bias_key.clone()))?,
            )?)
        } else {
            None
        };

        Exlr8Linear::new(
            self.header.version,
            meta.out_features,
            meta.in_features,
            meta.group_size,
            packed,
            scales,
            codebook,
            bias,
            compute_dtype,
        )
    }
}

/// Host payload for serializing one EXLR8 layer into SafeTensors.
#[derive(Debug, Clone)]
pub struct Exlr8LayerPayload {
    pub name: String,
    pub version: Exlr8Version,
    pub out_features: usize,
    pub in_features: usize,
    pub group_size: usize,
    pub packed: Vec<u32>,
    pub scales: Vec<f32>,
    pub codebook: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl Exlr8LayerPayload {
    /// Quantize a dense FP32 `[out_features, in_features]` matrix into an
    /// EXLR8 v2 or v4 layer payload ready for SafeTensors serialization.
    #[allow(clippy::too_many_arguments)]
    pub fn from_dense_f32(
        name: impl Into<String>,
        version: Exlr8Version,
        weights: &[f32],
        out_features: usize,
        in_features: usize,
        group_size: usize,
        codebook: Option<Vec<f32>>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, Exlr8Error> {
        let name = name.into();
        let cb = codebook.unwrap_or_else(|| default_codebook(version));
        let (packed, scales) =
            exlr8_quantize_cpu(version, weights, out_features, in_features, group_size, &cb)
                .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        if let Some(ref b) = bias {
            if b.len() != out_features {
                return Err(Exlr8Error::InvalidShape {
                    tensor: format!("{name}.bias"),
                    expected: vec![out_features],
                    actual: vec![b.len()],
                });
            }
            if b.iter().any(|v| !v.is_finite()) {
                return Err(Exlr8Error::NonFinitePayload {
                    tensor: format!("{name}.bias"),
                });
            }
        }
        Ok(Self {
            name,
            version,
            out_features,
            in_features,
            group_size,
            packed,
            scales,
            codebook: cb,
            bias,
        })
    }
}

/// Serialize one or more EXLR8 v2/v4 layers into a self-validating SafeTensors
/// byte buffer with per-layer SHA-256 checksums in `__metadata__`.
pub fn serialize_exlr8_safetensors(
    version: Exlr8Version,
    layers: &[Exlr8LayerPayload],
) -> Result<Vec<u8>, Exlr8Error> {
    if layers.is_empty() {
        return Err(Exlr8Error::InvalidHeader(
            "cannot serialize an EXLR8 SafeTensors file with zero layers".to_string(),
        ));
    }

    struct OwnedTensor {
        name: String,
        dtype: StDtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    let mut manifest = BTreeMap::<String, Exlr8LayerMeta>::new();
    let mut owned = Vec::<OwnedTensor>::with_capacity(layers.len() * 4);

    for layer in layers {
        if layer.version != version {
            return Err(Exlr8Error::UnsupportedVersion(format!(
                "layer {:?} has version {} but file version is {}",
                layer.name,
                layer.version.as_u8(),
                version.as_u8()
            )));
        }
        let words_per_row = version
            .expected_words_per_row(layer.in_features)
            .map_err(|e| Exlr8Error::Runtime(e.to_string()))?;
        if layer.group_size == 0
            || !layer.group_size.is_multiple_of(EXLR8_TILE_SIZE)
            || !layer.in_features.is_multiple_of(layer.group_size)
        {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{}.scales", layer.name),
                expected: vec![layer.out_features, EXLR8_TILE_SIZE],
                actual: vec![layer.out_features, layer.group_size],
            });
        }
        let groups_per_row = layer.in_features / layer.group_size;
        if layer.packed.len() != layer.out_features * words_per_row {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{}.packed", layer.name),
                expected: vec![layer.out_features, words_per_row],
                actual: vec![layer.packed.len()],
            });
        }
        if layer.scales.len() != layer.out_features * groups_per_row {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{}.scales", layer.name),
                expected: vec![layer.out_features, groups_per_row],
                actual: vec![layer.scales.len()],
            });
        }
        if layer.codebook.len() != version.codebook_len() {
            return Err(Exlr8Error::InvalidShape {
                tensor: format!("{}.codebook", layer.name),
                expected: vec![version.codebook_len()],
                actual: vec![layer.codebook.len()],
            });
        }
        if layer.scales.iter().any(|v| !v.is_finite()) {
            return Err(Exlr8Error::NonFinitePayload {
                tensor: format!("{}.scales", layer.name),
            });
        }
        if layer.codebook.iter().any(|v| !v.is_finite()) {
            return Err(Exlr8Error::NonFinitePayload {
                tensor: format!("{}.codebook", layer.name),
            });
        }

        let packed_bytes: Vec<u8> = layer.packed.iter().flat_map(|w| w.to_le_bytes()).collect();
        let scales_bytes: Vec<u8> = layer.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let cb_bytes: Vec<u8> = layer
            .codebook
            .iter()
            .flat_map(|c| c.to_le_bytes())
            .collect();
        let bias_bytes = match layer.bias.as_ref() {
            Some(b) => {
                if b.len() != layer.out_features {
                    return Err(Exlr8Error::InvalidShape {
                        tensor: format!("{}.bias", layer.name),
                        expected: vec![layer.out_features],
                        actual: vec![b.len()],
                    });
                }
                if b.iter().any(|v| !v.is_finite()) {
                    return Err(Exlr8Error::NonFinitePayload {
                        tensor: format!("{}.bias", layer.name),
                    });
                }
                Some(b.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
            }
            None => None,
        };

        let sha256 = exlr8_payload_sha256(
            version,
            layer.out_features,
            layer.in_features,
            layer.group_size,
            &packed_bytes,
            &scales_bytes,
            &cb_bytes,
            bias_bytes.as_deref(),
        );
        manifest.insert(
            layer.name.clone(),
            Exlr8LayerMeta {
                version: version.as_u8(),
                out_features: layer.out_features,
                in_features: layer.in_features,
                group_size: layer.group_size,
                has_bias: bias_bytes.is_some(),
                sha256,
            },
        );

        owned.push(OwnedTensor {
            name: format!("{}.packed", layer.name),
            dtype: StDtype::U32,
            shape: vec![layer.out_features, words_per_row],
            bytes: packed_bytes,
        });
        owned.push(OwnedTensor {
            name: format!("{}.scales", layer.name),
            dtype: StDtype::F32,
            shape: vec![layer.out_features, groups_per_row],
            bytes: scales_bytes,
        });
        owned.push(OwnedTensor {
            name: format!("{}.codebook", layer.name),
            dtype: StDtype::F32,
            shape: vec![version.codebook_len()],
            bytes: cb_bytes,
        });
        if let Some(bb) = bias_bytes {
            owned.push(OwnedTensor {
                name: format!("{}.bias", layer.name),
                dtype: StDtype::F32,
                shape: vec![layer.out_features],
                bytes: bb,
            });
        }
    }

    let manifest_json = serde_json::to_string(&manifest)
        .map_err(|e| Exlr8Error::InvalidHeader(format!("failed to serialize manifest: {e}")))?;
    let mut metadata = HashMap::new();
    metadata.insert(
        EXLR8_META_FORMAT_KEY.to_string(),
        EXLR8_META_FORMAT_VALUE.to_string(),
    );
    metadata.insert(
        EXLR8_META_VERSION_KEY.to_string(),
        version.as_u8().to_string(),
    );
    metadata.insert(EXLR8_META_MANIFEST_KEY.to_string(), manifest_json);

    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|t| {
            let tv = TensorView::new(t.dtype, t.shape.clone(), &t.bytes)
                .map_err(|e| Exlr8Error::SafeTensors(e.to_string()))?;
            Ok((t.name.as_str(), tv))
        })
        .collect::<Result<_, Exlr8Error>>()?;

    serialize(views, Some(metadata)).map_err(|e| Exlr8Error::SafeTensors(e.to_string()))
}

/// Write an EXLR8 v2/v4 SafeTensors file to `path`.
pub fn write_exlr8_safetensors(
    path: impl AsRef<Path>,
    version: Exlr8Version,
    layers: &[Exlr8LayerPayload],
) -> Result<(), Exlr8Error> {
    let bytes = serialize_exlr8_safetensors(version, layers)?;
    std::fs::write(path, bytes)?;
    Ok(())
}
