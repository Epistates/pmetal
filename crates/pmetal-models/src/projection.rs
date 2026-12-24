//! Sentence-transformers Dense modules applied after sentence pooling.
//!
//! The checkpoint stores PyTorch linear matrices in [output, input] order.
//! Activation precedes the optional residual branch, even when that branch
//! needs its own projection to match the output width.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use pmetal_runtime::compat::{Array, Dtype, Exception, Param, nn, ops};
use safetensors::tensor::{Dtype as Storage, Metadata};
use serde::Deserialize;

use crate::architectures::utils::resolve_activation;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, serde::Serialize)]
struct Config {
    in_features: i32,
    out_features: i32,
    #[serde(default = "default_bias")]
    bias: bool,
    #[serde(default = "default_activation")]
    activation_function: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    use_residual: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    module_input_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    module_output_name: Option<String>,
}

fn default_bias() -> bool {
    true
}

fn default_activation() -> Option<String> {
    Some("torch.nn.modules.activation.Tanh".into())
}

// Restrict class paths to known torch modules. Never import checkpoint code.
fn activation_name(value: Option<&str>) -> Result<String, Exception> {
    let Some(value) = value else {
        return Ok("identity".into());
    };
    let name = value
        .strip_prefix("torch.nn.modules.activation.")
        .or_else(|| value.strip_prefix("torch.nn.modules.linear."))
        .or_else(|| value.strip_prefix("torch.nn."))
        .unwrap_or(value)
        .to_ascii_lowercase();
    if matches!(
        name.as_str(),
        "identity" | "leakyrelu" | "softplus" | "logsigmoid"
    ) || resolve_activation(&name).is_some()
    {
        Ok(name)
    } else {
        Err(Exception::custom(format!(
            "unsupported Dense activation {value:?}"
        )))
    }
}

#[derive(PartialEq)]
struct Weights {
    linear: Vec<f32>,
    bias: Option<Vec<f32>>,
    residual: Option<Vec<f32>>,
}

/// A validated sentence-transformers Dense projection. Clones share immutable
/// CPU weights, so the configuration can cross inference worker boundaries.
#[derive(Clone, PartialEq)]
pub struct DenseProjection {
    config: Config,
    pub(crate) source: std::path::PathBuf,
    activation: String,
    weights: Arc<Weights>,
}

// All values are finite by construction and the weights are immutable.
impl Eq for DenseProjection {}

impl std::fmt::Debug for DenseProjection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseProjection")
            .field("input", &self.config.in_features)
            .field("output", &self.config.out_features)
            .field("activation", &self.activation)
            .field("bias", &self.weights.bias.is_some())
            .field("use_residual", &self.config.use_residual)
            .finish_non_exhaustive()
    }
}

impl DenseProjection {
    /// Read a Dense module directory (for example, `2_Dense`). Only modules
    /// operating on the sentence embedding are valid in this pipeline.
    pub fn from_dir(dir: &Path) -> Result<Self, Exception> {
        Self::read(dir).map_err(|e| Exception::custom(format!("Dense {}: {e}", dir.display())))
    }

    fn read(dir: &Path) -> Result<Self, Exception> {
        let config = File::open(dir.join("config.json"))
            .map_err(|e| Exception::custom(format!("config.json: {e}")))?;
        let config: Config = serde_json::from_reader(std::io::BufReader::new(config))
            .map_err(|e| Exception::custom(format!("config.json: {e}")))?;
        let (input, output) = (config.in_features, config.out_features);
        if input <= 0 || output <= 0 {
            return Err(Exception::custom(
                "in_features and out_features must be positive",
            ));
        }
        for key in [
            config.module_input_name.as_deref(),
            config.module_output_name.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if key != "sentence_embedding" {
                return Err(Exception::custom(format!(
                    "unexpected Dense feature key {key:?}, expected sentence_embedding"
                )));
            }
        }
        let activation = activation_name(config.activation_function.as_deref())?;
        let mut file = File::open(dir.join("model.safetensors"))
            .map_err(|e| Exception::custom(format!("model.safetensors: {e}")))?;
        let (start, metadata) = pmetal_runtime::safetensors_header::read(&mut file)
            .map_err(|e| Exception::custom(format!("model.safetensors: {e}")))?;
        let projected_residual = config.use_residual && input != output;
        for name in metadata.tensors().keys() {
            match name.as_str() {
                "linear.weight" => {}
                "linear.bias" if config.bias => {}
                "residual.weight" if projected_residual => {}
                _ => {
                    return Err(Exception::custom(format!(
                        "unexpected Dense tensor {name:?}"
                    )));
                }
            }
        }
        let matrix = [output as usize, input as usize];
        let mut tensor =
            |name: &str, shape: &[usize]| read_tensor(&mut file, start, &metadata, name, shape);
        let weights = Weights {
            linear: tensor("linear.weight", &matrix)?,
            bias: config
                .bias
                .then(|| tensor("linear.bias", &[output as usize]))
                .transpose()?,
            residual: projected_residual
                .then(|| tensor("residual.weight", &matrix))
                .transpose()?,
        };
        Ok(Self {
            config,
            source: dir
                .canonicalize()
                .map_err(|e| Exception::custom(e.to_string()))?,
            activation,
            weights: Arc::new(weights),
        })
    }

    /// Number of features expected in each pooled row.
    pub fn input_dim(&self) -> usize {
        self.config.in_features as usize
    }

    /// Number of features produced in each projected row.
    pub fn output_dim(&self) -> usize {
        self.config.out_features as usize
    }

    /// Materialize the checkpoint once on the worker that will use it.
    pub fn prepare(&self) -> Result<PreparedDenseProjection, Exception> {
        let matrix = |values: &[f32]| {
            Array::from_f32_slice(values, &[self.config.out_features, self.config.in_features])
        };
        let prepared = PreparedDenseProjection {
            config: self.config.clone(),
            source: self.source.clone(),
            activation: self.activation.clone(),
            linear: DenseParameters {
                weight: Param::new(matrix(&self.weights.linear)),
                bias: Param::new(
                    self.weights
                        .bias
                        .as_deref()
                        .map(|v| Array::from_f32_slice(v, &[self.config.out_features])),
                ),
            },
            residual: self.weights.residual.as_deref().map(|v| DenseParameters {
                weight: Param::new(matrix(v)),
                bias: Param::new(None),
            }),
        };
        pmetal_runtime::check_last_error()?;
        Ok(prepared)
    }

    /// Project a single batch. For repeated calls, reuse [Self::prepare].
    pub fn forward(&self, input: &Array) -> Result<Array, Exception> {
        self.prepare()?.forward(input)
    }
}

#[derive(Debug, Clone)]
struct DenseParameters {
    weight: Param<Array>,
    bias: Param<Option<Array>>,
}
pmetal_runtime::impl_module_params!(DenseParameters; weight, bias);

/// Worker-local Dense weights. Each call uses the current parameter arrays,
/// so gradient tracing and optimizer updates see the same graph as inference.
#[derive(Debug, Clone)]
pub struct PreparedDenseProjection {
    config: Config,
    pub(crate) source: std::path::PathBuf,
    activation: String,
    linear: DenseParameters,
    residual: Option<DenseParameters>,
}
pmetal_runtime::impl_module_params!(PreparedDenseProjection; linear, residual);

impl PreparedDenseProjection {
    /// Number of pooled columns expected.
    pub fn input_dim(&self) -> usize {
        self.config.in_features as usize
    }

    /// Number of columns after projection.
    pub fn output_dim(&self) -> usize {
        self.config.out_features as usize
    }

    fn tensors(&self) -> impl Iterator<Item = (&'static str, &Array)> {
        std::iter::once(("linear.weight", &self.linear.weight.value))
            .chain(self.linear.bias.value.as_ref().map(|x| ("linear.bias", x)))
            .chain(
                self.residual
                    .as_ref()
                    .map(|r| ("residual.weight", &r.weight.value)),
            )
    }

    fn validate(&self) -> Result<(), Exception> {
        let matrix = [self.config.out_features, self.config.in_features];
        for (name, tensor) in self.tensors() {
            let shape = if name == "linear.bias" {
                &matrix[..1]
            } else {
                &matrix[..]
            };
            if tensor.shape() != shape || !tensor.dtype().is_float() {
                return Err(Exception::custom(format!(
                    "Dense {name} expected floating {shape:?}, got {:?} {:?}",
                    tensor.dtype(),
                    tensor.shape()
                )));
            }
        }
        Ok(())
    }

    // Sentence-transformers calls import_from_string on load, even for
    // Identity. Emit the class path rather than a null or a shorthand.
    fn export_config(&self) -> Config {
        let mut config = self.config.clone();
        let class = match self.activation.as_str() {
            "identity" => "torch.nn.modules.linear.Identity",
            "gelu" | "gelu_python" => "torch.nn.modules.activation.GELU",
            "relu" => "torch.nn.modules.activation.ReLU",
            "leakyrelu" => "torch.nn.modules.activation.LeakyReLU",
            "silu" | "swish" => "torch.nn.modules.activation.SiLU",
            "tanh" => "torch.nn.modules.activation.Tanh",
            "sigmoid" => "torch.nn.modules.activation.Sigmoid",
            "logsigmoid" => "torch.nn.modules.activation.LogSigmoid",
            "softplus" => "torch.nn.modules.activation.Softplus",
            // Preserve PMetal-specific GELU variants which have no equivalent
            // torch.nn class with default constructor arguments.
            _ => return config,
        };
        config.activation_function = Some(class.into());
        config
    }

    /// Store the current parameters, including optimizer updates. Nothing is
    /// re-read from the source checkpoint.
    pub fn save(&self, dir: &Path) -> std::io::Result<()> {
        use std::io::Error;
        self.validate().map_err(Error::other)?;
        if dir.try_exists()? && dir.canonicalize()? == self.source {
            return Err(Error::other("cannot overwrite the source projection"));
        }
        let tensors: Vec<_> = self
            .tensors()
            .map(|(name, array)| (name, array.as_dtype(Dtype::Float32)))
            .collect();
        pmetal_runtime::compat::eval(tensors.iter().map(|(_, a)| a)).map_err(Error::other)?;
        for (name, array) in &tensors {
            if !array.as_slice::<f32>().iter().all(|v| v.is_finite()) {
                return Err(Error::other(format!("{name}: non-finite Dense weights")));
            }
        }
        std::fs::create_dir_all(dir)?;
        let path = dir.join("model.safetensors");
        let entries = tensors
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect::<Vec<_>>();
        Array::save_safetensors(
            path.to_str()
                .ok_or_else(|| Error::other("invalid UTF-8 projection path"))?,
            &entries,
        )
        .map_err(Error::other)?;
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&self.export_config())?,
        )
    }

    /// Project a batch of pooled floating-point rows in float32.
    /// Normalization, when requested by the pipeline, is a separate module.
    pub fn forward(&self, input: &Array) -> Result<Array, Exception> {
        self.validate()?;
        if !matches!(input.shape(), [batch, width] if *batch > 0 && *width == self.config.in_features)
            || !input.dtype().is_float()
        {
            return Err(Exception::custom(format!(
                "Dense expected a floating [batch, {}] array, got {:?} {:?}",
                self.config.in_features,
                input.dtype(),
                input.shape()
            )));
        }
        let x = input.as_dtype(Dtype::Float32);
        let matrix = |params: &DenseParameters| {
            params
                .weight
                .value
                .as_dtype(Dtype::Float32)
                .try_transpose_axes(&[1, 0])
        };
        let weight = matrix(&self.linear)?;
        let y = match &self.linear.bias.value {
            Some(bias) => Array::try_addmm(&bias.as_dtype(Dtype::Float32), &x, &weight)?,
            None => x.try_matmul(&weight)?,
        };
        let y = match self.activation.as_str() {
            "identity" => y,
            "leakyrelu" => y.try_leaky_relu(0.01)?,
            "softplus" => nn::softplus(&y),
            "logsigmoid" => nn::log_sigmoid(&y),
            name => resolve_activation(name).expect("validated Dense activation")(&y),
        };
        match &self.residual {
            Some(weights) => Ok(Array::try_addmm(&y, &x, &matrix(weights)?)?),
            None if self.config.use_residual => Ok(ops::add(&y, &x)),
            None => Ok(y),
        }
    }
}

fn read_tensor(
    file: &mut File,
    start: u64,
    metadata: &Metadata,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, Exception> {
    let info = metadata
        .info(name)
        .ok_or_else(|| Exception::custom(format!("missing Dense tensor {name}")))?;
    if info.shape != shape {
        return Err(Exception::custom(format!(
            "{name}: expected shape {shape:?}, got {:?}",
            info.shape
        )));
    }
    let bytes = match info.dtype {
        Storage::F16 | Storage::BF16 => 2,
        Storage::F32 => 4,
        other => {
            return Err(Exception::custom(format!(
                "{name}: unsupported Dense dtype {other}"
            )));
        }
    };
    // The shared header reader checked the shape product, byte ranges and
    // file length. Stream the conversion to avoid a second full weight copy.
    let count = (info.data_offsets.1 - info.data_offsets.0) / bytes;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|e| Exception::custom(format!("{name}: {e}")))?;
    let io_error = |e: std::io::Error| Exception::custom(format!("{name}: {e}"));
    file.seek(SeekFrom::Start(start + info.data_offsets.0 as u64))
        .map_err(io_error)?;
    let mut block = [0u8; 16384];
    let mut half = [0u16; 8192];
    while values.len() < count {
        let n = (count - values.len()).min(block.len() / bytes);
        let data = &mut block[..n * bytes];
        file.read_exact(data).map_err(io_error)?;
        match info.dtype {
            Storage::F32 => values.extend(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b)),
            ),
            Storage::BF16 => values.extend(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16)),
            ),
            Storage::F16 => {
                for (slot, &word) in half.iter_mut().zip(data.as_chunks::<2>().0) {
                    *slot = u16::from_le_bytes(word);
                }
                let offset = values.len();
                values.resize(offset + n, 0.0);
                pmetal_metal::neon_convert::f16_to_f32_bulk(&half[..n], &mut values[offset..]);
            }
            _ => unreachable!("validated Dense dtype"),
        }
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(Exception::custom(format!(
            "{name}: non-finite Dense weights"
        )));
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{TensorView, serialize_to_file};
    use serde_json::json;

    fn load(
        config: serde_json::Value,
        tensors: &[(&str, &[usize], &[f32])],
    ) -> Result<DenseProjection, Exception> {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        let data: Vec<Vec<u8>> = tensors
            .iter()
            .map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect())
            .collect();
        let views = tensors.iter().zip(&data).map(|(&(name, shape, _), bytes)| {
            (
                name,
                TensorView::new(Storage::F32, shape.to_vec(), bytes).unwrap(),
            )
        });
        serialize_to_file(views, None, &dir.path().join("model.safetensors")).unwrap();
        DenseProjection::from_dir(dir.path())
    }

    #[test]
    fn dense_loads_torch_class_names_and_shared_cpu_weights() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DenseProjection>();
        let tensors: &[(&str, &[usize], &[f32])] = &[
            ("linear.weight", &[1, 2], &[2., -1.]),
            ("linear.bias", &[1], &[0.5]),
        ];
        let mut cfg = json!({"in_features":2,"out_features":1});
        let default = load(cfg.clone(), tensors).unwrap();
        assert_eq!(default.activation, "tanh");
        assert_eq!((default.input_dim(), default.output_dim()), (2, 1));
        let cloned = default.clone();
        assert!(Arc::ptr_eq(&cloned.weights, &default.weights));
        cfg["activation_function"] = "torch.nn.modules.activation.Tanh".into();
        assert_eq!(
            load(cfg.clone(), tensors).unwrap().activation,
            default.activation
        );
        cfg["activation_function"] = serde_json::Value::Null;
        assert_eq!(load(cfg, tensors).unwrap().activation, "identity");
        assert_eq!(
            activation_name(Some("torch.nn.modules.linear.Identity")).unwrap(),
            "identity"
        );
    }

    #[test]
    fn dense_rejects_bad_dimensions_missing_and_unexpected_weights_and_untrusted_names() {
        let weight = [("linear.weight", &[1usize, 2][..], &[1.0f32, 2.0][..])];
        for (params, expected) in [
            (json!({"out_features":0}), "positive"),
            (json!({"in_features":3}), "shape"),
            (json!({"bias":true}), "linear.bias"),
            (json!({"use_residual":true}), "residual.weight"),
            (
                json!({"module_input_name":"token_embeddings"}),
                "token_embeddings",
            ),
            (json!({"module_output_name":"logits"}), "logits"),
            (json!({"activation_function":"custom.Tanh"}), "activation"),
        ] {
            let mut cfg = json!({"in_features":2,"out_features":1,"bias":false});
            cfg.as_object_mut()
                .unwrap()
                .extend(params.as_object().unwrap().clone());
            let err = load(cfg, &weight).unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
        }
        let cfg = json!({"in_features":2,"out_features":1,"bias":false});
        let unexpected = load(cfg.clone(), &[weight[0], ("linear.bias", &[1], &[0.])]).unwrap_err();
        assert!(unexpected.to_string().contains("unexpected"));
        let bad = load(cfg, &[("linear.weight", &[1, 2], &[1., f32::INFINITY])]).unwrap_err();
        assert!(bad.to_string().contains("non-finite"));
    }

    #[test]
    fn dense_reads_both_half_formats_across_chunk_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let len = 8193;
        let config = json!({"in_features":len,"out_features":1});
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        let data = 0x3c00u16.to_le_bytes().repeat(len);
        let bias = 0xc000u16.to_le_bytes();
        let views = [
            (
                "linear.weight",
                TensorView::new(Storage::F16, vec![1, len], &data).unwrap(),
            ),
            (
                "linear.bias",
                TensorView::new(Storage::BF16, vec![1], &bias).unwrap(),
            ),
        ];
        serialize_to_file(views, None, &dir.path().join("model.safetensors")).unwrap();
        let projection = DenseProjection::from_dir(dir.path()).unwrap();
        assert_eq!(projection.weights.linear, vec![1.; len]);
        assert_eq!(projection.weights.bias.as_deref(), Some(&[-2.][..]));
    }

    #[test]
    fn trained_bias_and_residual_round_trip() {
        use pmetal_runtime::compat::ModuleParametersExt;
        let mut head = load(
            json!({"in_features":2,"out_features":1,"bias":true,
                "activation_function":"torch.nn.ReLU","use_residual":true}),
            &[
                ("linear.weight", &[1, 2], &[1., -1.]),
                ("linear.bias", &[1], &[0.]),
                ("residual.weight", &[1, 2], &[0., 0.]),
            ],
        )
        .unwrap()
        .prepare()
        .unwrap();
        let x = Array::from_slice(&[2f32, 1.], &[1, 2]);
        let (_, gradients) =
            nn::value_and_grad(|p: &mut PreparedDenseProjection, ()| Ok(p.forward(&x)?.sum_all()))(
                &mut head,
                (),
            )
            .unwrap();
        assert_eq!(gradients["linear.bias"].as_slice::<f32>(), &[1.]);
        assert_eq!(gradients["residual.weight"].as_slice::<f32>(), &[2., 1.]);
        let mut params = head.flatten_params_mut();
        *params.remove("linear.bias").unwrap() = Array::from_slice(&[-2f32], &[1]);
        *params.remove("residual.weight").unwrap() = Array::from_slice(&[3f32, -2.], &[1, 2]);
        let dir = tempfile::tempdir().unwrap();
        head.save(dir.path()).unwrap();
        let restored = DenseProjection::from_dir(dir.path()).unwrap();
        assert_eq!(restored.forward(&x).unwrap().as_slice::<f32>(), &[4.]);
        *head.flatten_params_mut().remove("linear.weight").unwrap() =
            Array::from_slice(&[1f32], &[1]);
        assert!(head.forward(&x).is_err());
        assert!(head.save(dir.path()).is_err());
    }

    #[test]
    fn dense_applies_activation_before_both_residual_variants() {
        let projection = load(
            json!({"in_features":3,"out_features":2,"bias":true,
                "module_input_name":"sentence_embedding","module_output_name":"sentence_embedding",
                "activation_function":"torch.nn.modules.activation.ReLU","use_residual":true}),
            &[
                ("linear.weight", &[2, 3], &[1., 2., -1., 0., -1., 1.]),
                ("linear.bias", &[2], &[1., -0.5]),
                ("residual.weight", &[2, 3], &[1., 0., 0., 0., 1., 0.]),
            ],
        )
        .unwrap();
        let x =
            Array::from_f32_slice(&[1., 2., 3., -2., 0.5, 1.], &[2, 3]).as_dtype(Dtype::Bfloat16);
        let y = projection.forward(&x).unwrap();
        y.eval().unwrap();
        assert_eq!(y.shape(), &[2, 2]);
        assert_eq!(y.dtype(), Dtype::Float32);
        assert_eq!(y.as_slice::<f32>(), &[4., 2.5, -2., 0.5]);
        assert!(projection.forward(&y).is_err());
        let identity = load(
            json!({"in_features":2,"out_features":2,"bias":false,"use_residual":true,
                "activation_function":"torch.nn.ReLU"}),
            &[("linear.weight", &[2, 2], &[-1., 0., 0., -1.])],
        )
        .unwrap();
        let z = identity.forward(&y).unwrap();
        z.eval().unwrap();
        assert_eq!(z.as_slice::<f32>(), &[4., 2.5, 0., 0.5]);
    }
}
