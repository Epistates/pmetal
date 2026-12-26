//! Inference-only residency for standard decoder stacks. A streamed layer is
//! a shape-checked template. Only its short-lived clone ever owns file data.
use crate::decoder_layer::DecoderLayer;
use crate::layer_stream::{LayerManifest, SafetensorsLayerStreamer, extract_layer_index};
use crate::loader::{LoadPolicy, QuantConfig};
use pmetal_cache::{kv_cache::KVCache, speculative::SpecCapture};
use pmetal_runtime::compat::{
    Array, Dtype, Exception, LinearQuant, ModuleParameters, ModuleParametersExt, VisitLinears,
};
use std::{collections::HashMap, path::Path, sync::Arc};

#[derive(Clone)]
pub(crate) struct DenseStream {
    pub reader: Arc<SafetensorsLayerStreamer>,
    resident: usize,
    prefixes: Vec<String>,
}

impl std::fmt::Debug for DenseStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseStream")
            .field("resident", &self.resident)
            .field("stats", &self.reader.stats())
            .finish()
    }
}

impl DenseStream {
    pub fn prepare<L: ModuleParametersExt + VisitLinears>(
        dir: &Path,
        reader: SafetensorsLayerStreamer,
        layers: &mut [L],
        resident: usize,
        policy: &LoadPolicy,
    ) -> Result<Self, Exception> {
        let reader = Arc::new(reader);
        if resident >= layers.len() || reader.num_layers() != layers.len() {
            return Err(Exception::custom(format!(
                "expected {} decoder layers, found {}, requested {resident} resident layers (must leave at least one streamed)",
                layers.len(),
                reader.num_layers()
            )));
        }
        let quant = QuantConfig::read(dir).map_err(|e| Exception::custom(e.to_string()))?;
        let mut prefixes = Vec::new();
        for (i, (layer, manifest)) in layers.iter_mut().zip(reader.layers()).enumerate() {
            if manifest.layer_idx != i {
                return Err(Exception::custom(format!("missing decoder layer {i}")));
            }
            if i >= resident {
                prefixes.push(prepare_template(layer, manifest, quant.as_ref(), policy)?);
            }
        }
        Ok(Self {
            reader,
            resident,
            prefixes,
        })
    }
    pub fn keep(&self, key: &str) -> bool {
        extract_layer_index(key).is_none_or(|i| i < self.resident)
    }
}

fn prepare_template<L: ModuleParametersExt + VisitLinears>(
    layer: &mut L,
    manifest: &LayerManifest,
    quant: Option<&QuantConfig>,
    policy: &LoadPolicy,
) -> Result<String, Exception> {
    let i = manifest.layer_idx;
    let prefix = [
        format!("model.layers.{i}."),
        format!("layers.{i}."),
        format!("language_model.model.layers.{i}."),
        format!("model.language_model.layers.{i}."),
        format!("vision_tower.layers.{i}."),
        format!("model.vision_tower.layers.{i}."),
    ]
    .into_iter()
    .find(|p| manifest.tensors.iter().all(|t| t.name.starts_with(p)))
    .ok_or_else(|| {
        Exception::custom(format!(
            "unsupported or mixed namespace for decoder layer {i}"
        ))
    })?;
    let mut tensors: HashMap<_, _> = manifest
        .tensors
        .iter()
        .map(|t| (&t.name[prefix.len()..], t))
        .collect();
    let float = |t| matches!(t, Dtype::Float16 | Dtype::Float32 | Dtype::Bfloat16);
    let mut packed = HashMap::new();
    let placeholder = Array::zeros_f32(&[1, 1]);
    for (key, param) in layer.flatten_params_mut() {
        let t = tensors
            .remove(key.as_str())
            .ok_or_else(|| Exception::custom(format!("missing {prefix}{key}")))?;
        let invalid = || {
            Exception::custom(format!(
                "invalid geometry or dtype for {} ({:?} {:?}, expected logical shape {:?})",
                t.name,
                t.dtype,
                t.shape,
                param.shape()
            ))
        };
        if t.dtype == Dtype::Uint32 {
            let module = key.strip_suffix(".weight").ok_or_else(invalid)?;
            let [rows, cols] = *param.shape() else {
                return Err(invalid());
            };
            let scale = tensors
                .remove(format!("{module}.scales").as_str())
                .ok_or_else(invalid)?;
            let bias = tensors.remove(format!("{module}.biases").as_str());
            let q = quant
                .and_then(|q| q.params_for(&t.name))
                .ok_or_else(invalid)?
                .for_tensors(&t.name, bias.is_some())
                .map_err(|e| Exception::custom(e.to_string()))?;
            let bits = cols as i64 * q.bits as i64;
            let supported = match q.mode {
                pmetal_runtime::QuantizedMode::Affine => {
                    matches!(q.bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(q.group_size, 32 | 64 | 128)
                }
                mode => q == pmetal_runtime::QuantParams::defaults_for(mode),
            };
            if !supported
                || cols % q.group_size != 0
                || bits % 32 != 0
                || t.shape != [rows, (bits / 32) as i32]
                || scale.shape != [rows, cols / q.group_size]
            {
                return Err(invalid());
            }
            let dtype = if q.mode == pmetal_runtime::QuantizedMode::Affine {
                if !float(scale.dtype)
                    || !bias.is_some_and(|b| b.shape == scale.shape && b.dtype == scale.dtype)
                {
                    return Err(invalid());
                }
                scale.dtype
            } else {
                if scale.dtype != Dtype::Uint8 || bias.is_some() {
                    return Err(invalid());
                }
                manifest
                    .tensors
                    .iter()
                    .find(|v| v.name.ends_with("input_layernorm.weight"))
                    .map_or(Dtype::Bfloat16, |v| v.dtype)
            };
            packed.insert(
                module.to_owned(),
                LinearQuant {
                    scales: placeholder.clone(),
                    biases: bias.map(|_| placeholder.clone()),
                    params: q,
                    dtype,
                    tensor_scale: None,
                    codebook: None,
                },
            );
        } else if !float(t.dtype) || t.shape != param.shape() {
            return Err(invalid());
        }
        // Activation precision may depend on the first norm even when
        // the resident prefix is empty.
        *param = placeholder.as_dtype(t.dtype.as_i32());
    }
    layer.visit_linears_mut("", &mut |name, linear| linear.quant = packed.remove(name));
    let unused = policy.unconsumed(tensors.values().map(|v| &v.name));
    if !packed.is_empty() || !unused.is_empty() {
        return Err(Exception::custom(format!(
            "unassigned decoder layer {i} tensors {unused:?}, packed modules {:?}",
            packed.keys()
        )));
    }
    Ok(prefix)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run<L>(
    stream: Option<&DenseStream>,
    layers: &mut [L],
    mut h: Array,
    mask: Option<&Array>,
    mut cache: Option<&mut KVCache>,
    positions: Option<&Array>,
    grad: bool,
    mut capture: Option<&mut SpecCapture>,
    deepstack: Option<(&Array, &[Array])>,
) -> Result<Array, Exception>
where
    L: DecoderLayer + ModuleParameters + ModuleParametersExt + Clone + Send + 'static,
{
    use crate::common::decoder::{apply_deepstack_if_present, run_decoder_layers_with_deepstack};
    let Some(stream) = stream else {
        return run_decoder_layers_with_deepstack(
            layers, h, mask, cache, positions, grad, capture, deepstack,
        );
    };
    if grad {
        return Err(Exception::custom(
            "streaming requires an unmodified inference decoder",
        ));
    }
    let (resident, tail) = stream.begin(layers)?;
    h = run_decoder_layers_with_deepstack(
        resident,
        h,
        mask,
        cache.as_deref_mut(),
        positions,
        false,
        capture.as_deref_mut(),
        deepstack,
    )?;
    tail.run(h, cache, capture, |layer, i, h, cache| {
        let h = layer.forward_with_cache(h, mask, cache.map(|c| (c, i)), positions)?;
        Ok(apply_deepstack_if_present(h, i, deepstack))
    })
}

pub(crate) struct StreamTail<'a, L> {
    stream: &'a DenseStream,
    templates: &'a [L],
    next: Option<crate::layer_stream::PrefetchedLayer>,
}

impl DenseStream {
    /// Schedule the first disk read before executing the resident prefix.
    pub(crate) fn begin<'a, L>(
        &'a self,
        layers: &'a mut [L],
    ) -> Result<(&'a mut [L], StreamTail<'a, L>), Exception> {
        if self.reader.num_layers() != layers.len() {
            return Err(Exception::custom("streamed decoder layer count changed"));
        }
        let (resident, templates) = layers.split_at_mut(self.resident);
        Ok((resident, self.prefetch(templates)?))
    }

    pub(crate) fn prefetch<'a, L>(
        &'a self,
        templates: &'a [L],
    ) -> Result<StreamTail<'a, L>, Exception> {
        if self.reader.num_layers() != self.resident + templates.len() {
            return Err(Exception::custom("streamed layer count changed"));
        }
        Ok(StreamTail {
            stream: self,
            templates,
            next: Some(self.reader.prefetch_layer(self.resident)?),
        })
    }
}

impl<L: ModuleParametersExt + Clone> StreamTail<'_, L> {
    pub(crate) fn run(
        mut self,
        mut h: Array,
        mut cache: Option<&mut KVCache>,
        mut capture: Option<&mut SpecCapture>,
        mut forward: impl FnMut(&mut L, usize, &Array, Option<&mut KVCache>) -> Result<Array, Exception>,
    ) -> Result<Array, Exception> {
        let stream = self.stream;
        for (j, template) in self.templates.iter().enumerate() {
            let i = stream.resident + j;
            let mut data = self
                .next
                .take()
                .ok_or_else(|| Exception::custom("missing layer prefetch"))?
                .wait()?;
            if j + 1 < self.templates.len() {
                self.next = Some(stream.reader.prefetch_layer(i + 1)?);
            }
            let mut layer = template.clone();
            let prefix = &stream.prefixes[j];
            for (key, slot) in layer.flatten_params_mut() {
                *slot = data
                    .tensors
                    .remove(&format!("{prefix}{key}"))
                    .ok_or_else(|| {
                        Exception::custom(format!("missing streamed tensor {prefix}{key}"))
                    })?;
            }
            h = forward(&mut layer, i, &h, cache.as_deref_mut())?;
            // MLX is lazy. Finish both branches before releasing this slab so a
            // token's graph cannot keep the entire checkpoint alive.
            h.eval();
            if let Some(c) = cache.as_deref() {
                c.eval_layer(i)?;
            }
            if let Some(buf) = capture.as_deref_mut()
                && buf.wants_hidden_for(i)
            {
                buf.record_hidden(i, h.clone());
            }
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DynamicModel, dispatcher::DynamicModelLoadOptions};
    fn compare(dir: &Path, resident: usize, layers: usize) {
        let mut reference = DynamicModel::load_with_options(
            dir,
            DynamicModelLoadOptions {
                keep_quantized: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut streamed = DynamicModel::load_layer_streamed(dir, resident).unwrap();
        assert!(!streamed.supports_fused_batched());
        assert_eq!(reference.compute_dtype(), streamed.compute_dtype());
        assert_eq!(streamed.layer_stream_stats().unwrap().layers_read, 0);
        let ids = Array::from_i32_slice(&[3, 2, 1]).reshape(&[1, 3]);
        let plain = reference.forward(&ids, None).unwrap();
        let streamed_plain = streamed.forward(&ids, None).unwrap();
        assert!(plain.subtract(&streamed_plain).abs().max(None).item_f32() < 1e-5);
        let mut a = reference.create_cache(64);
        let mut b = streamed.create_cache(64);
        for (step, ids) in [&[1, 2, 3, 4][..], &[5], &[6], &[7, 8]]
            .into_iter()
            .enumerate()
        {
            let x = Array::from_i32_slice(ids).reshape(&[1, -1]);
            let expected = reference
                .forward_with_cache(&x, None, Some(&mut a))
                .unwrap();
            let got = streamed.forward_with_cache(&x, None, Some(&mut b)).unwrap();
            assert_eq!(expected.shape(), got.shape());
            let err = expected.subtract(&got).abs().max(None).item_f32();
            eprintln!("step {step}, {} logits, maximum error {err}", got.size());
            assert!(err < 1e-5);
            let stats = streamed.layer_stream_stats().unwrap();
            assert_eq!(stats.layers_read, ((step + 2) * (layers - resident)) as u64);
            assert!(stats.bytes_read > 0);
        }
    }
    #[test]
    #[serial_test::serial]
    fn dense_stream_matches_resident() {
        for arch in ["llama", "mistral", "qwen2", "qwen3"] {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path();
            let cfg = serde_json::json!({
                "model_type":arch, "hidden_size":32, "head_dim":16,
                "num_attention_heads":2, "num_key_value_heads":1,
                "num_hidden_layers":3, "intermediate_size":64, "vocab_size":80,
                "max_position_embeddings":128, "rms_norm_eps":1e-6,
                "tie_word_embeddings":false, "sliding_window":null
            })
            .to_string();
            std::fs::write(dir.join("config.json"), &cfg).unwrap();
            let model = DynamicModel::from_config(&cfg).unwrap();
            let params = model.flatten_params();
            let entries = params
                .iter()
                .map(|(k, v)| (k.as_ref(), v))
                .collect::<Vec<_>>();
            let path = dir.join("model.safetensors");
            Array::save_safetensors(path.to_str().unwrap(), &entries).unwrap();
            eprintln!("{arch}");
            compare(dir, 0, 3);
            compare(dir, 2, 3);
            if arch == "qwen3" {
                compare_fused_slots(dir, 1, 6, 1e-4);
            }
            assert!(DynamicModel::load_layer_streamed(dir, 3).is_err());
            let entries = entries
                .into_iter()
                .filter(|(k, _)| !k.ends_with("2.self_attn.q_proj.weight"))
                .collect::<Vec<_>>();
            Array::save_safetensors(path.to_str().unwrap(), &entries).unwrap();
            assert!(DynamicModel::load_layer_streamed(dir, 1).is_err());
        }
    }

    #[test]
    #[serial_test::serial]
    fn glimmer_text_stream_ignores_vision_and_preserves_precision() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let cfg = serde_json::json!({
            "model_type":"muse_glimmer", "vision_config": {"num_hidden_layers":10},
            "quantization":{"bits":4, "group_size":32},
            "text_config":{
                "model_type":"muse_glimmer_text","hidden_size":32,"vocab_size":64,
                "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
                "head_dim":8,"intermediate_size":64,"max_position_embeddings":128,
                "layer_types":["sliding_attention","full_attention"],"layer_rope_theta":[500000,0],
                "sliding_window":2,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,
                "qk_scale_factor":3.87,"output_multiplier":0.196116,"final_logit_softcapping":20.,
                "hidden_activation":"silu","tie_word_embeddings":false
            }
        })
        .to_string();
        std::fs::write(dir.join("config.json"), &cfg).unwrap();
        let model = DynamicModel::from_config(&cfg).unwrap();
        let mut weights = HashMap::new();
        for (k, v) in model.flatten_params() {
            let key = format!("language_model.{k}");
            if v.ndim() == 2 {
                let module = key.strip_suffix(".weight").unwrap();
                let (words, scales, biases) =
                    v.as_dtype(Dtype::Float16.as_i32()).quantize_weights(32, 4);
                weights.insert(format!("{module}.scales"), scales);
                weights.insert(format!("{module}.biases"), biases);
                weights.insert(key, words);
            } else {
                weights.insert(key, v.as_dtype(Dtype::Bfloat16.as_i32()));
            }
        }
        weights.insert(
            "vision_adapter.layers.9.weight".into(),
            Array::zeros_f32(&[512, 512]),
        );
        let entries: Vec<_> = weights.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Array::save_safetensors(dir.join("model.safetensors").to_str().unwrap(), &entries).unwrap();
        compare(dir, 0, 2);
        compare(dir, 1, 2);
        let (_, plan) = DynamicModel::load_with_layer_budget(dir, 1 << 20, 64, 1).unwrap();
        assert_eq!(plan.streamed_layers, 0);
        // Deliberately omit the tower payload. A decoder capacity rejection
        // must happen before opening the missing vision layers.
        use crate::architectures::glimmer_vision::GlimmerVision;
        use pmetal_data::glimmer_image::{GlimmerFrame, GlimmerMedia};
        let mut combined: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/glimmer-vision/config.json"))
                .unwrap();
        let text: serde_json::Value = serde_json::from_str(&cfg).unwrap();
        for key in ["model_type", "text_config", "quantization"] {
            combined[key] = text[key].clone();
        }
        std::fs::write(dir.join("config.json"), combined.to_string()).unwrap();
        let still =
            GlimmerMedia::image(GlimmerFrame::Pixels(image::RgbImage::new(28, 28))).unwrap();
        let error =
            GlimmerVision::load_serial_with_budget(dir, 1024, 64, &[30], &[still]).unwrap_err();
        assert!(error.to_string().contains("no layer split fits"), "{error}");
    }

    #[test]
    #[serial_test::serial]
    fn split_quantization_sidecars_are_required_before_inference() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let cfg = serde_json::json!({
            "model_type":"qwen3", "hidden_size":32, "head_dim":16,
            "num_attention_heads":2, "num_key_value_heads":1, "num_hidden_layers":2,
            "intermediate_size":64, "vocab_size":80, "max_position_embeddings":128,
            "tie_word_embeddings":true,"quantization":{"bits":4,"group_size":32}
        })
        .to_string();
        std::fs::write(dir.join("config.json"), &cfg).unwrap();
        let model = DynamicModel::from_config(&cfg).unwrap();
        let mut weights = HashMap::new();
        for (key, value) in model.flatten_params() {
            let key = key.to_string();
            if key.contains(".layers.") && value.ndim() == 2 {
                let module = key.strip_suffix(".weight").unwrap();
                let (words, scales, biases) = value.quantize_weights(32, 4);
                weights.insert(format!("{module}.scales"), scales);
                weights.insert(format!("{module}.biases"), biases);
                weights.insert(key, words);
            } else {
                weights.insert(key, value);
            }
        }
        let mut map = HashMap::new();
        for (name, main) in [("weights.safetensors", true), ("aux.safetensors", false)] {
            let entries = weights
                .iter()
                .filter(|(k, _)| k.ends_with(".weight") == main)
                .map(|(k, v)| {
                    map.insert(k.as_str(), name);
                    (k.as_str(), v)
                })
                .collect::<Vec<_>>();
            Array::save_safetensors(dir.join(name).to_str().unwrap(), &entries).unwrap();
        }
        let index = dir.join("model.safetensors.index.json");
        std::fs::write(&index, serde_json::json!({"weight_map":map}).to_string()).unwrap();
        compare(dir, 1, 2);
        assert!(
            map.remove("model.layers.1.self_attn.q_proj.scales")
                .is_some()
        );
        std::fs::write(index, serde_json::json!({"weight_map":map}).to_string()).unwrap();
        let err = DynamicModel::load_layer_streamed(dir, 1).unwrap_err();
        assert!(err.to_string().contains("q_proj"), "{err}");
    }

    #[test]
    #[serial_test::serial]
    fn budget_selects_resident_streamed_or_infeasible() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let cfg = serde_json::json!({
            "model_type":"qwen3", "hidden_size":128, "head_dim":32,
            "num_attention_heads":4, "num_key_value_heads":2, "num_hidden_layers":5,
            "intermediate_size":256, "vocab_size":80, "max_position_embeddings":512,
            "tie_word_embeddings":true
        })
        .to_string();
        std::fs::write(dir.join("config.json"), &cfg).unwrap();
        let model = DynamicModel::from_config(&cfg).unwrap();
        let params = model.flatten_params();
        let entries = params
            .iter()
            .map(|(k, v)| (k.as_ref(), v))
            .collect::<Vec<_>>();
        Array::save_safetensors(dir.join("model.safetensors").to_str().unwrap(), &entries).unwrap();
        let (mut resident, full) =
            DynamicModel::load_with_layer_budget(dir, 8 << 20, 64, 1).unwrap();
        assert_eq!(full.resident_layers, 5);
        assert!(resident.layer_stream_stats().is_none());
        let (mut partial, plan) =
            DynamicModel::load_with_layer_budget(dir, 3 << 20, 64, 1).unwrap();
        assert!((1..5).contains(&plan.resident_layers), "{plan:?}");
        assert!(plan.fits());
        let x = Array::from_i32_slice(&[1, 2, 3]).reshape(&[1, 3]);
        let a = resident.forward(&x, None).unwrap();
        let b = partial.forward(&x, None).unwrap();
        assert!(a.subtract(&b).abs().max(None).item_f32() < 1e-5);
        assert_eq!(
            partial.layer_stream_stats().unwrap().bytes_read,
            plan.ssd_bytes_per_pass
        );
        for (context, slots) in [(512, 1), (64, 8)] {
            let err =
                DynamicModel::load_with_layer_budget(dir, 3 << 20, context, slots).unwrap_err();
            assert!(err.to_string().contains("no layer split fits"), "{err}");
        }
        assert!(DynamicModel::load_with_layer_budget(dir, 3 << 20, 64, usize::MAX).is_err());
    }

    // Replay identical tokens even after an argmax mismatch. Sampling divergent
    // histories would hide the first layer/cache error under unrelated logits.
    fn compare_fused_slots(dir: &Path, resident: usize, steps: usize, tolerance: f32) {
        use pmetal_cache::kv_cache::FusedBatchKVCache;
        let mut reference = DynamicModel::load_with_options(
            dir,
            DynamicModelLoadOptions {
                keep_quantized: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut streamed = DynamicModel::load_layer_streamed(dir, resident).unwrap();
        assert!(reference.supports_fused_batched());
        let mut fused = FusedBatchKVCache::new(reference.decode_cache_config(64), 2).unwrap();
        let prompts = [&[1, 2, 3, 4][..], &[21, 13, 8, 5, 3, 2, 1]];
        let mut baseline = Vec::new();
        for (round, slots) in [[0, 1], [1, 0], [0, 1], [0, 1]].into_iter().enumerate() {
            let mut caches = prompts.map(|_| reference.create_cache(64));
            let mut ssd = prompts.map(|_| streamed.create_cache(64));
            for (i, prompt) in prompts.iter().enumerate() {
                let x = Array::from_i32_slice(prompt).reshape(&[1, -1]);
                let a = reference
                    .forward_with_cache(&x, None, Some(&mut caches[i]))
                    .unwrap();
                if round == 0 {
                    let b = streamed
                        .forward_with_cache(&x, None, Some(&mut ssd[i]))
                        .unwrap();
                    assert!(a.subtract(&b).abs().max(None).item_f32() < 1e-5);
                }
                fused.load_slot(slots[i], &caches[i]).unwrap();
            }
            let mut cursor = 0;
            let mut lengths = prompts.map(|p| p.len());
            for (step, active) in [&[0, 1][..], &[1, 0], &[1], &[0, 1], &[0], &[1, 0]]
                .into_iter()
                .cycle()
                .take(steps)
                .enumerate()
            {
                let indices = active.iter().map(|&i| slots[i]).collect::<Vec<_>>();
                let ids = active
                    .iter()
                    .map(|&i| (step + 7 + 11 * i) as i32)
                    .collect::<Vec<_>>();
                let input = Array::from_i32_slice(&ids).reshape(&[-1, 1]);
                // Last round keeps both rows live but dispatches each alone.
                let batch = if round == 3 {
                    let parts = ids
                        .iter()
                        .zip(&indices)
                        .map(|(&id, &slot)| {
                            reference
                                .forward_batched(
                                    &Array::from_i32_slice(&[id]).reshape(&[1, 1]),
                                    &[slot],
                                    &mut fused,
                                )
                                .unwrap()
                        })
                        .collect::<Vec<_>>();
                    pmetal_runtime::compat::ops::concatenate_owned_axis(&parts, 0)
                } else {
                    reference
                        .forward_batched(&input, &indices, &mut fused)
                        .unwrap()
                }
                .as_type::<f32>();
                let rows = batch.as_slice::<f32>();
                for (row, &i) in active.iter().enumerate() {
                    lengths[i] += 1;
                    assert_eq!(fused.offset(slots[i]), lengths[i]);
                    let x = Array::from_i32_slice(&[ids[row]]).reshape(&[1, 1]);
                    let a = reference
                        .forward_with_cache(&x, None, Some(&mut caches[i]))
                        .unwrap();
                    if round == 0 {
                        let b = streamed
                            .forward_with_cache(&x, None, Some(&mut ssd[i]))
                            .unwrap();
                        assert!(a.subtract(&b).abs().max(None).item_f32() < 1e-5);
                    }
                    let a = a.as_type::<f32>();
                    let expected = a.as_slice::<f32>();
                    assert_eq!(rows.len(), expected.len() * active.len());
                    let got = &rows[row * expected.len()..(row + 1) * expected.len()];
                    if round == 0 {
                        baseline.push(got.to_vec());
                    }
                    assert!(
                        round == 3 || got == baseline[cursor],
                        "slot-dependent logits round {round} step {step} request {i}"
                    );
                    cursor += 1;
                    let top = |values: &[f32]| {
                        (0..values.len())
                            .rev()
                            .max_by(|&a, &b| values[a].total_cmp(&values[b]))
                            .unwrap()
                    };
                    let (exact, fused_id) = (top(expected), top(got));
                    let gap = expected[exact] - expected[fused_id];
                    let error = expected
                        .iter()
                        .zip(got)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    eprintln!(
                        "round {round} step {step} request {i} max error {error} greedy {exact}/{fused_id} gap {gap}"
                    );
                    assert!(expected.iter().chain(got).all(|x| x.is_finite()));
                    if round == 3 {
                        assert_eq!(error, 0., "single-row fused decode diverged");
                    }
                    assert_eq!(
                        exact, fused_id,
                        "greedy change in round {round} step {step} request {i}"
                    );
                    assert!(error <= tolerance, "max error {error} exceeds {tolerance}");
                }
            }
            for slot in slots {
                fused.release(slot);
            }
        }
    }

    #[test]
    #[ignore = "requires PMETAL_DENSE_CHECKPOINT pointing at mlx-community/Qwen3-0.6B-4bit"]
    fn qwen3_fused_checkpoint_replay() {
        let dir = std::path::PathBuf::from(std::env::var_os("PMETAL_DENSE_CHECKPOINT").unwrap());
        compare_fused_slots(&dir, 10, 36, 0.0);
    }

    #[test]
    #[ignore = "requires PMETAL_DENSE_CHECKPOINT"]
    fn dense_stream_real_checkpoint() {
        let dir = std::path::PathBuf::from(std::env::var_os("PMETAL_DENSE_CHECKPOINT").unwrap());
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        let n = cfg.get("text_config").unwrap_or(&cfg)["num_hidden_layers"]
            .as_u64()
            .unwrap() as usize;
        compare(&dir, 0, n);
        compare(&dir, n / 2, n);
    }
}
