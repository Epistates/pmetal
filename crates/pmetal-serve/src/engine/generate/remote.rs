//! A remote prefill is usable only after the worker confirms the entire prefix.
//! Keep wire validation separate from MLX work on the model thread.

use super::{Array, KVCache, KVCacheConfig};
use pmetal_distributed::{
    DisaggregatedDecodeClient, KvDtype, KvLayerChunk, KvLayout, KvStreamHeader, KvStreamMessage,
    KvWireCodec, PrefillJobRequest,
};

/// Hard ceiling on cumulative buffered wire bytes per disaggregated KV transfer.
pub(super) const DEFAULT_MAX_INFLIGHT_KV_BYTES: usize = 2 * 1024 * 1024 * 1024;

pub(super) struct Transfer {
    codec: KvWireCodec,
    tokens: usize,
    buffered_bytes: usize,
    max_bytes: usize,
    chunks: Vec<KvLayerChunk>,
}

/// Upper bound on wire bytes for a standard KV transfer of `tokens` tokens
/// matching `config` and `codec`.
pub(super) fn max_transfer_bytes(
    config: &KVCacheConfig,
    tokens: usize,
    codec: KvWireCodec,
) -> Option<usize> {
    let mut total = 0usize;
    for i in 0..config.num_layers {
        let (heads, key, value) = config.layer_shape(i);
        if heads == 0 {
            continue;
        }
        let elems = tokens
            .checked_mul(heads)?
            .checked_mul(key.checked_add(value)?)?;
        let layer_max = match codec {
            // Raw F32 is 4 bytes/elem; worker may negotiate SymmetricInt8 (up to 5 bytes/elem at group_size=1).
            KvWireCodec::Raw => elems.checked_mul(5)?,
            KvWireCodec::SymmetricInt8 { group_size } if group_size > 0 => {
                elems.checked_add(elems.div_ceil(group_size as usize).checked_mul(4)?)?
            }
            _ => elems.checked_mul(4)?,
        };
        total = total.checked_add(layer_max)?;
    }
    Some(total)
}

fn prepare_transfer(
    header: &KvStreamHeader,
    req: &PrefillJobRequest,
    max_layers: usize,
    max_bytes: usize,
) -> Result<(Transfer, usize), String> {
    validate_header(header, req, max_layers)?;
    let expected = header.num_layers as usize;
    Ok((
        Transfer {
            codec: header.codec,
            tokens: req.token_ids.len(),
            buffered_bytes: 0,
            max_bytes,
            chunks: Vec::with_capacity(expected),
        },
        expected,
    ))
}

pub(super) async fn receive(
    addr: std::net::SocketAddr,
    req: &PrefillJobRequest,
    max_layers: usize,
    max_bytes: usize,
) -> Result<Transfer, String> {
    let mut stream = DisaggregatedDecodeClient::request_prefill(addr, req)
        .await
        .map_err(|e| format!("disaggregated prefill connect failed ({addr}): {e}"))?;
    let (mut transfer, expected) = prepare_transfer(&stream.header, req, max_layers, max_bytes)?;
    loop {
        let message = stream
            .next_message()
            .await
            .map_err(|e| format!("disaggregated prefill stream error: {e}"))?;
        if transfer.accept(message, expected)? {
            return Ok(transfer);
        }
    }
}

fn validate_header(
    header: &KvStreamHeader,
    req: &PrefillJobRequest,
    max_layers: usize,
) -> Result<(), String> {
    if header.request_id != req.request_id
        || header.model_id != req.model_id
        || header.start_pos != req.start_pos
    {
        return Err("disaggregated prefill response does not match request".into());
    }
    // Validate layer count against local model geometry before allocating any buffer.
    let valid_layers = usize::try_from(header.num_layers)
        .ok()
        .is_some_and(|n| n > 0 && n <= max_layers);
    if !valid_layers {
        return Err(format!(
            "disaggregated prefill num_layers {} outside valid range 1..={max_layers}",
            header.num_layers
        ));
    }
    // The worker may negotiate its default codec when Raw was requested.
    if header.layout != KvLayout::StandardKv
        || header.dtype != KvDtype::F32
        || (req.preferred_codec != KvWireCodec::Raw && header.codec != req.preferred_codec)
    {
        return Err("incompatible disaggregated prefill format".into());
    }
    Ok(())
}

impl Transfer {
    fn chunk_bytes(chunk: &KvLayerChunk) -> Option<usize> {
        let k_scales = chunk
            .k_scales
            .len()
            .checked_mul(std::mem::size_of::<f32>())?;
        let v_scales = chunk
            .v_scales
            .len()
            .checked_mul(std::mem::size_of::<f32>())?;
        chunk
            .keys
            .len()
            .checked_add(chunk.values.len())?
            .checked_add(k_scales)?
            .checked_add(v_scales)
    }

    fn accept(
        &mut self,
        message: Option<KvStreamMessage>,
        expected: usize,
    ) -> Result<bool, String> {
        match message {
            Some(KvStreamMessage::KvLayer(chunk)) => {
                if self.chunks.len() >= expected || chunk.num_tokens as usize != self.tokens {
                    return Err("unexpected layer or token count in remote prefill".into());
                }
                let bytes = Self::chunk_bytes(&chunk)
                    .ok_or_else(|| "remote prefill chunk size overflow".to_string())?;
                let next_total = self
                    .buffered_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| "remote prefill buffered byte overflow".to_string())?;
                if next_total > self.max_bytes {
                    return Err(format!(
                        "disaggregated prefill buffered bytes {next_total} exceed budget {}",
                        self.max_bytes
                    ));
                }
                self.buffered_bytes = next_total;
                self.chunks.push(chunk);
                Ok(false)
            }
            Some(KvStreamMessage::Done(done)) => {
                if expected == 0
                    || self.chunks.len() != expected
                    || done.total_tokens as usize != self.tokens
                {
                    return Err("incomplete disaggregated prefill".into());
                }
                Ok(true)
            }
            Some(KvStreamMessage::Error(e)) => Err(format!(
                "disaggregated prefill worker error ({}): {}",
                e.code, e.message
            )),
            None => Err("disaggregated prefill closed before Done".into()),
            _ => Err("unexpected state in standard KV prefill".into()),
        }
    }

    fn validate(&self, config: &KVCacheConfig) -> Result<(), String> {
        if self.tokens == 0 || self.tokens > config.max_seq_len || self.tokens > i32::MAX as usize {
            return Err("invalid remote prefill length".into());
        }
        let mut seen = vec![false; config.num_layers];
        for chunk in &self.chunks {
            let i = chunk.layer_idx as usize;
            if i >= seen.len() || std::mem::replace(&mut seen[i], true) {
                return Err(format!("unexpected or duplicate remote KV layer {i}"));
            }
            let (heads, key, value) = config.layer_shape(i);
            if heads == 0
                || heads != chunk.n_kv_heads as usize
                || key != chunk.head_dim as usize
                || self.tokens != chunk.num_tokens as usize
                || key == 0
                || value == 0
                || heads.max(key).max(value) > i32::MAX as usize
            {
                return Err(format!("incompatible geometry for remote KV layer {i}"));
            }
            for (width, data, scales) in [
                (key, &chunk.keys, &chunk.k_scales),
                (value, &chunk.values, &chunk.v_scales),
            ] {
                let n = self
                    .tokens
                    .checked_mul(heads)
                    .and_then(|n| n.checked_mul(width))
                    .ok_or("remote KV shape overflow")?;
                let valid = match self.codec {
                    KvWireCodec::Raw => n.checked_mul(4) == Some(data.len()) && scales.is_empty(),
                    KvWireCodec::SymmetricInt8 { group_size } if group_size > 0 => {
                        data.len() == n
                            && scales.len() == n.div_ceil(group_size as usize)
                            && scales.iter().all(|s| s.is_finite() && *s > 0.0)
                    }
                    _ => false,
                };
                if !valid {
                    return Err(format!("invalid payload for remote KV layer {i}"));
                }
            }
        }
        // Shared-KV consumers do not own a cache entry.
        if seen
            .iter()
            .enumerate()
            .any(|(i, present)| !present && config.layer_shape(i).0 != 0)
        {
            return Err("missing remote KV layer".into());
        }
        Ok(())
    }

    pub(super) fn install(
        self,
        cache: &mut KVCache,
        cancelled: impl Fn() -> bool,
    ) -> Result<(), String> {
        self.validate(cache.config())?;
        let dtype = cache.config().dtype.as_i32();
        // Release each frame after insertion. Reuse one f32 scratch buffer
        // across keys, values and layers, including asymmetric value widths.
        let mut floats = Vec::new();
        for chunk in self.chunks {
            if cancelled() {
                return Err("remote prefill cancelled".into());
            }
            let i = chunk.layer_idx as usize;
            let (heads, key, value) = cache.config().layer_shape(i);
            let mut tensor =
                |bytes: &[u8], scales: &[f32], width: usize| -> Result<Array, String> {
                    floats.clear();
                    match self.codec {
                        KvWireCodec::Raw => floats.extend(
                            bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .copied()
                                .map(f32::from_le_bytes),
                        ),
                        KvWireCodec::SymmetricInt8 { group_size } => {
                            floats.resize(bytes.len(), 0.0);
                            pmetal_distributed::disaggregated::dequantize_symmetric_i8_into(
                                bytes,
                                scales,
                                group_size as usize,
                                &mut floats,
                            )
                            .map_err(|e| e.to_string())?;
                        }
                        _ => return Err("unsupported remote KV codec".into()),
                    }
                    let shape = [1, heads as i32, self.tokens as i32, width as i32];
                    Ok(Array::from_f32_slice(&floats, &shape).as_dtype(dtype))
                };
            let k = tensor(&chunk.keys, &chunk.k_scales, key)?;
            let v = tensor(&chunk.values, &chunk.v_scales, value)?;
            cache
                .update_and_fetch(i, &k, &v)
                .map_err(|e| format!("seed remote KV layer {i}: {e}"))?;
        }
        cache.eval();
        pmetal_runtime::check_unobserved_error()
            .map_err(|e| format!("remote KV evaluation: {e}"))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_distributed::KvStreamDone;

    fn raw() -> Transfer {
        Transfer {
            codec: KvWireCodec::Raw,
            tokens: 2,
            buffered_bytes: 0,
            max_bytes: usize::MAX,
            chunks: vec![KvLayerChunk {
                layer_idx: 0,
                num_tokens: 2,
                n_kv_heads: 1,
                head_dim: 2,
                keys: [1f32, 2., 3., 4.]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
                values: [5f32, 6., 7., 8.]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
                k_scales: vec![],
                v_scales: vec![],
            }],
        }
    }

    fn int8() -> Transfer {
        let mut t = raw();
        t.codec = KvWireCodec::SymmetricInt8 { group_size: 3 };
        let layer = &mut t.chunks[0];
        layer.keys = vec![1, 2, 3, 4];
        layer.values = vec![255, 2];
        layer.k_scales = vec![0.5, 2.];
        layer.v_scales = vec![3.];
        t
    }

    #[test]
    fn response_identity_and_format_must_match() {
        let req = PrefillJobRequest {
            request_id: "1".into(),
            model_id: "model".into(),
            token_ids: vec![3, 4],
            start_pos: 0,
            preferred_codec: KvWireCodec::Raw,
            sparse_warmup: None,
        };
        let header = KvStreamHeader {
            request_id: req.request_id.clone(),
            model_id: req.model_id.clone(),
            start_pos: 0,
            num_layers: 1,
            codec: int8().codec,
            layout: KvLayout::StandardKv,
            dtype: KvDtype::F32,
        };
        validate_header(&header, &req, 4).unwrap();
        for bad in [
            KvStreamHeader {
                request_id: "2".into(),
                ..header.clone()
            },
            KvStreamHeader {
                model_id: "other".into(),
                ..header.clone()
            },
            KvStreamHeader {
                start_pos: 1,
                ..header.clone()
            },
            KvStreamHeader {
                num_layers: 0,
                ..header.clone()
            },
            KvStreamHeader {
                num_layers: 5,
                ..header.clone()
            },
            KvStreamHeader {
                num_layers: u32::MAX,
                ..header.clone()
            },
            KvStreamHeader {
                layout: KvLayout::MlaLatent,
                ..header.clone()
            },
            KvStreamHeader {
                dtype: KvDtype::F16,
                ..header.clone()
            },
        ] {
            assert!(validate_header(&bad, &req, 4).is_err());
        }
        assert!(
            prepare_transfer(
                &KvStreamHeader {
                    num_layers: u32::MAX,
                    ..header
                },
                &req,
                4,
                1024,
            )
            .is_err()
        );
    }

    #[test]
    fn reject_oversized_aggregate_chunks_before_buffering() {
        let mut chunk = raw().chunks.pop().unwrap();
        // 16 + 16 = 32 bytes per chunk; budget allows exactly one chunk.
        let mut t = Transfer {
            codec: KvWireCodec::Raw,
            tokens: 2,
            buffered_bytes: 0,
            max_bytes: 32,
            chunks: Vec::new(),
        };
        assert!(
            !t.accept(Some(KvStreamMessage::KvLayer(chunk.clone())), 2)
                .unwrap()
        );
        assert_eq!(t.chunks.len(), 1);
        assert_eq!(t.buffered_bytes, 32);

        chunk.layer_idx = 1;
        let err = t
            .accept(Some(KvStreamMessage::KvLayer(chunk)), 2)
            .unwrap_err();
        assert!(err.contains("exceed budget"), "unexpected error: {err}");
        assert_eq!(t.chunks.len(), 1);
        assert_eq!(t.buffered_bytes, 32);
    }

    #[test]
    fn require_explicit_complete_handoff() {
        let mut t = raw();
        let done = |total_tokens| {
            Some(KvStreamMessage::Done(KvStreamDone {
                total_tokens,
                prefill_duration_us: 0,
            }))
        };
        assert!(t.accept(None, 1).is_err());
        assert!(t.accept(done(2), 2).is_err());
        assert!(t.accept(done(1), 1).is_err());
        assert!(
            t.accept(Some(KvStreamMessage::KvLayer(t.chunks[0].clone())), 1)
                .is_err()
        );
        assert!(t.accept(done(2), 1).unwrap());
    }

    #[test]
    fn reject_wrong_shapes_and_incomplete_payloads_before_install() {
        let config = KVCacheConfig::new(2, 16, 1, 2);
        let mut t = raw();
        assert!(t.validate(&config).is_err());
        t.chunks.push(t.chunks[0].clone());
        assert!(t.validate(&config).is_err());
        t.chunks[1].layer_idx = 1;
        t.validate(&config).unwrap();
        t.chunks[1].n_kv_heads = 2;
        assert!(t.validate(&config).is_err());
        t.chunks[1].n_kv_heads = 1;
        t.chunks[1].values.pop();
        let mut cache = KVCache::new(config);
        assert!(t.install(&mut cache, || false).is_err());
        assert_eq!(cache.seq_len(), 0);

        let config = KVCacheConfig::new(1, 16, 1, 2).with_layer_shapes(|_| (1, 2, 1));
        for scales in [vec![1.], vec![1., f32::NAN], vec![0., 1.]] {
            let mut t = int8();
            t.chunks[0].k_scales = scales;
            assert!(t.validate(&config).is_err());
        }
    }

    #[test]
    fn round_trip_raw_and_grouped_int8_into_mlx() {
        let mut cache = KVCache::new(KVCacheConfig::new(1, 16, 1, 2));
        raw().install(&mut cache, || false).unwrap();
        let (k, v) = cache.get(0).unwrap();
        assert_eq!(k.as_slice::<f32>(), &[1., 2., 3., 4.]);
        assert_eq!(v.as_slice::<f32>(), &[5., 6., 7., 8.]);

        let mut cache =
            KVCache::new(KVCacheConfig::new(1, 16, 1, 2).with_layer_shapes(|_| (1, 2, 1)));
        int8().install(&mut cache, || false).unwrap();
        let (k, v) = cache.get(0).unwrap();
        assert_eq!(k.as_slice::<f32>(), &[0.5, 1., 1.5, 8.]);
        assert_eq!(v.as_slice::<f32>(), &[-3., 6.]);
    }
}
