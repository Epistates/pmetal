//! Continuous decode for independent, uneven prompts. Only the fixed-size
//! recurrence, embeddings and output head need a shared batch dimension.
//! Attention rows retain their own offsets, KV storage and quantization.

use super::*;
use pmetal_cache::kv_cache::BatchKVCache;

fn gather(
    states: &[MambaCache],
    rows: &[usize],
    layer: usize,
    field: fn(&MambaCacheEntry) -> Option<&Array>,
) -> Result<Array, Exception> {
    let parts = rows
        .iter()
        .map(|&row| {
            states[row]
                .get(layer)
                .and_then(field)
                .filter(|a| a.dim(0) == 1)
                .ok_or_else(|| {
                    Exception::custom(format!(
                        "missing prefilled GDN state at row {row}, layer {layer}"
                    ))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ops::concatenate_axis(&parts, 0))
}

impl Qwen3NextForCausalLM {
    /// Decode one token per active row. A looped decoder has a distinct
    /// logical layer schedule and must use the serial path.
    pub fn decode_batch(
        &mut self,
        input: &Array,
        rows: &[usize],
        caches: &mut BatchKVCache,
        states: &mut [MambaCache],
    ) -> Result<Array, Exception> {
        if self.model.ace_loop.is_some()
            || rows.is_empty()
            || input.shape() != [rows.len() as i32, 1]
        {
            return Err(Exception::custom(
                "expected one token per active non-looped Qwen3Next row",
            ));
        }
        for (i, &row) in rows.iter().enumerate() {
            if row >= caches.batch_size() || row >= states.len() || rows[..i].contains(&row) {
                return Err(Exception::custom("duplicate or invalid hybrid batch row"));
            }
        }
        let mut hidden = Module::forward(&mut self.model.embed_tokens, input)?;
        for (index, layer) in self.model.layers.iter_mut().enumerate() {
            if layer.is_linear {
                let mut entry = MambaCacheEntry {
                    conv_state: Some(gather(states, rows, index, |e| e.conv_state.as_ref())?),
                    ssm_state: Some(gather(states, rows, index, |e| e.ssm_state.as_ref())?),
                };
                hidden = layer.forward(&hidden, None, None, None, Some(&mut entry))?;
                for (i, &row) in rows.iter().enumerate() {
                    let i = i as i32;
                    let select = |x: &Array| slice_axis(x, 0, i, i + 1);
                    let dest = states[row]
                        .get_mut(index)
                        .ok_or_else(|| Exception::custom("missing recurrent layer"))?;
                    dest.conv_state = entry.conv_state.as_ref().map(select);
                    dest.ssm_state = entry.ssm_state.as_ref().map(select);
                }
            } else {
                let mut parts = Vec::with_capacity(rows.len());
                for (i, &row) in rows.iter().enumerate() {
                    let i = i as i32;
                    let cache = caches
                        .get_mut(row)
                        .ok_or_else(|| Exception::custom("missing KV row"))?;
                    parts.push(layer.forward(
                        &slice_axis(&hidden, 0, i, i + 1),
                        None,
                        Some((cache, index)),
                        None,
                        None,
                    )?);
                }
                hidden = ops::concatenate_axis(&parts.iter().collect::<Vec<_>>(), 0);
            }
        }
        self.lm_head_forward(&self.model.norm.forward(&hidden))
    }
}
