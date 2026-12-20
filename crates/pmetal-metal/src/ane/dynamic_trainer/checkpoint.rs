#![allow(unsafe_code)]
//! Weight/optimizer persistence and flat export/import.

#[allow(unused_imports)]
use super::*;

impl DynamicAneTrainer {
    /// Load weights from flat f32 arrays (llama2.c format).
    pub fn load_weights_flat(&mut self, weights: &[f32]) {
        let d = self.config.dim;
        let h = self.config.hidden_dim;
        let nl = self.config.n_layers;
        let v = self.config.vocab_size;
        let qd = self.kernel_config.q_dim();
        let kvd = self.kernel_config.kv_dim();

        let mut offset = 0;

        self.embed_weights[..v * d].copy_from_slice(&weights[offset..offset + v * d]);
        offset += v * d;

        for lw in self.layer_weights.iter_mut().take(nl) {
            lw.rms_att.copy_from_slice(&weights[offset..offset + d]);
            offset += d;
            lw.wq.copy_from_slice(&weights[offset..offset + qd * d]);
            offset += qd * d;
            lw.wk.copy_from_slice(&weights[offset..offset + kvd * d]);
            offset += kvd * d;
            lw.wv.copy_from_slice(&weights[offset..offset + kvd * d]);
            offset += kvd * d;
            lw.wo.copy_from_slice(&weights[offset..offset + d * qd]);
            offset += d * qd;
            lw.rms_ffn.copy_from_slice(&weights[offset..offset + d]);
            offset += d;
            lw.w1.copy_from_slice(&weights[offset..offset + h * d]);
            offset += h * d;
            lw.w2.copy_from_slice(&weights[offset..offset + d * h]);
            offset += d * h;
            lw.w3.copy_from_slice(&weights[offset..offset + h * d]);
            offset += h * d;
        }

        self.rms_final.copy_from_slice(&weights[offset..offset + d]);

        // Initialize transposed weights
        self.refresh_transposed_weights();
    }

    /// Write the current weights to `path` as one safetensors file, under the
    /// names [`Self::load_weights_safetensors`] reads. f32: the updates at the
    /// learning rates this trainer uses are below bf16's precision for
    /// weights of typical size, so a bf16 file would round most of them away.
    pub fn save_safetensors(&self, path: &std::path::Path) -> Result<()> {
        let (d, h) = (self.config.dim, self.config.hidden_dim);
        let (qd, kvd) = (self.kernel_config.q_dim(), self.kernel_config.kv_dim());
        let v = self.config.vocab_size;
        let mut tensors: Vec<(String, &[f32], Vec<usize>)> = vec![
            (
                "model.embed_tokens.weight".into(),
                &self.embed_weights,
                vec![v, d],
            ),
            ("model.norm.weight".into(), &self.rms_final, vec![d]),
        ];
        for (l, lw) in self.layer_weights.iter().enumerate() {
            for (name, data, shape) in [
                ("self_attn.q_proj.weight", &lw.wq, vec![qd, d]),
                ("self_attn.k_proj.weight", &lw.wk, vec![kvd, d]),
                ("self_attn.v_proj.weight", &lw.wv, vec![kvd, d]),
                ("self_attn.o_proj.weight", &lw.wo, vec![d, qd]),
                ("mlp.gate_proj.weight", &lw.w1, vec![h, d]),
                ("mlp.down_proj.weight", &lw.w2, vec![d, h]),
                ("mlp.up_proj.weight", &lw.w3, vec![h, d]),
                ("input_layernorm.weight", &lw.rms_att, vec![d]),
                ("post_attention_layernorm.weight", &lw.rms_ffn, vec![d]),
            ] {
                tensors.push((format!("model.layers.{l}.{name}"), data, shape));
            }
        }

        write_f32_safetensors(&tensors, path)
    }

    /// The Adam moments of every weight, under the weight's checkpoint name,
    /// with its shape: the order [`Self::save_safetensors`] writes weights in.
    pub(super) fn adam_tensors_mut(&mut self) -> Vec<AdamEntry<'_>> {
        fn push<'a>(
            out: &mut Vec<AdamEntry<'a>>,
            name: String,
            p: &'a mut AdamParam,
            shape: Vec<usize>,
        ) {
            let AdamParam { m, v } = p;
            out.push((name, m, v, shape));
        }
        let (d, h) = (self.config.dim, self.config.hidden_dim);
        let (qd, kvd) = (self.kernel_config.q_dim(), self.kernel_config.kv_dim());
        let v = self.config.vocab_size;
        let mut out: Vec<AdamEntry<'_>> = Vec::new();
        push(
            &mut out,
            "model.embed_tokens.weight".into(),
            &mut self.embed_adam,
            vec![v, d],
        );
        push(
            &mut out,
            "model.norm.weight".into(),
            &mut self.rms_final_adam,
            vec![d],
        );
        for (l, la) in self.layer_adam.iter_mut().enumerate() {
            for (name, param, shape) in [
                ("self_attn.q_proj.weight", &mut la.wq, vec![qd, d]),
                ("self_attn.k_proj.weight", &mut la.wk, vec![kvd, d]),
                ("self_attn.v_proj.weight", &mut la.wv, vec![kvd, d]),
                ("self_attn.o_proj.weight", &mut la.wo, vec![d, qd]),
                ("mlp.gate_proj.weight", &mut la.w1, vec![h, d]),
                ("mlp.down_proj.weight", &mut la.w2, vec![d, h]),
                ("mlp.up_proj.weight", &mut la.w3, vec![h, d]),
                ("input_layernorm.weight", &mut la.rms_att, vec![d]),
                ("post_attention_layernorm.weight", &mut la.rms_ffn, vec![d]),
            ] {
                push(&mut out, format!("model.layers.{l}.{name}"), param, shape);
            }
        }
        out
    }

    /// Write the optimizer's state to `dir`: `optimizer.safetensors` (each
    /// weight's first and second moments as `<name>.__m` and `<name>.__v`)
    /// and `optimizer.json` (the Adam step count, which sets the bias
    /// correction and the learning-rate schedule's position). With the
    /// weights this is what a resumed run needs to continue as the
    /// uninterrupted one would; resumed from the weights alone, Adam restarts
    /// cold.
    pub fn save_optimizer_state(&mut self, dir: &std::path::Path) -> Result<()> {
        let adam_t = self.adam_t;
        let tensors = self.adam_tensors_mut();
        let named: Vec<(String, &[f32], Vec<usize>)> = tensors
            .iter()
            .flat_map(|(name, m, v, shape)| {
                [
                    (format!("{name}.__m"), m.as_slice(), shape.clone()),
                    (format!("{name}.__v"), v.as_slice(), shape.clone()),
                ]
            })
            .collect();
        write_f32_safetensors(&named, &dir.join("optimizer.safetensors"))?;
        std::fs::write(
            dir.join("optimizer.json"),
            serde_json::json!({ "adam_t": adam_t }).to_string(),
        )
        .map_err(|e| MetalError::InvalidConfig(format!("Failed to write optimizer.json: {e}")))
    }

    /// Restore the state [`Self::save_optimizer_state`] wrote to `dir`. A file
    /// that is missing, or a tensor that is missing or the wrong size, is an
    /// error naming it: Adam moments of zeros would silently restart the run.
    pub fn load_optimizer_state(&mut self, dir: &std::path::Path) -> Result<()> {
        let state_path = dir.join("optimizer.json");
        let state: serde_json::Value = std::fs::read_to_string(&state_path)
            .map_err(|e| format!("{}: {e}", state_path.display()))
            .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
            .map_err(|e| MetalError::InvalidConfig(format!("optimizer state: {e}")))?;
        let adam_t = state["adam_t"].as_u64().ok_or_else(|| {
            MetalError::InvalidConfig("optimizer.json has no `adam_t` step count".into())
        })? as usize;

        let ckpt = Checkpoint::open(&dir.join("optimizer.safetensors"))?;
        let mut tensors = self.adam_tensors_mut();
        ckpt.require(
            tensors
                .iter()
                .flat_map(|(name, ..)| [format!("{name}.__m"), format!("{name}.__v")]),
        )?;
        for (name, m, v, _) in &mut tensors {
            let (m_len, v_len) = (m.len(), v.len());
            m.copy_from_slice(&ckpt.f32(&format!("{name}.__m"), m_len)?);
            v.copy_from_slice(&ckpt.f32(&format!("{name}.__v"), v_len)?);
        }
        self.adam_t = adam_t;
        Ok(())
    }

    /// The current weights, in [`Self::load_weights_flat`]'s layout.
    pub fn export_weights_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.embed_weights.len() + self.rms_final.len());
        out.extend_from_slice(&self.embed_weights);
        for lw in &self.layer_weights {
            for tensor in [
                &lw.rms_att,
                &lw.wq,
                &lw.wk,
                &lw.wv,
                &lw.wo,
                &lw.rms_ffn,
                &lw.w1,
                &lw.w2,
                &lw.w3,
            ] {
                out.extend_from_slice(tensor);
            }
        }
        out.extend_from_slice(&self.rms_final);
        out
    }

    /// Load weights from a safetensors checkpoint: one file, or the shards a
    /// directory's `model.safetensors.index.json` names. Every tensor the
    /// engine uses must be there, with the size the config gives it and a
    /// dtype it reads (f32, f16, bf16); one that isn't is an error naming it.
    pub fn load_weights_safetensors(&mut self, path: &std::path::Path) -> Result<()> {
        let ckpt = Checkpoint::open(path)?;
        ckpt.require(
            ["model.embed_tokens.weight", "model.norm.weight"]
                .map(String::from)
                .into_iter()
                .chain(ane_checkpoint::layer_tensors(
                    self.config.n_layers,
                    &TRAINER_LAYER_TENSORS,
                )),
        )?;

        // One tensor in memory at a time besides the weights themselves.
        let load = |name: &str, dst: &mut [f32]| -> Result<()> {
            dst.copy_from_slice(&ckpt.f32(name, dst.len())?);
            Ok(())
        };
        load("model.embed_tokens.weight", &mut self.embed_weights)?;
        load("model.norm.weight", &mut self.rms_final)?;
        for (l, lw) in self.layer_weights.iter_mut().enumerate() {
            let at = |name: &str| format!("model.layers.{l}.{name}");
            load(&at("self_attn.q_proj.weight"), &mut lw.wq)?;
            load(&at("self_attn.k_proj.weight"), &mut lw.wk)?;
            load(&at("self_attn.v_proj.weight"), &mut lw.wv)?;
            load(&at("self_attn.o_proj.weight"), &mut lw.wo)?;
            load(&at("mlp.gate_proj.weight"), &mut lw.w1)?;
            load(&at("mlp.down_proj.weight"), &mut lw.w2)?;
            load(&at("mlp.up_proj.weight"), &mut lw.w3)?;
            load(&at("input_layernorm.weight"), &mut lw.rms_att)?;
            load(&at("post_attention_layernorm.weight"), &mut lw.rms_ffn)?;
        }
        self.refresh_transposed_weights();
        Ok(())
    }
}
