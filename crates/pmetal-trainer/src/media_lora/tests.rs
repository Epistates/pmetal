use super::*;
use crate::memory_watchdog::{
    MemoryWatchdogConfig, PRESSURE_CRITICAL, SystemMemoryProbe, SystemMemorySample,
};
use pmetal_runtime::inline_array::value_and_grad;
use std::time::Duration;

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn all_four_media_families_plan_cleanly_on_16gb_m4() {
    // 16 GB M4 Mac has ~11.2 GiB recommended Metal working set.
    let m4_16g_budget = (11.2 * GIB as f64) as u64;
    for &family in MediaLoraFamily::ALL {
        let profile = family.default_profile();
        let plan = plan_media_placement(&profile, m4_16g_budget, MediaPlacementRequest::Auto, 1);
        assert!(
            plan.fits_budget,
            "{} failed to fit 16G M4: {:?}",
            family.id(),
            plan
        );
        if matches!(family, MediaLoraFamily::Flux1 | MediaLoraFamily::Wan22) {
            assert!(
                plan.offload_text_encoder,
                "{} should offload oversized text encoder on 16G M4",
                family.id()
            );
        }
        assert!(plan.enable_memory_watchdog);
        assert!(
            plan.predicted_peak_bytes <= plan.budget_bytes - plan.headroom_bytes,
            "{} peak {} exceeded safe limit",
            family.id(),
            plan.predicted_peak_bytes
        );
    }

    // On 128 GB M4 Max, all four families run fully resident.
    let m4_max_128g = 96 * GIB;
    for &family in MediaLoraFamily::ALL {
        let plan = plan_media_placement(
            &family.default_profile(),
            m4_max_128g,
            MediaPlacementRequest::Auto,
            1,
        );
        assert_eq!(plan.placement, MediaPlacementKind::Resident);
        assert_eq!(plan.keep_blocks, family.default_profile().num_blocks);
        assert!(plan.fits_budget);
    }
}

#[test]
fn psss_media_streamed_step_matches_resident_autograd_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let sss_path = dir.path().join("flux1_blocks.sss");
    let geom = MediaBlockGeometry {
        family: MediaLoraFamily::Flux1,
        num_blocks: 3,
        hidden_size: 8,
        lora_rank: 2,
        lora_scale: 2.0,
    };
    let weights: Vec<Vec<f32>> = (0..3).map(|i| det_vec(64, 100 + i as u64, 0.25)).collect();

    let source = PsssMediaBlockSource::write_and_open(&sss_path, geom.clone(), &weights)
        .expect("write PSSS media blocks");
    let mut trainer = build_media_streamed_trainer(source, 77, None).unwrap();

    // Snapshot initial adapters for the resident reference arm.
    let initial_adapters: Vec<FlattenedModuleParam> = trainer.adapters().to_vec();
    let latents = Array::from_slice(&det_vec(16, 11, 0.5), &[2, 8]);
    let velocity = Array::from_slice(&det_vec(16, 22, 0.5), &[2, 8]);

    // Streamed arm via PSSS slabs.
    let mut streamed_grads: Vec<FlattenedModuleParam> = vec![FlattenedModuleParam::new(); 3];
    let stats = media_flow_matching_step(&mut trainer, &latents, &velocity, |idx, _p, g| {
        streamed_grads[idx] = g;
        Ok(())
    })
    .unwrap();
    assert_eq!(stats.layers_streamed, 3);
    assert_eq!(stats.peak_boundary_checkpoints, 3);
    assert!(!trainer.source().prefetched_blocks().is_empty());

    // Resident reference arm over the exact same frozen weights + adapters.
    let frozen_arrays: Vec<Array> = weights
        .iter()
        .map(|w| Array::from_slice(w, &[8, 8]))
        .collect();
    let mut diff_args = Vec::new();
    for layer in &initial_adapters {
        diff_args.push(layer[&Rc::from("lora_a")].clone());
        diff_args.push(layer[&Rc::from("lora_b")].clone());
    }
    let scale = Array::from_f32(geom.lora_scale);
    let (ref_loss_arr, ref_grads) = value_and_grad(
        |args: &[Array]| {
            let mut h = latents.clone();
            for (i, w) in frozen_arrays.iter().enumerate() {
                let a = &args[i * 2];
                let b = &args[i * 2 + 1];
                let base_proj = h.matmul(&w.t());
                let lora_proj = h.matmul(&a.t()).matmul(&b.t()).multiply(&scale);
                h = h.add(&nn::silu(&base_proj.add(&lora_proj)));
            }
            let diff = h.subtract(&velocity);
            diff.multiply(&diff).mean_all()
        },
        &diff_args,
        &[],
    );
    ref_loss_arr.eval();
    let ref_loss = ref_loss_arr.item_f32();
    assert_eq!(
        stats.loss.to_bits(),
        ref_loss.to_bits(),
        "streamed vs resident loss diverged: {} vs {}",
        stats.loss,
        ref_loss
    );

    for i in 0..3 {
        let mut sa = streamed_grads[i][&Rc::from("lora_a")].clone();
        let mut ra = ref_grads[i * 2].clone();
        sa.eval();
        ra.eval();
        assert_eq!(sa.to_f32_vec(16).unwrap(), ra.to_f32_vec(16).unwrap());

        let mut sb = streamed_grads[i][&Rc::from("lora_b")].clone();
        let mut rb = ref_grads[i * 2 + 1].clone();
        sb.eval();
        rb.eval();
        assert_eq!(sb.to_f32_vec(16).unwrap(), rb.to_f32_vec(16).unwrap());
    }
}

struct CriticalProbe;
impl SystemMemoryProbe for CriticalProbe {
    fn sample(&self) -> Option<SystemMemorySample> {
        Some(SystemMemorySample {
            swap_used_bytes: 0,
            pressure_level: PRESSURE_CRITICAL,
            boot_free_bytes: 50 * GIB,
        })
    }
}

#[test]
fn media_streamed_trainer_halts_cleanly_when_memory_watchdog_trips() {
    let dir = tempfile::tempdir().unwrap();
    let sss_path = dir.path().join("wan22.sss");
    let geom = MediaBlockGeometry {
        family: MediaLoraFamily::Wan22,
        num_blocks: 2,
        hidden_size: 4,
        lora_rank: 2,
        lora_scale: 1.0,
    };
    let weights = vec![vec![0.1f32; 16], vec![0.1f32; 16]];
    let source = PsssMediaBlockSource::write_and_open(&sss_path, geom, &weights).unwrap();

    let mut cfg = MemoryWatchdogConfig::for_physical_memory(16 * GIB);
    cfg.poll_interval = Duration::from_millis(10);
    let wd = Arc::new(MemoryWatchdog::start_with_probe(
        cfg,
        Arc::new(CriticalProbe),
    ));
    std::thread::sleep(Duration::from_millis(40));
    assert!(wd.is_tripped());

    let mut trainer = build_media_streamed_trainer(source, 9, Some(wd)).unwrap();
    let x = Array::from_slice(&[0.5f32; 4], &[1, 4]);
    let y = Array::from_slice(&[0.2f32; 4], &[1, 4]);
    let err = media_flow_matching_step(&mut trainer, &x, &y, |_, _, _| Ok(())).unwrap_err();
    assert!(
        err.to_string().contains("memory watchdog tripped"),
        "unexpected error: {err}"
    );
}
