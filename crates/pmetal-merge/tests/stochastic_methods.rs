//! The stochastic methods (DARE, DELLA) must be reproducible, and must not
//! drop the same entries in every model.

use pmetal_merge::{DareMerge, DellaMerge, MergeMethod, MergeParameters};
use pmetal_runtime::compat::Array;

const N: usize = 8192;

fn values(array: &Array) -> Vec<f32> {
    let out = array.clone().to_f32_vec(N).expect("readable as f32");
    pmetal_runtime::check_unobserved_error().expect("runtime op failed");
    out
}

fn params(weight: f32, density: f32) -> MergeParameters {
    MergeParameters::builder()
        .weight(weight.into())
        .density(density.into())
        .build()
}

fn ones() -> Array {
    Array::from_f32_slice(&vec![1.0; N], &[N as i32])
}

#[test]
fn dare_without_a_configured_seed_is_reproducible() {
    let base = Array::from_f32_slice(&vec![0.0; N], &[N as i32]);
    let models = [ones()];
    let params = [params(1.0, 0.5)];
    let run = || {
        values(
            &DareMerge::linear()
                .merge(&models, Some(&base), &params, &MergeParameters::default())
                .unwrap(),
        )
    };
    assert_eq!(
        run(),
        run(),
        "the same merge twice must give the same bytes"
    );
}

#[test]
fn dare_models_do_not_share_a_drop_pattern() {
    let base = Array::from_f32_slice(&vec![0.0; N], &[N as i32]);
    // Two models with the same all-ones task vector, summed without
    // normalization: independent masks give 0, 2 (one survivor) or 4 (both),
    // with P(2) = 0.5 at density 0.5. One shared mask gives only 0 and 4.
    let models = [ones(), ones()];
    let params = [params(1.0, 0.5), params(1.0, 0.5)];
    let global = MergeParameters::builder().normalize(false).build();
    let out = values(
        &DareMerge::linear()
            .with_seed(7)
            .merge(&models, Some(&base), &params, &global)
            .unwrap(),
    );
    let one_survivor = out.iter().filter(|&&v| v == 2.0).count() as f32 / N as f32;
    assert!(
        (one_survivor - 0.5).abs() < 0.05,
        "P(exactly one survivor) = {one_survivor}, expected 0.5"
    );
}

#[test]
fn della_without_a_configured_seed_is_reproducible() {
    let base = Array::from_f32_slice(&vec![0.0; N], &[N as i32]);
    let task: Vec<f32> = (1..=N).map(|i| i as f32).collect();
    let models = [Array::from_f32_slice(&task, &[N as i32])];
    let p = [params(1.0, 0.5)];
    let run = |ties: bool| {
        let method = if ties {
            DellaMerge::new()
        } else {
            DellaMerge::linear()
        };
        values(
            &method
                .merge(&models, Some(&base), &p, &MergeParameters::default())
                .unwrap(),
        )
    };
    assert_eq!(run(false), run(false), "della_linear must be reproducible");
    assert_eq!(run(true), run(true), "della with TIES must be reproducible");
}

#[test]
fn della_models_do_not_share_a_drop_pattern_and_elect_sign() {
    let n = 2048_usize;
    let base = Array::from_f32_slice(&vec![0.0; n], &[n as i32]);
    let task: Vec<f32> = (1..=n).map(|i| i as f32).collect();
    let models = [
        Array::from_f32_slice(&task, &[n as i32]),
        Array::from_f32_slice(&task, &[n as i32]),
    ];
    let p = [params(1.0, 0.5), params(1.0, 0.5)];
    let global = MergeParameters::builder().seed(13).normalize(false).build();
    let out = DellaMerge::linear()
        .merge(&models, Some(&base), &p, &global)
        .unwrap()
        .to_f32_vec(n)
        .unwrap();
    let one_of_two = out
        .iter()
        .zip(&task)
        .enumerate()
        .filter(|&(r, (&y, &x))| {
            let prob = 0.4 + 0.2 * r as f32 / (n as f32 - 1.0);
            (y - x / prob).abs() <= 1e-3 * (x / prob)
        })
        .count();
    assert!(
        one_of_two > n / 3,
        "DELLA models shared a drop pattern: {one_of_two}/{n} kept by one model"
    );

    // At density 1.0, DellaMerge::new() (`elect_sign: true`) elects the
    // dominant positive sign and drops the dissenting negative model, whereas
    // DellaMerge::linear() averages all three.
    let small = Array::from_f32_slice(&[0.0, 0.0, 0.0, 0.0], &[4]);
    let m1 = Array::from_f32_slice(&[10.0, 10.0, -10.0, 4.0], &[4]);
    let m2 = Array::from_f32_slice(&[-2.0, -2.0, 1.0, 6.0], &[4]);
    let p_full = [params(1.0, 1.0), params(1.0, 1.0)];
    let ties_out = DellaMerge::new()
        .merge(
            &[m1, m2],
            Some(&small),
            &p_full,
            &MergeParameters::default(),
        )
        .unwrap()
        .to_f32_vec(4)
        .unwrap();
    // Positive elects on [0, 1, 3]; negative elects on [2]: [10, 10, -10, 5].
    for (got, want) in ties_out.iter().zip([10.0, 10.0, -10.0, 5.0]) {
        assert!((got - want).abs() < 1e-5, "{ties_out:?} vs want {want}");
    }
}
