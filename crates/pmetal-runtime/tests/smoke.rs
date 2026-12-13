use pmetal_runtime::InlineArray;

#[test]
fn smoke_test_inline_ops() {
    let a = InlineArray::from_f32(2.0);
    let b = InlineArray::from_f32(3.0);
    let c = a.add(&b);
    let c = c;
    c.eval();
    assert_eq!(c.item_f32(), 5.0);
}

#[test]
fn smoke_test_matmul() {
    let a = InlineArray::ones(&[2, 3], 10); // dtype 10 = float32
    let b = InlineArray::ones(&[3, 4], 10);
    let mut c = a.matmul(&b);
    c.eval();
    assert_eq!(c.shape(), &[2, 4]);
    assert!(c.to_f32_vec(8).unwrap().iter().all(|&v| v == 3.0));
}

#[test]
fn smoke_test_rms_norm() {
    let x = InlineArray::ones(&[1, 1, 4], 10);
    let w = InlineArray::ones(&[4], 10);
    let mut out = x.rms_norm(Some(&w), 1e-6);
    out.eval();
    assert_eq!(out.shape(), &[1, 1, 4]);
    assert!(
        out.to_f32_vec(4)
            .unwrap()
            .iter()
            .all(|&v| (v - 1.0).abs() < 1e-5)
    );
}
