use super::*;
use crate::transport::in_memory_channel;

fn stage_pair(
    wire_dtype: DtypeTag,
    codec: ActivationCodec,
) -> (PipelineStageRuntime, PipelineStageRuntime) {
    let (tx, rx) = in_memory_channel(4);
    let config = |rank, is_first, is_last| PipelineStageConfig {
        rank,
        world_size: 2,
        layer_range: 0..1,
        is_first,
        is_last,
        wire_dtype,
        codec,
    };
    (
        PipelineStageRuntime::new(config(0, true, false), Some(tx), None, None, None),
        PipelineStageRuntime::new(config(1, false, true), None, Some(rx), None, None),
    )
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A stage that computes in f32 and sends fp16 must tag the message fp16:
/// the receiver validates the payload against the tag, and used to reject
/// every such message because the tag still said f32.
#[tokio::test]
async fn f32_activations_sent_as_fp16_arrive_and_widen_back() {
    let (mut first, mut second) = stage_pair(DtypeTag::Float32, ActivationCodec::Float16);
    let values = [0.5f32, -1.25, 3.0, 1024.0];
    first
        .send_to_next(&f32_bytes(&values), &[1, 4], 7, 0)
        .await
        .expect("send");
    let msg = second.recv_from_prev().await.expect("recv");
    assert_eq!(
        (msg.nonce, msg.dtype, msg.data.len()),
        (7, DtypeTag::Float16, 8)
    );
    assert_eq!(
        msg.into_dtype(DtypeTag::Float32).unwrap(),
        f32_bytes(&values)
    );
}

#[tokio::test]
async fn uncompressed_activations_keep_their_dtype() {
    let (mut first, mut second) = stage_pair(DtypeTag::Float32, ActivationCodec::None);
    let values = [0.1f32, 0.2];
    first
        .send_to_next(&f32_bytes(&values), &[2], 1, 0)
        .await
        .expect("send");
    let msg = second.recv_from_prev().await.expect("recv");
    assert_eq!(
        (msg.dtype, msg.data),
        (DtypeTag::Float32, f32_bytes(&values))
    );
}

#[tokio::test]
async fn pipeline_generation_loop_runs_middle_and_last_shards() {
    let (tx_01, rx_01) = in_memory_channel(4);
    let (tx_12, rx_12) = in_memory_channel(4);
    let (tx_res, rx_res) = in_memory_channel(4);

    let cfg = |rank, is_first, is_last, layer_range| PipelineStageConfig {
        rank,
        world_size: 3,
        layer_range,
        is_first,
        is_last,
        wire_dtype: DtypeTag::Float32,
        codec: ActivationCodec::None,
    };

    let stage0 = PipelineStageRuntime::new(
        cfg(0, true, false, 0..2),
        Some(tx_01),
        None,
        None,
        Some(rx_res),
    );
    let stage1 = PipelineStageRuntime::new(
        cfg(1, false, false, 2..4),
        Some(tx_12),
        Some(rx_01),
        None,
        None,
    );
    let stage2 = PipelineStageRuntime::new(
        cfg(2, false, true, 4..6),
        None,
        Some(rx_12),
        Some(tx_res),
        None,
    );

    let mid_task = tokio::spawn(async move {
        let mut loop1 = PipelineGenerationLoop::new(stage1, 0, vec![]);
        loop1
            .run_shard_loop(|data, shape| {
                // Middle shard scales every f32 activation by 2.0 and forwards shape.
                let doubled: Vec<u8> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|b| (f32::from_le_bytes(*b) * 2.0).to_le_bytes())
                    .collect();
                Ok((doubled, shape.to_vec()))
            })
            .await
            .unwrap();
    });

    let last_task = tokio::spawn(async move {
        let mut loop2 = PipelineGenerationLoop::new(stage2, 0, vec![]);
        loop2
            .run_shard_loop(|data, _shape| {
                // Decode incoming hidden[0] so the winning logit index shifts with input.
                let x = f32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
                let mut logits = [0.0_f32; 8];
                logits[x.min(7)] = 10.0;
                Ok((f32_bytes(&logits), vec![1, 1, 8]))
            })
            .await
            .unwrap();
    });

    let mut head = PipelineGenerationLoop::new(stage0, 2, vec![]);
    let tokens = head
        .generate_first_shard_with(&f32_bytes(&[1.0_f32]), &[1, 1, 1], 8, |tok| {
            // Next token passes `tok as f32` -> middle doubles it (`4.0`).
            Ok((f32_bytes(&[tok as f32]), vec![1, 1, 1]))
        })
        .await
        .expect("3-shard pipeline");

    // Step 0: input 1.0 -> middle 2.0 -> last selects token 2.
    // Step 1: next_step_hidden feeds 2.0 -> middle 4.0 -> last selects token 4.
    assert_eq!(tokens, vec![2, 4]);
    drop(head);
    mid_task.await.unwrap();
    last_task.await.unwrap();
}

#[tokio::test]
async fn stream_multiplexer_routes_out_of_order_nonces_and_drops_unsolicited() {
    let (tx_req, rx_req) = in_memory_channel(4);
    let (tx_res, rx_res) = in_memory_channel(4);

    let cfg = PipelineStageConfig {
        rank: 0,
        world_size: 2,
        layer_range: 0..2,
        is_first: true,
        is_last: false,
        wire_dtype: DtypeTag::Float32,
        codec: ActivationCodec::None,
    };
    let mut stage0 = PipelineStageRuntime::new(cfg, Some(tx_req), None, None, Some(rx_res));

    let responder_cfg = PipelineStageConfig {
        rank: 1,
        world_size: 2,
        layer_range: 2..4,
        is_first: false,
        is_last: true,
        wire_dtype: DtypeTag::Float32,
        codec: ActivationCodec::None,
    };
    let mut responder =
        PipelineStageRuntime::new(responder_cfg, None, Some(rx_req), Some(tx_res), None);

    let mut mux = StreamMultiplexer::new();
    let rx_a = mux.register_handler(101);
    let rx_b = mux.register_handler(202);
    assert_eq!(mux.pending_count(), 2);

    // Send out-of-order responses + an unsolicited nonce 999.
    responder.send_result(&[9u8; 4], &[1], 999).await.unwrap();
    responder
        .send_result(&202u32.to_le_bytes(), &[1], 202)
        .await
        .unwrap();
    responder
        .send_result(&101u32.to_le_bytes(), &[1], 101)
        .await
        .unwrap();

    for _ in 0..3 {
        mux.dispatch_incoming(&mut stage0).await.unwrap();
    }
    assert_eq!(mux.pending_count(), 0);
    assert_eq!(
        u32::from_le_bytes(rx_b.await.unwrap().data.try_into().unwrap()),
        202
    );
    assert_eq!(
        u32::from_le_bytes(rx_a.await.unwrap().data.try_into().unwrap()),
        101
    );

    // Verify request transmission reaches peer stage and registered response routes back.
    let msg = ActivationMessage {
        data: vec![1, 2, 3, 4],
        shape: vec![1, 1],
        dtype: DtypeTag::Float32,
        nonce: 303,
        layer_id: 1,
    };
    responder
        .send_result(&303u32.to_le_bytes(), &[1], 303)
        .await
        .unwrap();
    let rx_c = mux.register_handler(303);
    stage0
        .send_to_next(&msg.data, &msg.shape, 303, 1)
        .await
        .unwrap();
    let got_req = responder.recv_from_prev().await.unwrap();
    assert_eq!(got_req.nonce, 303);
    mux.dispatch_incoming(&mut stage0).await.unwrap();
    assert_eq!(
        u32::from_le_bytes(rx_c.await.unwrap().data.try_into().unwrap()),
        303
    );
}
