use super::*;
use crate::error::DistributedError;
use std::time::Instant;

#[test]
fn stale_epoch_and_stale_step_frames_are_rejected_cleanly() {
    let current = LinkEpoch::new(3, 10);

    // Older epoch rejected even if step is higher.
    let older_epoch = LinkEpoch::new(2, 999);
    assert!(older_epoch.is_stale_relative_to(current));
    let err = current.validate_incoming(older_epoch).unwrap_err();
    assert!(err.to_string().contains("stale epoch"), "{err}");

    // Same epoch, older step rejected.
    let older_step = LinkEpoch::new(3, 9);
    assert!(older_step.is_stale_relative_to(current));
    let err = current.validate_incoming(older_step).unwrap_err();
    assert!(err.to_string().contains("stale step"), "{err}");

    // Current and newer epochs accepted.
    assert!(current.validate_incoming(LinkEpoch::new(3, 10)).is_ok());
    assert!(current.validate_incoming(LinkEpoch::new(3, 11)).is_ok());
    assert!(current.validate_incoming(LinkEpoch::new(4, 0)).is_ok());

    // Envelope roundtrip and stale rejection.
    let env = EpochEnvelope::data(LinkEpoch::new(2, 5), 4).unwrap();
    let framed = env.frame_bytes(b"ping").unwrap();
    assert!(EpochEnvelope::unframe_bytes(&framed, current).is_err());

    let fresh_env = EpochEnvelope::data(LinkEpoch::new(3, 10), 4).unwrap();
    let fresh_framed = fresh_env.frame_bytes(b"pong").unwrap();
    let (decoded, payload) = EpochEnvelope::unframe_bytes(&fresh_framed, current).unwrap();
    assert_eq!(decoded, fresh_env);
    assert_eq!(payload, b"pong");

    // Corrupt magic rejected cleanly.
    let mut corrupt = fresh_framed;
    corrupt[0] ^= 0xFF;
    assert!(EpochEnvelope::decode(&corrupt).is_err());
}

#[test]
fn exponential_backoff_curve_and_deterministic_jitter_bounds() {
    let policy = RecoveryPolicy::default().without_jitter();
    assert_eq!(policy.backoff_delay(0), Duration::from_millis(100));
    assert_eq!(policy.backoff_delay(1), Duration::from_millis(200));
    assert_eq!(policy.backoff_delay(2), Duration::from_millis(400));
    assert_eq!(policy.backoff_delay(3), Duration::from_millis(800));
    assert_eq!(policy.backoff_delay(4), Duration::from_millis(1600));
    assert_eq!(policy.backoff_delay(8), Duration::from_millis(25_600));
    // Clamped at 30s ceiling.
    assert_eq!(policy.backoff_delay(9), Duration::from_secs(30));
    assert_eq!(policy.backoff_delay(20), Duration::from_secs(30));

    // Deterministic jitter is reproducible and stays within ±20% and [100ms, 30s].
    let jittered = RecoveryPolicy::default().with_deterministic_jitter(42, 0.2);
    for attempt in 0..12 {
        let d1 = jittered.backoff_delay(attempt);
        let d2 = jittered.backoff_delay(attempt);
        assert_eq!(d1, d2, "deterministic jitter must be reproducible");
        let base_ms = jittered.base_backoff(attempt).as_millis() as f64;
        let got_ms = d1.as_millis() as f64;
        assert!(
            got_ms >= (base_ms * 0.8 - 1.0).max(100.0),
            "attempt {attempt}: {got_ms}ms below lower jitter bound (base {base_ms}ms)"
        );
        assert!(
            got_ms <= (base_ms * 1.2 + 1.0).min(30_000.0),
            "attempt {attempt}: {got_ms}ms above upper jitter bound (base {base_ms}ms)"
        );
    }
}

#[test]
fn flap_storm_quarantine_trips_at_threshold_and_recovers_after_cooldown() {
    let t0 = Instant::now();
    let mut q = FlapQuarantine::new(5, Duration::from_secs(60), Duration::from_secs(60));

    // 4 flaps inside 60s do not trip quarantine.
    for i in 0..4 {
        let now = t0 + Duration::from_secs(i * 10);
        assert!(!q.record_flap(now));
        assert!(!q.is_quarantined(now));
    }
    assert_eq!(q.flap_count(t0 + Duration::from_secs(35)), 4);

    // 5th flap within 60s trips quarantine for 60s cooldown.
    let t_trip = t0 + Duration::from_secs(40);
    assert!(q.record_flap(t_trip));
    assert!(q.is_quarantined(t_trip));
    assert_eq!(
        q.remaining_cooldown(t_trip + Duration::from_secs(15)),
        Some(Duration::from_secs(45))
    );

    // After cooldown expires, quarantine lifts and old flaps outside the window are pruned.
    let t_after = t_trip + Duration::from_secs(61);
    assert!(!q.is_quarantined(t_after));
    assert_eq!(q.remaining_cooldown(t_after), None);
    assert_eq!(q.flap_count(t_after), 0);
}

#[test]
fn health_tracker_idle_poll_reconnect_validation_and_recovery() {
    let t0 = Instant::now();
    let policy = RecoveryPolicy::default()
        .without_jitter()
        .with_min_mtu(4096);
    let digest = [0xAB; 32];
    let validator = StandardPeerRevalidator::new(1, digest)
        .with_peer_id("peer-1")
        .with_min_mtu(4096);

    let mut tracker = PeerHealthTracker::new(1, policy, t0);
    assert!(!tracker.should_poll_health(t0 + Duration::from_secs(4)));
    assert!(tracker.should_poll_health(t0 + Duration::from_secs(5)));

    let status = tracker.peer_status(t0 + Duration::from_secs(5));
    assert!(status.needs_health_poll);
    assert_eq!(status.state, "healthy");

    // Heartbeat ACK updates RTT and resets the 5s idle poll timer.
    let t_hb = t0 + Duration::from_secs(5);
    tracker
        .record_heartbeat_ack(LinkEpoch::new(0, 0), Duration::from_micros(320), t_hb)
        .unwrap();
    let status = tracker.peer_status(t_hb + Duration::from_secs(1));
    assert!(!status.needs_health_poll);
    assert_eq!(status.last_rtt_us, Some(320));

    // Transient drop enters Degraded backoff instead of poisoning.
    let t_drop = t_hb + Duration::from_secs(2);
    let decision = tracker.record_transient_drop("connection reset by peer", t_drop);
    assert_eq!(
        decision,
        RecoveryDecision::RetryAfter {
            delay: Duration::from_millis(100),
            attempt: 1,
            next_epoch: LinkEpoch::new(1, 0),
        }
    );
    assert!(!tracker.state().is_poisoned());

    // Reconnect with degraded MTU is rejected before promoting to Healthy.
    let bad_mtu_peer = PeerIdentityCheck {
        rank: 1,
        membership_digest: digest,
        peer_id: Some("peer-1".into()),
        mtu: Some(1500),
    };
    assert!(
        tracker
            .record_reconnected(
                &bad_mtu_peer,
                &validator,
                t_drop + Duration::from_millis(100)
            )
            .is_err()
    );
    assert!(!tracker.state().is_healthy());
    assert!(
        !tracker.state().is_poisoned(),
        "degraded MTU on reconnect should remain recoverable rather than permanently poisoning"
    );

    // Valid peer reconnect succeeds and advances monotonic epoch to (1, 0).
    let good_peer = PeerIdentityCheck {
        rank: 1,
        membership_digest: digest,
        peer_id: Some("peer-1".into()),
        mtu: Some(4096),
    };
    let new_epoch = tracker
        .record_reconnected(&good_peer, &validator, t_drop + Duration::from_millis(200))
        .unwrap();
    assert_eq!(new_epoch, LinkEpoch::new(1, 0));
    assert!(tracker.state().is_healthy());

    // Old epoch 0 heartbeat is now rejected as stale.
    assert!(
        tracker
            .record_heartbeat_ack(
                LinkEpoch::new(0, 99),
                Duration::from_micros(100),
                t_drop + Duration::from_secs(1)
            )
            .is_err()
    );

    // Wrong peer identity on reconnect is unrecoverable -> poisons channel.
    let wrong_id_peer = PeerIdentityCheck {
        rank: 1,
        membership_digest: digest,
        peer_id: Some("impostor".into()),
        mtu: Some(4096),
    };
    let err = tracker
        .record_reconnected(&wrong_id_peer, &validator, t_drop + Duration::from_secs(2))
        .unwrap_err();
    assert!(matches!(err, DistributedError::Auth(_)), "{err}");
    assert!(tracker.state().is_poisoned());
}

#[test]
fn transient_vs_unrecoverable_error_classification() {
    let reset = DistributedError::Io(std::io::Error::new(
        std::io::ErrorKind::ConnectionReset,
        "reset",
    ));
    assert!(is_transient_link_error(&reset));
    assert!(!is_unrecoverable_error(&reset));

    let eof_proto = DistributedError::Protocol(
        "peer closed the connection (it exited, crashed, or was cut off)".into(),
    );
    assert!(is_transient_link_error(&eof_proto));
    assert!(!is_unrecoverable_error(&eof_proto));

    let auth_err = DistributedError::Auth("bad tag".into());
    assert!(!is_transient_link_error(&auth_err));
    assert!(is_unrecoverable_error(&auth_err));

    let mismatch = DistributedError::Protocol("Expected 10 bytes, got 100".into());
    assert!(!is_transient_link_error(&mismatch));
    assert!(is_unrecoverable_error(&mismatch));
}

#[test]
fn exhausted_retries_poison_and_quarantine_blocks_reconnect_until_cooldown() {
    let t0 = Instant::now();
    let mut policy = RecoveryPolicy::default().without_jitter();
    policy.max_reconnect_attempts = 2;
    policy.flap_threshold = 10; // let retry exhaustion trigger first
    let mut tracker = PeerHealthTracker::new(2, policy, t0);

    assert!(matches!(
        tracker.record_transient_drop("drop 1", t0 + Duration::from_secs(1)),
        RecoveryDecision::RetryAfter { attempt: 1, .. }
    ));
    assert!(matches!(
        tracker.record_transient_drop("drop 2", t0 + Duration::from_secs(2)),
        RecoveryDecision::RetryAfter { attempt: 2, .. }
    ));
    assert!(matches!(
        tracker.record_transient_drop("drop 3", t0 + Duration::from_secs(3)),
        RecoveryDecision::Exhausted { attempts: 2, .. }
    ));
    assert!(tracker.state().is_poisoned());

    // Quarantine case: 5 flaps inside 60s blocks reconnect during cooldown.
    let mut q_policy = RecoveryPolicy::default().without_jitter();
    q_policy.max_reconnect_attempts = 20;
    let mut q_tracker = PeerHealthTracker::new(3, q_policy, t0);
    for i in 0..4 {
        assert!(matches!(
            q_tracker.record_transient_drop("jiggle", t0 + Duration::from_secs(i)),
            RecoveryDecision::RetryAfter { .. }
        ));
    }
    assert!(matches!(
        q_tracker.record_transient_drop("jiggle 5", t0 + Duration::from_secs(5)),
        RecoveryDecision::Quarantined { flap_count: 5, .. }
    ));
    let digest = [0x11; 32];
    let validator = StandardPeerRevalidator::new(3, digest);
    let peer = PeerIdentityCheck {
        rank: 3,
        membership_digest: digest,
        peer_id: None,
        mtu: None,
    };
    // Rejected while quarantined.
    assert!(
        q_tracker
            .record_reconnected(&peer, &validator, t0 + Duration::from_secs(10))
            .is_err()
    );
    // Succeeds once cooldown (60s) has elapsed.
    let epoch = q_tracker
        .record_reconnected(&peer, &validator, t0 + Duration::from_secs(66))
        .unwrap();
    assert_eq!(epoch, LinkEpoch::new(1, 0));
}
