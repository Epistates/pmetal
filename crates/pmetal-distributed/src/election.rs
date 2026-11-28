//! Sticky, macOS sleep/wake-resilient leader election for multi-Mac clusters.
//!
//! Naive Bully elections cause two painful failure modes on Apple Silicon home
//! clusters:
//!
//! 1. **Sleep/wake takeover storms**: a senior MacBook Pro waking from sleep
//!    sees stale link closures, declares itself leader, and then preempts the
//!    currently serving Mac Studio leader — cancelling active inference.
//! 2. **Unnecessary leadership churn**: whenever a minor membership flutter
//!    occurs, switching leaders disrupts in-flight cluster jobs.
//!
//! This module solves both:
//! - [`choose_leader`]: preserves the incumbent leader whenever a strict
//!   majority (`2 * followers > participants`) of participating ballots
//!   already follow that incumbent and the incumbent is standing in the round.
//! - [`SleepWakeHold`]: detects local process/host freeze (`elapsed >= stall_threshold`)
//!   and defers peer-loss election triggers while the waking host reconnects,
//!   discarding transient losses for peers that reappear before resume ends.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// Default interval between leader heartbeats.
pub const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);

/// Duration of leader silence before a follower initiates a new election.
pub const LEADER_SILENCE_TIMEOUT: Duration = Duration::from_secs(30);

/// Local clock jump threshold indicating the host slept or was frozen.
pub const DEFAULT_STALL_THRESHOLD: Duration = Duration::from_secs(10);

/// Monotonic cluster leadership session identifier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SessionEpoch {
    /// Stable node identifier of the session's leader.
    pub leader_id: String,
    /// Logical Lamport clock at which this session was elected.
    pub election_clock: u64,
}

/// Ballot cast by a cluster member during an election round (or leader heartbeat).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElectionBallot {
    /// Monotonic logical clock of the election round.
    pub clock: u64,
    /// Candidate seniority (`< 0` for non-candidate worker-only nodes).
    pub seniority: i64,
    /// Number of state-log commands observed by this node (prefers up-to-date logs).
    pub commands_seen: u64,
    /// Session proposed by this node (its own `leader_id` + clock).
    pub proposed_session: SessionEpoch,
    /// Current session this node is following, if any (enables sticky incumbency).
    pub following: Option<SessionEpoch>,
    /// True if this message is a periodic leader heartbeat rather than a campaign vote.
    pub is_heartbeat: bool,
}

impl ElectionBallot {
    /// Total ordering key used when no sticky majority incumbent exists:
    /// `(clock, seniority, commands_seen, leader_id)`.
    pub fn tie_break_key(&self) -> (u64, i64, u64, &str) {
        (
            self.clock,
            self.seniority,
            self.commands_seen,
            self.proposed_session.leader_id.as_str(),
        )
    }
}

/// Result of resolving an election round.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElectionOutcome {
    /// Winning session epoch.
    pub session: SessionEpoch,
    /// Whether leadership changed relative to the caller's previous session.
    pub leader_changed: bool,
    /// True when the incumbent was preserved via sticky majority rule.
    pub preserved_incumbent: bool,
    /// Number of distinct nodes that participated in the round.
    pub participants: usize,
}

/// Resolve an election round from all received `ballots`.
///
/// Deduplicates ballots by `proposed_session.leader_id` (keeping the latest
/// ballot per node). If a strict majority (`2 * count > participants`) of
/// participants follow an incumbent session whose leader is participating in
/// the round and proposing that session, the incumbent is preserved to avoid
/// disrupting active serving/training jobs. Otherwise the highest-ranked
/// candidate wins.
pub fn choose_leader(
    ballots: &[ElectionBallot],
    previous_session: Option<&SessionEpoch>,
) -> Option<ElectionOutcome> {
    if ballots.is_empty() {
        return None;
    }

    // Keep the highest-clock ballot per distinct node.
    let mut latest: BTreeMap<&str, &ElectionBallot> = BTreeMap::new();
    for ballot in ballots {
        let node = ballot.proposed_session.leader_id.as_str();
        latest
            .entry(node)
            .and_modify(|existing| {
                if ballot.tie_break_key() >= existing.tie_break_key() {
                    *existing = ballot;
                }
            })
            .or_insert(ballot);
    }

    let participants = latest.len();

    // Count followers per active session.
    let mut follow_counts: BTreeMap<&SessionEpoch, usize> = BTreeMap::new();
    for ballot in latest.values() {
        if let Some(ref sess) = ballot.following {
            *follow_counts.entry(sess).or_insert(0) += 1;
        }
    }

    if let Some((&top_session, &followers)) = follow_counts.iter().max_by_key(|(_, c)| **c)
        && 2 * followers > participants
        && let Some(incumbent) = latest.get(top_session.leader_id.as_str())
        && incumbent.seniority >= 0
        && incumbent.proposed_session == *top_session
    {
        let leader_changed = previous_session != Some(&incumbent.proposed_session);
        return Some(ElectionOutcome {
            session: incumbent.proposed_session.clone(),
            leader_changed,
            preserved_incumbent: true,
            participants,
        });
    }

    // Worker-only nodes (`seniority < 0`) participate in follower counts but are
    // ineligible to become cluster leader.
    let winner = latest
        .values()
        .copied()
        .filter(|b| b.seniority >= 0)
        .max_by(|a, b| a.tie_break_key().cmp(&b.tie_break_key()))?;

    let leader_changed = previous_session != Some(&winner.proposed_session);
    Some(ElectionOutcome {
        session: winner.proposed_session.clone(),
        leader_changed,
        preserved_incumbent: false,
        participants,
    })
}

/// Membership transition fed into [`SleepWakeHold`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MembershipEvent {
    /// Local host detected a sleep/freeze stall and is reconnecting its links.
    LocalResuming,
    /// Local host finished reconnecting after a stall.
    LocalResumeComplete,
    /// A peer became reachable/alive.
    PeerAlive(String),
    /// A peer dropped out of alive state.
    PeerLost(String),
    /// A peer is wedged (transport up, application silent — handled by silence timeout).
    PeerWedged(String),
}

/// Holds back transient peer-loss election triggers while the local Mac is
/// waking from sleep or recovering from a process stall.
#[derive(Debug, Clone)]
pub struct SleepWakeHold {
    resuming: bool,
    deferred_losses: BTreeSet<String>,
    stall_threshold: Duration,
}

impl SleepWakeHold {
    /// Create a new hold guard with `stall_threshold`.
    pub fn new(stall_threshold: Duration) -> Self {
        Self {
            resuming: false,
            deferred_losses: BTreeSet::new(),
            stall_threshold,
        }
    }

    /// True if the local node is currently in the post-sleep resuming window.
    pub fn is_resuming(&self) -> bool {
        self.resuming
    }

    /// Check whether a measured sleep/tick delta exceeded the stall threshold,
    /// indicating the local Mac slept or was paused.
    pub fn detect_local_stall(&mut self, expected: Duration, observed: Duration) -> bool {
        let overshoot = observed.saturating_sub(expected);
        if overshoot >= self.stall_threshold {
            self.resuming = true;
            true
        } else {
            false
        }
    }

    /// Process a [`MembershipEvent`] and return `true` if the caller should
    /// initiate a new election round now.
    pub fn on_event(&mut self, event: MembershipEvent) -> bool {
        match event {
            MembershipEvent::LocalResuming => {
                self.resuming = true;
                false
            }
            MembershipEvent::LocalResumeComplete => {
                self.resuming = false;
                let any_still_lost = !self.deferred_losses.is_empty();
                self.deferred_losses.clear();
                any_still_lost
            }
            MembershipEvent::PeerWedged(_) => {
                // Wedged peers are handled via LEADER_SILENCE_TIMEOUT, not immediate churn.
                false
            }
            MembershipEvent::PeerLost(peer) => {
                if self.resuming {
                    self.deferred_losses.insert(peer);
                    false
                } else {
                    true
                }
            }
            MembershipEvent::PeerAlive(peer) => {
                if self.resuming && self.deferred_losses.remove(&peer) {
                    // Peer came back during resume; its transient drop never counted.
                    false
                } else {
                    !self.resuming
                }
            }
        }
    }
}

impl Default for SleepWakeHold {
    fn default() -> Self {
        Self::new(DEFAULT_STALL_THRESHOLD)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ballot(
        node: &str,
        clock: u64,
        seniority: i64,
        commands: u64,
        following: Option<SessionEpoch>,
    ) -> ElectionBallot {
        ElectionBallot {
            clock,
            seniority,
            commands_seen: commands,
            proposed_session: SessionEpoch {
                leader_id: node.to_owned(),
                election_clock: clock,
            },
            following,
            is_heartbeat: false,
        }
    }

    #[test]
    fn sticky_majority_prevents_waking_senior_node_from_disrupting_cluster() {
        let active = SessionEpoch {
            leader_id: "studio-b".to_owned(),
            election_clock: 2,
        };
        // studio-a has much higher seniority (100) after waking from sleep,
        // but studio-b and studio-c (2/3 majority) follow studio-b.
        let ballots = vec![
            ballot("studio-a", 2, 100, 50, None),
            ballot("studio-b", 2, 10, 60, Some(active.clone())),
            ballot("studio-c", 2, 10, 60, Some(active.clone())),
        ];
        let outcome = choose_leader(&ballots, Some(&active)).unwrap();
        assert_eq!(outcome.session, active);
        assert!(outcome.preserved_incumbent);
        assert!(!outcome.leader_changed);
        assert_eq!(outcome.participants, 3);
    }

    #[test]
    fn without_majority_highest_seniority_and_log_progress_wins() {
        let ballots = vec![
            ballot("mac-1", 3, 5, 10, None),
            ballot("mac-2", 3, 5, 25, None),
            ballot("worker-only", 3, -1, 100, None),
        ];
        let outcome = choose_leader(&ballots, None).unwrap();
        assert_eq!(outcome.session.leader_id, "mac-2");
        assert!(!outcome.preserved_incumbent);
        assert!(outcome.leader_changed);
    }

    #[test]
    fn sleep_wake_hold_suppresses_transient_peer_drops() {
        let mut hold = SleepWakeHold::default();
        assert!(hold.detect_local_stall(Duration::from_secs(5), Duration::from_secs(20)));
        assert!(hold.is_resuming());

        // Peer drops while waking, then reconnects before resume finishes.
        assert!(!hold.on_event(MembershipEvent::PeerLost("peer-1".into())));
        assert!(!hold.on_event(MembershipEvent::PeerAlive("peer-1".into())));
        assert!(!hold.on_event(MembershipEvent::LocalResumeComplete));
        assert!(!hold.is_resuming());

        // A peer that genuinely stays lost after resume triggers one election.
        assert!(!hold.on_event(MembershipEvent::LocalResuming));
        assert!(!hold.on_event(MembershipEvent::PeerLost("peer-2".into())));
        assert!(hold.on_event(MembershipEvent::LocalResumeComplete));

        // Normal operation: immediate trigger on peer loss, never on wedged.
        assert!(!hold.on_event(MembershipEvent::PeerWedged("peer-3".into())));
        assert!(hold.on_event(MembershipEvent::PeerLost("peer-3".into())));
    }
}
