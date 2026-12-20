//! `pmetal cluster up` — advertise node via mDNS and hold cluster ring open.

use crate::{FieldError, JobFields};
use pmetal_core_derive::JobSpec;
use serde::{Deserialize, Serialize};

/// Spec for `pmetal cluster up`.
#[derive(Debug, Clone, Serialize, Deserialize, JobSpec)]
#[spec(kind = "ClusterUp", subcommand = "cluster", verb = "up")]
#[serde(rename_all = "snake_case")]
pub struct ClusterUpSpec {
    #[job(
        label = "Gradient Port",
        group = "Network",
        argv = "--gradient-port",
        min = 1,
        max = 65535,
        default_int = 52416
    )]
    #[serde(default = "default_gradient_port")]
    pub gradient_port: u16,

    #[job(
        label = "Discovery Port",
        group = "Network",
        argv = "--discovery-port",
        min = 1,
        max = 65535,
        default_int = 52415
    )]
    #[serde(default = "default_discovery_port")]
    pub discovery_port: u16,

    #[job(
        label = "Min Peers",
        group = "Cluster",
        argv = "--min-peers",
        min = 1,
        max = 64,
        default_int = 1
    )]
    #[serde(default = "default_min_peers")]
    pub min_peers: usize,

    #[job(
        label = "Timeout (s)",
        group = "Cluster",
        argv = "--timeout",
        min = 1,
        max = 3600,
        default_int = 60
    )]
    #[serde(default = "default_timeout")]
    pub timeout: u64,

    #[job(
        label = "Status Interval (s)",
        group = "Cluster",
        argv = "--status-interval",
        min = 1,
        max = 3600,
        default_int = 10
    )]
    #[serde(default = "default_status_interval")]
    pub status_interval: u64,
}

impl Default for ClusterUpSpec {
    fn default() -> Self {
        Self {
            gradient_port: default_gradient_port(),
            discovery_port: default_discovery_port(),
            min_peers: default_min_peers(),
            timeout: default_timeout(),
            status_interval: default_status_interval(),
        }
    }
}

impl ClusterUpSpec {
    pub fn normalize(&mut self) -> Result<(), Vec<FieldError>> {
        let errs = self.validate_descriptors();
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }
}

fn default_gradient_port() -> u16 {
    52416
}

fn default_discovery_port() -> u16 {
    52415
}

fn default_min_peers() -> usize {
    1
}

fn default_timeout() -> u64 {
    60
}

fn default_status_interval() -> u64 {
    10
}
