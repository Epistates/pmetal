//! Count requested heap bytes across 20 heterogeneous cluster DP instances
//! (`L=4..80`, `N=1..8`) in `assign_layers`, verified against an exhaustive
//! brute-force oracle for small instances (`L<=12`, `N<=4`) and an independent
//! DP optimality oracle for larger instances.
use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt;
use std::hint::black_box;
use std::ops::Range;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

mod error {
    use super::fmt;

    #[derive(Debug)]
    #[allow(dead_code)]
    pub enum DistributedError {
        Config(String),
    }

    impl fmt::Display for DistributedError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Config(msg) => write!(f, "Configuration error: {msg}"),
            }
        }
    }

    impl std::error::Error for DistributedError {}

    pub type DistributedResult<T> = Result<T, DistributedError>;
}

#[path = "../../crates/pmetal-distributed/src/apportion.rs"]
mod apportion;

#[path = "../../crates/pmetal-distributed/src/layer_assignment.rs"]
mod layer_assignment;

use layer_assignment::{
    LayerProblem, StageNode, assign_layers, assign_layers_proportional, best_ring_order,
};

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static MEMORY: Counter = Counter;

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BYTES.fetch_add(size, Relaxed);
        LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn oracle_feasible(problem: &LayerProblem<'_>, ranges: &[Range<usize>]) -> bool {
    let n = problem.nodes.len();
    let layers = problem.layer_bytes.len();
    if ranges.len() != n || n == 0 {
        return false;
    }
    if ranges[0].start != 0 || ranges[n - 1].end != layers {
        return false;
    }
    for s in 0..n {
        let r = &ranges[s];
        if r.start >= r.end || r.end > layers {
            return false;
        }
        if s > 0 && ranges[s - 1].end != r.start {
            return false;
        }
        let mut need: u128 = problem.layer_bytes[r.clone()]
            .iter()
            .map(|&b| u128::from(b))
            .sum();
        if s == 0 {
            need += u128::from(problem.first_stage_bytes);
        }
        if s == n - 1 {
            need += u128::from(problem.last_stage_bytes);
        }
        if need > u128::from(problem.nodes[s].available_ram) {
            return false;
        }
    }
    true
}

fn oracle_score(problem: &LayerProblem<'_>, ranges: &[Range<usize>]) -> (f64, f64) {
    let mut slowest = 0.0f64;
    let mut sum_sq = 0.0f64;
    for (s, r) in ranges.iter().enumerate() {
        let stage_cost: f64 = match problem.layer_cost {
            Some(c) => c[r.clone()].iter().sum(),
            None => r.len() as f64,
        };
        let t = stage_cost / problem.nodes[s].speed;
        if t > slowest {
            slowest = t;
        }
        sum_sq += t * t;
    }
    (slowest, sum_sq)
}

fn oracle_better(a: (f64, f64), b: (f64, f64)) -> bool {
    let eps = 1e-12 * a.0.abs().max(b.0.abs()).max(1.0);
    if (a.0 - b.0).abs() > eps {
        a.0 < b.0
    } else {
        a.1 < b.1 - 1e-12 * a.1.abs().max(b.1.abs()).max(1.0)
    }
}

fn oracle_bruteforce(problem: &LayerProblem<'_>) -> Option<(f64, f64)> {
    fn go(
        problem: &LayerProblem<'_>,
        start: usize,
        left: usize,
        acc: &mut Vec<Range<usize>>,
        best: &mut Option<(f64, f64)>,
    ) {
        let layers = problem.layer_bytes.len();
        if left == 1 {
            acc.push(start..layers);
            if oracle_feasible(problem, acc) {
                let s = oracle_score(problem, acc);
                if best.is_none_or(|cur| oracle_better(s, cur)) {
                    *best = Some(s);
                }
            }
            acc.pop();
            return;
        }
        for end in start + 1..=layers - (left - 1) {
            acc.push(start..end);
            go(problem, end, left - 1, acc, best);
            acc.pop();
        }
    }
    let mut acc = Vec::with_capacity(problem.nodes.len());
    let mut best = None;
    go(problem, 0, problem.nodes.len(), &mut acc, &mut best);
    best
}

fn oracle_dp(problem: &LayerProblem<'_>) -> Option<(f64, f64)> {
    let n = problem.nodes.len();
    let layers = problem.layer_bytes.len();
    let stride = layers + 1;
    let mut p_bytes = vec![0u128; stride];
    let mut p_cost = vec![0.0f64; stride];
    for l in 0..layers {
        p_bytes[l + 1] = p_bytes[l] + u128::from(problem.layer_bytes[l]);
        p_cost[l + 1] = p_cost[l] + problem.layer_cost.map_or(1.0, |c| c[l]);
    }

    let mut dp: Vec<Option<(f64, f64)>> = vec![None; n * stride];
    for l in 1..=layers {
        let mut need = p_bytes[l] + u128::from(problem.first_stage_bytes);
        if n == 1 {
            need += u128::from(problem.last_stage_bytes);
        }
        if need <= u128::from(problem.nodes[0].available_ram) {
            let t = p_cost[l] / problem.nodes[0].speed;
            dp[l] = Some((t, t * t));
        }
    }
    for s in 1..n {
        for l in (s + 1)..=layers {
            let mut cur_best: Option<(f64, f64)> = None;
            for k in s..l {
                let Some(prev) = dp[(s - 1) * stride + k] else {
                    continue;
                };
                let mut need = p_bytes[l] - p_bytes[k];
                if s == n - 1 {
                    need += u128::from(problem.last_stage_bytes);
                }
                if need > u128::from(problem.nodes[s].available_ram) {
                    continue;
                }
                let t = (p_cost[l] - p_cost[k]) / problem.nodes[s].speed;
                let cand = (prev.0.max(t), prev.1 + t * t);
                if cur_best.is_none_or(|b| oracle_better(cand, b)) {
                    cur_best = Some(cand);
                }
            }
            dp[s * stride + l] = cur_best;
        }
    }
    dp[(n - 1) * stride + layers]
}

fn check_candidate(problem: &LayerProblem<'_>, got: &[Range<usize>], label: &str) {
    assert!(
        oracle_feasible(problem, got),
        "{label}: infeasible or non-contiguous partition: {got:?}"
    );
    let got_score = oracle_score(problem, got);
    let opt = if problem.layer_bytes.len() <= 12 && problem.nodes.len() <= 4 {
        oracle_bruteforce(problem)
    } else {
        oracle_dp(problem)
    }
    .expect("constructed instance must have a feasible optimum");

    let max_tol = 1e-9 * opt.0.abs().max(got_score.0.abs()).max(1.0);
    assert!(
        got_score.0 <= opt.0 + max_tol,
        "{label}: suboptimal slowest stage {} > {}",
        got_score.0,
        opt.0
    );
    if (got_score.0 - opt.0).abs() <= max_tol {
        let sq_tol = 1e-9 * opt.1.abs().max(got_score.1.abs()).max(1.0);
        assert!(
            got_score.1 <= opt.1 + sq_tol,
            "{label}: suboptimal evenness sum_sq {} > {}",
            got_score.1,
            opt.1
        );
    }
}

struct OwnedProblem {
    layer_bytes: Vec<u64>,
    layer_cost: Option<Vec<f64>>,
    first_stage_bytes: u64,
    last_stage_bytes: u64,
    nodes: Vec<StageNode>,
}

impl OwnedProblem {
    fn borrow(&self) -> LayerProblem<'_> {
        LayerProblem {
            layer_bytes: &self.layer_bytes,
            layer_cost: self.layer_cost.as_deref(),
            first_stage_bytes: self.first_stage_bytes,
            last_stage_bytes: self.last_stage_bytes,
            nodes: &self.nodes,
        }
    }
}

fn build_instances(seed: u64) -> Vec<OwnedProblem> {
    let mut rng = SplitMix64(seed);
    // 20 heterogeneous cluster instances spanning L=4..80, N=1..8:
    // first 8 satisfy L<=12 && N<=4 for exhaustive brute-force verification;
    // remaining 12 cover L=16..80, N=2..8 verified against an independent DP oracle.
    let specs: [(usize, usize, bool, bool); 20] = [
        (4, 1, false, false),
        (4, 4, true, true),
        (6, 2, true, true),
        (7, 3, false, true),
        (8, 3, true, false),
        (10, 4, true, true),
        (11, 3, false, true),
        (12, 4, true, true),
        (16, 2, true, true),
        (20, 3, false, false),
        (24, 4, true, true),
        (28, 5, true, false),
        (32, 4, false, true),
        (36, 6, true, true),
        (40, 5, true, false),
        (48, 8, true, true),
        (56, 7, false, true),
        (64, 8, true, true),
        (72, 6, true, false),
        (80, 8, true, true),
    ];

    let speeds = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0];
    let mut out = Vec::with_capacity(specs.len());
    for (layers, n, has_cost, has_endpoints) in specs {
        let layer_bytes: Vec<u64> = (0..layers)
            .map(|_| 100 + (rng.next_u64() % 400))
            .collect();
        let layer_cost = if has_cost {
            Some(
                (0..layers)
                    .map(|_| 0.5 + (rng.next_usize(16) as f64) * 0.25)
                    .collect(),
            )
        } else {
            None
        };
        let first_stage_bytes = if has_endpoints {
            150 + (rng.next_u64() % 350)
        } else {
            0
        };
        let last_stage_bytes = if has_endpoints {
            150 + (rng.next_u64() % 350)
        } else {
            0
        };

        // Construct a guaranteed-feasible witness split, then add mixed tight/loose headroom.
        let mut cuts = Vec::with_capacity(n + 1);
        cuts.push(0usize);
        for s in 1..n {
            let remaining_nodes = n - s;
            let prev = *cuts.last().expect("non-empty");
            let min_end = prev + 1;
            let max_end = layers - remaining_nodes;
            let pick = min_end + rng.next_usize(max_end - min_end + 1);
            cuts.push(pick);
        }
        cuts.push(layers);

        let mut nodes = Vec::with_capacity(n);
        for s in 0..n {
            let mut need: u64 = layer_bytes[cuts[s]..cuts[s + 1]].iter().sum();
            if s == 0 {
                need += first_stage_bytes;
            }
            if s == n - 1 {
                need += last_stage_bytes;
            }
            let slack = if rng.next_usize(3) == 0 {
                rng.next_u64() % 80
            } else {
                200 + (rng.next_u64() % 2_400)
            };
            let speed = speeds[rng.next_usize(speeds.len())];
            nodes.push(StageNode {
                available_ram: need + slack,
                speed,
            });
        }
        out.push(OwnedProblem {
            layer_bytes,
            layer_cost,
            first_stage_bytes,
            last_stage_bytes,
            nodes,
        });
    }
    out
}

fn check_edge_cases() {
    // u128 overflow guard: two layers sum to u64::MAX + 199 (wraps to 198 in u64).
    let half_plus = u64::MAX / 2 + 100;
    let big_bytes = [half_plus, half_plus, 10];
    let big_nodes = [
        StageNode {
            available_ram: u64::MAX,
            speed: 1.0,
        },
        StageNode {
            available_ram: u64::MAX,
            speed: 1.0,
        },
    ];
    let big_prob = LayerProblem {
        layer_bytes: &big_bytes,
        layer_cost: None,
        first_stage_bytes: 0,
        last_stage_bytes: 0,
        nodes: &big_nodes,
    };
    let got = assign_layers(&big_prob).expect("u128 split must succeed");
    assert_eq!(got, vec![0..1, 1..3], "u64 wrapping bypassed RAM limit");

    // u128 endpoint overflow guard: first_stage_bytes + layer 0 exceeds u64::MAX.
    let ep_bytes = [u64::MAX - 5, 1];
    let ep_nodes = [
        StageNode {
            available_ram: u64::MAX,
            speed: 1.0,
        },
        StageNode {
            available_ram: 100,
            speed: 1.0,
        },
    ];
    assert!(
        assign_layers(&LayerProblem {
            layer_bytes: &ep_bytes,
            layer_cost: None,
            first_stage_bytes: 10,
            last_stage_bytes: 0,
            nodes: &ep_nodes,
        })
        .is_err()
    );

    // Invalid configuration rejection.
    let ok_nodes = [
        StageNode {
            available_ram: 100,
            speed: 1.0,
        },
        StageNode {
            available_ram: 100,
            speed: 1.0,
        },
    ];
    let ok_bytes = [10u64, 10, 10, 10];
    assert!(
        assign_layers(&LayerProblem {
            layer_bytes: &ok_bytes,
            layer_cost: None,
            first_stage_bytes: 0,
            last_stage_bytes: 0,
            nodes: &[],
        })
        .is_err()
    );
    assert!(
        assign_layers(&LayerProblem {
            layer_bytes: &ok_bytes[..1],
            layer_cost: None,
            first_stage_bytes: 0,
            last_stage_bytes: 0,
            nodes: &ok_nodes,
        })
        .is_err()
    );
    assert!(
        assign_layers(&LayerProblem {
            layer_bytes: &ok_bytes,
            layer_cost: Some(&[1.0, -0.5, 1.0, 1.0]),
            first_stage_bytes: 0,
            last_stage_bytes: 0,
            nodes: &ok_nodes,
        })
        .is_err()
    );
    assert!(
        assign_layers(&LayerProblem {
            layer_bytes: &ok_bytes,
            layer_cost: Some(&[1.0, 1.0]),
            first_stage_bytes: 0,
            last_stage_bytes: 0,
            nodes: &ok_nodes,
        })
        .is_err()
    );
    assert!(
        assign_layers(&LayerProblem {
            layer_bytes: &ok_bytes,
            layer_cost: None,
            first_stage_bytes: 0,
            last_stage_bytes: 0,
            nodes: &[
                StageNode {
                    available_ram: 100,
                    speed: 0.0,
                },
                StageNode {
                    available_ram: 100,
                    speed: 1.0,
                },
            ],
        })
        .is_err()
    );
    assert!(
        assign_layers(&LayerProblem {
            layer_bytes: &ok_bytes,
            layer_cost: None,
            first_stage_bytes: 0,
            last_stage_bytes: 0,
            nodes: &[
                StageNode {
                    available_ram: 100,
                    speed: f64::NAN,
                },
                StageNode {
                    available_ram: 100,
                    speed: 1.0,
                },
            ],
        })
        .is_err()
    );
    assert!(
        assign_layers(&LayerProblem {
            layer_bytes: &ok_bytes,
            layer_cost: None,
            first_stage_bytes: 0,
            last_stage_bytes: 0,
            nodes: &[
                StageNode {
                    available_ram: 15,
                    speed: 1.0,
                },
                StageNode {
                    available_ram: 15,
                    speed: 1.0,
                },
            ],
        })
        .is_err()
    );

    // Proportional split & ring order sanity checks.
    assert_eq!(
        assign_layers_proportional(32, &[48_000, 16_000]).expect("proportional 3:1"),
        vec![0..24, 24..32]
    );
    assert!(assign_layers_proportional(4, &[]).is_err());
    assert!(assign_layers_proportional(1, &[10, 10]).is_err());

    let mut bw = vec![vec![1u64; 4]; 4];
    for &(a, b) in &[(0usize, 2usize), (2, 1), (1, 3), (3, 0)] {
        bw[a][b] = 100;
        bw[b][a] = 100;
    }
    let ring = best_ring_order(&bw).expect("ring order");
    let slowest = (0..4).map(|i| bw[ring[i]][ring[(i + 1) % 4]]).min().unwrap();
    assert_eq!(slowest, 100);
    assert!(best_ring_order(&[vec![1, 2], vec![3]]).is_err());
}

#[inline(never)]
fn run_pass(seed: u64) -> usize {
    let instances = build_instances(seed);
    let mut bytes = 0usize;
    for (idx, owned) in instances.iter().enumerate() {
        let problem = owned.borrow();
        let live_before = LIVE.load(Relaxed);
        let before = BYTES.load(Relaxed);
        let got = black_box(assign_layers(black_box(&problem))).expect("feasible instance");
        bytes += BYTES.load(Relaxed) - before;
        check_candidate(&problem, &got, &format!("seed={seed:#x} idx={idx}"));
        drop(got);
        let live_after = LIVE.load(Relaxed);
        assert_eq!(
            live_after, live_before,
            "heap leak detected at instance {idx}: before={live_before}, after={live_after}"
        );
    }
    bytes
}

fn main() {
    check_edge_cases();
    let mut bytes = run_pass(0x243f_6a88_85a3_08d3);
    bytes += run_pass(0x9e37_79b9_7f4a_7c15);
    println!("{{\"score\":{bytes}}}");
}
