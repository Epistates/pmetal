//! Allocation counts for the exact Hub file selector used by pmetal-hub.
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hint::black_box;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

#[path = "../../crates/pmetal-hub/src/select_plan.rs"]
mod select_plan;
use select_plan::{
    RepoFile, SelectPlanError, SelectedWeights, WeightFormat, gguf_quant_label, gguf_variants,
    index_files_to_read, is_ace_music_repo, is_safe_relative_path, plan_ace_music_model,
    plan_model,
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

struct RepoCase {
    label: String,
    files: Vec<RepoFile>,
    indexes: HashMap<String, Vec<String>>,
    format: WeightFormat,
    gguf_quant: Option<String>,
}

const ORACLE_SKIP_EXT: &[&str] = &[
    ".onnx",
    ".onnx_data",
    ".ot",
    ".msgpack",
    ".h5",
    ".keras",
    ".pb",
    ".tflite",
    ".mlmodel",
    ".ckpt",
    ".npz",
    ".npy",
    ".pkl",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".7z",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".mp4",
    ".mov",
    ".wav",
    ".mp3",
    ".flac",
    ".pdf",
    ".ipynb",
];

const ORACLE_SKIP_DIRS: &[&str] = &["onnx", "original", "openvino", "coreml", "assets"];
const ORACLE_MAX_AUX: u64 = 512 * 1024 * 1024;
const ORACLE_GGUF_PREF: &[&str] = &[
    "Q4_K_M", "Q5_K_M", "Q4_K_S", "Q5_K_S", "Q6_K", "Q4_K_XL", "Q5_K_XL", "IQ4_XS", "IQ4_NL",
    "Q3_K_M", "Q4_0", "Q8_0", "F16", "BF16",
];

fn oracle_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn oracle_dir(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(d, _)| d)
}

fn oracle_is_safe(path: &str) -> bool {
    if path.is_empty() {
        return false;
    }
    if path.bytes().any(|b| b == b'\\' || b == 0) {
        return false;
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
    }
    true
}

fn oracle_is_pt(name: &str) -> bool {
    name.ends_with(".bin")
        && (name.starts_with("pytorch_model")
            || name.starts_with("adapter_model")
            || name == "model.bin")
}

fn oracle_is_weight(path: &str) -> bool {
    let n = oracle_name(path);
    n.ends_with(".safetensors")
        || n.ends_with(".gguf")
        || oracle_is_pt(n)
        || n.ends_with(".pth")
        || n.ends_with(".pt")
}

fn oracle_wanted_aux(f: &RepoFile) -> bool {
    let n = oracle_name(&f.path);
    if n.starts_with('.') || oracle_is_weight(&f.path) || n.ends_with(".bin") {
        return false;
    }
    if oracle_dir(&f.path)
        .split('/')
        .any(|d| ORACLE_SKIP_DIRS.contains(&d))
    {
        return false;
    }
    let lo = n.to_ascii_lowercase();
    if ORACLE_SKIP_EXT.iter().any(|e| lo.ends_with(e)) {
        return false;
    }
    f.size <= ORACLE_MAX_AUX
}

fn oracle_quant_token(tok: &str) -> bool {
    if matches!(tok, "F32" | "F16" | "BF16" | "MXFP4" | "NVFP4") {
        return true;
    }
    for prefix in ["IQ", "TQ", "Q"] {
        if let Some(rest) = tok.strip_prefix(prefix) {
            let mut it = rest.bytes();
            return it.next().is_some_and(|b| b.is_ascii_digit())
                && rest
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
        }
    }
    false
}

fn oracle_quant_label(name: &str) -> Option<String> {
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    stem.to_ascii_uppercase()
        .split(['-', '.', ' '])
        .rev()
        .find(|t| oracle_quant_token(t))
        .map(str::to_owned)
}

fn oracle_shard_parts(stem: &str) -> Option<(&str, u32, u32)> {
    let (head, count_s) = stem.rsplit_once("-of-")?;
    let (base, num_s) = head.rsplit_once('-')?;
    if num_s.is_empty() || num_s.len() != count_s.len() {
        return None;
    }
    if !num_s.bytes().all(|b| b.is_ascii_digit()) || !count_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((base, num_s.parse().ok()?, count_s.parse().ok()?))
}

fn oracle_gguf_variants(files: &[RepoFile]) -> Vec<(String, Vec<String>, u64)> {
    let mut groups: BTreeMap<(String, String), Vec<(u32, u32, &RepoFile)>> = BTreeMap::new();
    for f in files {
        let name = oracle_name(&f.path);
        let Some(stem) = name.strip_suffix(".gguf") else {
            continue;
        };
        let lo = name.to_ascii_lowercase();
        if lo.starts_with("mmproj") || lo.contains("imatrix") {
            continue;
        }
        let (base, no, cnt) = oracle_shard_parts(stem).unwrap_or((stem, 1, 1));
        groups
            .entry((oracle_dir(&f.path).to_owned(), base.to_owned()))
            .or_default()
            .push((no, cnt, f));
    }
    let mut out = Vec::new();
    for ((dir, base), mut shards) in groups {
        shards.sort_by_key(|x| x.0);
        let cnt = shards[0].1;
        if shards.len() as u32 != cnt {
            continue;
        }
        if !shards
            .iter()
            .enumerate()
            .all(|(i, x)| x.0 == i as u32 + 1 && x.1 == cnt)
        {
            continue;
        }
        let label = oracle_quant_label(&base)
            .or_else(|| {
                dir.split('/')
                    .filter(|s| !s.is_empty())
                    .rev()
                    .find_map(oracle_quant_label)
            })
            .unwrap_or_else(|| base.to_ascii_uppercase());
        let total: u64 = shards.iter().map(|x| x.2.size).sum();
        let paths = shards.into_iter().map(|x| x.2.path.clone()).collect();
        out.push((label, paths, total));
    }
    out.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    out
}

fn oracle_is_hybrid(files: &[RepoFile]) -> bool {
    let has_mi = files.iter().any(|f| f.path == "model_index.json");
    if !has_mi || oracle_gguf_variants(files).is_empty() {
        return false;
    }
    let top = files
        .iter()
        .any(|f| oracle_name(&f.path).ends_with(".safetensors") && !f.path.contains('/'));
    let sub = files
        .iter()
        .any(|f| oracle_name(&f.path).ends_with(".safetensors") && f.path.contains('/'));
    sub && !top
}

fn oracle_is_ace(files: &[RepoFile]) -> bool {
    files.iter().any(|f| f.path == "config.json")
        && files.iter().any(|f| f.path == "dit/weights.safetensors")
        && files
            .iter()
            .any(|f| f.path == "decoder/weights.safetensors")
        && files.iter().any(|f| {
            f.path
                .split('/')
                .next()
                .is_some_and(|t| t == "lm" || t.starts_with("lm-"))
                && oracle_name(&f.path).ends_with(".safetensors")
        })
}

fn oracle_index_files(files: &[RepoFile], fmt: WeightFormat) -> Vec<String> {
    let has_st = files
        .iter()
        .any(|f| oracle_name(&f.path).ends_with(".safetensors"));
    let has_gguf = !oracle_gguf_variants(files).is_empty();
    let hybrid = oracle_is_hybrid(files);
    let suffix = match fmt {
        WeightFormat::Safetensors => Some(".safetensors.index.json"),
        WeightFormat::PyTorch => Some(".bin.index.json"),
        WeightFormat::Gguf if hybrid => Some(".safetensors.index.json"),
        WeightFormat::Gguf => None,
        WeightFormat::Auto if has_st => Some(".safetensors.index.json"),
        WeightFormat::Auto if has_gguf => None,
        WeightFormat::Auto => Some(".bin.index.json"),
    };
    let Some(sfx) = suffix else {
        return Vec::new();
    };
    files
        .iter()
        .filter(|f| oracle_name(&f.path).ends_with(sfx))
        .map(|f| f.path.clone())
        .collect()
}

fn oracle_sharded(
    files: &[RepoFile],
    indexes: &HashMap<String, Vec<String>>,
    idx_suffix: &str,
    match_weight: impl Fn(&str) -> bool,
    selected: &mut BTreeMap<String, u64>,
) -> Result<(), &'static str> {
    let mut by_path = HashMap::new();
    for f in files {
        by_path.insert(f.path.as_str(), f.size);
    }
    let mut indexed_dirs = BTreeSet::new();
    for f in files {
        if !oracle_name(&f.path).ends_with(idx_suffix) {
            continue;
        }
        let Some(shards) = indexes.get(&f.path) else {
            return Err("missing_index");
        };
        let d = oracle_dir(&f.path);
        indexed_dirs.insert(d.to_owned());
        selected.insert(f.path.clone(), f.size);
        for s in shards {
            if !oracle_is_safe(s) {
                return Err("unsafe_shard");
            }
            let full = if d.is_empty() {
                s.clone()
            } else {
                format!("{d}/{s}")
            };
            let Some(&sz) = by_path.get(full.as_str()) else {
                return Err("missing_shard");
            };
            selected.insert(full, sz);
        }
    }
    for f in files {
        if match_weight(oracle_name(&f.path)) && !indexed_dirs.contains(oracle_dir(&f.path)) {
            selected.insert(f.path.clone(), f.size);
        }
    }
    Ok(())
}

fn oracle_ace(
    files: &[RepoFile],
    preferred_lm: Option<&str>,
    include_drafter: bool,
) -> Result<(SelectedWeights, BTreeMap<String, u64>), &'static str> {
    let has_lm = |d: &str| {
        let pfx = format!("{d}/");
        files
            .iter()
            .any(|f| f.path.starts_with(&pfx) && oracle_name(&f.path).ends_with(".safetensors"))
    };
    let lm = if let Some(d) = preferred_lm {
        if has_lm(d) {
            d
        } else {
            return Err("missing_ace_lm");
        }
    } else if let Some(&d) = ["lm-mlx-4bit", "lm-mlx-8bit", "lm"]
        .iter()
        .find(|d| has_lm(d))
    {
        d
    } else {
        return Err("missing_ace_lm");
    };
    let lm_pfx = format!("{lm}/");
    let mut selected = BTreeMap::new();
    for f in files {
        let in_comp = f.path.starts_with("dit/")
            || f.path.starts_with("decoder/")
            || (include_drafter && f.path.starts_with("drafter/"))
            || f.path.starts_with(&lm_pfx)
            || (!f.path.contains('/') && oracle_name(&f.path) != ".gitattributes");
        if in_comp && (oracle_is_weight(&f.path) || oracle_wanted_aux(f)) {
            selected.insert(f.path.clone(), f.size);
        }
    }
    Ok((SelectedWeights::Safetensors, selected))
}

fn oracle_plan(case: &RepoCase) -> Result<(SelectedWeights, Vec<(String, u64)>), &'static str> {
    let files = &case.files;
    let has_st = files
        .iter()
        .any(|f| oracle_name(&f.path).ends_with(".safetensors"));
    let gguf = oracle_gguf_variants(files);
    let has_pt = files.iter().any(|f| oracle_is_pt(oracle_name(&f.path)));
    let hybrid = oracle_is_hybrid(files);
    let chosen = match case.format {
        WeightFormat::Auto if hybrid => WeightFormat::Gguf,
        WeightFormat::Auto if has_st => WeightFormat::Safetensors,
        WeightFormat::Auto if !gguf.is_empty() => WeightFormat::Gguf,
        WeightFormat::Auto if has_pt => WeightFormat::PyTorch,
        WeightFormat::Auto => return Err("no_weights"),
        other => other,
    };
    if chosen == WeightFormat::Safetensors && oracle_is_ace(files) {
        let (w, map) = oracle_ace(files, None, true)?;
        return Ok((w, map.into_iter().collect()));
    }
    let mut selected = BTreeMap::new();
    let weights = match chosen {
        WeightFormat::Safetensors => {
            if !has_st {
                return Err("no_weights");
            }
            oracle_sharded(
                files,
                &case.indexes,
                ".safetensors.index.json",
                |n| n.ends_with(".safetensors"),
                &mut selected,
            )?;
            SelectedWeights::Safetensors
        }
        WeightFormat::PyTorch => {
            if !has_pt {
                return Err("no_weights");
            }
            oracle_sharded(
                files,
                &case.indexes,
                ".bin.index.json",
                oracle_is_pt,
                &mut selected,
            )?;
            SelectedWeights::PyTorch
        }
        WeightFormat::Gguf => {
            if hybrid {
                oracle_sharded(
                    files,
                    &case.indexes,
                    ".safetensors.index.json",
                    |n| n.ends_with(".safetensors"),
                    &mut selected,
                )?;
            }
            if gguf.is_empty() {
                return Err("no_weights");
            }
            let picked = if let Some(q) = case.gguf_quant.as_deref() {
                let want = q.trim().to_ascii_uppercase();
                gguf.iter().find(|v| v.0 == want).ok_or("missing_quant")?
            } else {
                ORACLE_GGUF_PREF
                    .iter()
                    .find_map(|pref| gguf.iter().find(|v| v.0 == *pref))
                    .or_else(|| gguf.first())
                    .ok_or("no_weights")?
            };
            let sizes: HashMap<&str, u64> =
                files.iter().map(|f| (f.path.as_str(), f.size)).collect();
            for p in &picked.1 {
                selected.insert(p.clone(), sizes[p.as_str()]);
            }
            SelectedWeights::Gguf {
                quant: picked.0.clone(),
            }
        }
        WeightFormat::Auto => unreachable!(),
    };
    for f in files {
        if oracle_wanted_aux(f) {
            selected.entry(f.path.clone()).or_insert(f.size);
        }
    }
    Ok((weights, selected.into_iter().collect()))
}

fn push_noise_files(files: &mut Vec<RepoFile>, rng: &mut SplitMix64) {
    let aux = [
        ("config.json", 600 + rng.next_u64() % 4000),
        ("generation_config.json", 200),
        ("tokenizer.json", 2_000_000 + rng.next_u64() % 500_000),
        ("tokenizer_config.json", 1200),
        ("special_tokens_map.json", 400),
        ("vocab.txt", 230_000),
        ("README.md", 8000),
        (".gitattributes", 1200),
        (".DS_Store", 6148),
        ("onnx/model.onnx", 90_000_000),
        ("onnx/model.onnx_data", 180_000_000),
        ("openvino/openvino_model.xml", 250_000),
        ("coreml/model.mlmodel", 80_000_000),
        ("original/consolidated.00.pth", 500_000_000),
        ("assets/banner.PNG", 45_000),
        ("assets/sample.wav", 90_000),
        ("sample_preview.jpg", 32_000),
        ("notebook.ipynb", 14_000),
        ("archive.ZIP", 100_000),
        ("optimizer.bin", 40_000_000),
        ("training_args.bin", 4096),
        ("blob.dat", 600 * 1024 * 1024),
    ];
    for (p, sz) in aux {
        if rng.next_usize(10) < 8 || p == "config.json" || p == "tokenizer.json" {
            files.push(RepoFile::new(p, sz));
        }
    }
    // Shuffle slightly with Fisher-Yates so input order varies.
    let n = files.len();
    for i in (1..n).rev() {
        let j = rng.next_usize(i + 1);
        files.swap(i, j);
    }
}

fn build_cases(seed: u64) -> Vec<RepoCase> {
    let mut rng = SplitMix64(seed);
    let mut cases = Vec::with_capacity(128);
    let quants = [
        "Q2_K", "Q3_K_M", "Q4_0", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0", "IQ4_XS",
        "IQ4_NL", "Q4_K_XL", "F16", "BF16",
    ];
    let bad_shards = [
        "../victim.safetensors",
        "a/../../victim.safetensors",
        "/etc/passwd",
        "a//b.safetensors",
        "./model.safetensors",
        "a/./b.safetensors",
        "a\\b.safetensors",
        "a\0b.safetensors",
        "",
    ];

    for i in 0..128 {
        let mut files = Vec::new();
        let mut indexes = HashMap::new();
        let mut format = WeightFormat::Auto;
        let mut gguf_quant = None;
        let kind = i % 10;

        match kind {
            // Multi-format repo: Safetensors must beat GGUF and PyTorch in Auto.
            0 => {
                files.push(RepoFile::new("model.safetensors", 1_000_000 + i as u64));
                files.push(RepoFile::new("pytorch_model.bin", 1_100_000));
                files.push(RepoFile::new("model-Q4_K_M.gguf", 500_000));
                files.push(RepoFile::new("model-Q8_0.gguf", 900_000));
                files.push(RepoFile::new("1_Pooling/config.json", 190));
                files.push(RepoFile::new("modules.json", 349));
                files.push(RepoFile::new("2_Normalize/.gitkeep", 0));
                format = match i % 4 {
                    0 => WeightFormat::Auto,
                    1 => WeightFormat::Safetensors,
                    2 => WeightFormat::Gguf,
                    _ => WeightFormat::PyTorch,
                };
                if format == WeightFormat::Gguf && rng.next_usize(2) == 0 {
                    gguf_quant = Some("q8_0".to_owned());
                }
            }
            // Sharded safetensors with decoy layout and unindexed sibling dir.
            1 => {
                let n_shards = 2 + rng.next_usize(6);
                let mut shard_names = Vec::with_capacity(n_shards);
                for s in 1..=n_shards {
                    let nm = format!("model-{s:05}-of-{n_shards:05}.safetensors");
                    files.push(RepoFile::new(nm.clone(), 4_000_000_000 / n_shards as u64));
                    shard_names.push(nm);
                }
                files.push(RepoFile::new("consolidated.safetensors", 4_100_000_000));
                files.push(RepoFile::new("model.safetensors.index.json", 24_000));
                indexes.insert("model.safetensors.index.json".to_owned(), shard_names);
                files.push(RepoFile::new("vision/model.safetensors", 350_000_000));
                files.push(RepoFile::new("vision/config.json", 800));
            }
            // Multi-directory sharded safetensors.
            2 => {
                for comp in ["text_encoder", "unet"] {
                    let n_shards = 2 + rng.next_usize(4);
                    let mut names = Vec::with_capacity(n_shards);
                    for s in 1..=n_shards {
                        let nm =
                            format!("diffusion_pytorch_model-{s:05}-of-{n_shards:05}.safetensors");
                        files.push(RepoFile::new(
                            format!("{comp}/{nm}"),
                            1_200_000_000 / n_shards as u64,
                        ));
                        names.push(nm);
                    }
                    files.push(RepoFile::new(format!("{comp}/stray.safetensors"), 999));
                    let idx_path = format!("{comp}/diffusion_pytorch_model.safetensors.index.json");
                    files.push(RepoFile::new(idx_path.clone(), 12_000));
                    indexes.insert(idx_path, names);
                }
                format = if i % 3 == 0 {
                    WeightFormat::Safetensors
                } else {
                    WeightFormat::Auto
                };
            }
            // Multi-quant GGUF with split models, incomplete split, mmproj, imatrix.
            3 => {
                let count = 3 + rng.next_usize(6);
                let mut chosen_labels = Vec::new();
                for k in 0..count {
                    let q = quants[(i + k * 3) % quants.len()];
                    chosen_labels.push(q);
                    let base_sz = 300_000_000 + (k as u64) * 100_000_000;
                    if k == 0 {
                        // Split complete 3-part model.
                        for s in 1..=3 {
                            files.push(RepoFile::new(
                                format!("Qwen3-8B-{q}-{s:05}-of-00003.gguf"),
                                base_sz / 3,
                            ));
                        }
                    } else if k == 1 {
                        // Incomplete split (missing shard 2 of 3) must be skipped.
                        files.push(RepoFile::new(
                            format!("Qwen3-8B-{q}-00001-of-00003.gguf"),
                            base_sz / 3,
                        ));
                        files.push(RepoFile::new(
                            format!("Qwen3-8B-{q}-00003-of-00003.gguf"),
                            base_sz / 3,
                        ));
                    } else {
                        files.push(RepoFile::new(format!("Qwen3-8B-{q}.gguf"), base_sz));
                    }
                }
                files.push(RepoFile::new("mmproj-model-f16.gguf", 50_000_000));
                files.push(RepoFile::new("imatrix.gguf", 1_000_000));
                if i % 20 == 3 {
                    gguf_quant = Some("Q1_NONEXISTENT".to_owned());
                    format = WeightFormat::Gguf;
                } else if i % 2 == 0 {
                    gguf_quant = Some(chosen_labels[0].to_ascii_lowercase());
                }
            }
            // Directory-labelled GGUF variants + unrecognised name fallback.
            4 => {
                if i % 20 == 4 {
                    files.push(RepoFile::new("Qwen2.5-7B.gguf", 4_000_000_000));
                    files.push(RepoFile::new("Meta-Llama-3-8B.gguf", 5_000_000_000));
                } else {
                    files.push(RepoFile::new("Q4_K_M/model-00001-of-00002.gguf", 2_000_000));
                    files.push(RepoFile::new("Q4_K_M/model-00002-of-00002.gguf", 2_100_000));
                    files.push(RepoFile::new("BF16/model.gguf", 9_000_000));
                    files.push(RepoFile::new("UD-Q4_K_XL/model.gguf", 4_800_000));
                }
                format = WeightFormat::Gguf;
            }
            // PyTorch fallback (single or sharded).
            5 => {
                if i % 2 == 0 {
                    files.push(RepoFile::new("pytorch_model.bin", 900_000_000));
                    files.push(RepoFile::new("adapter_model.bin", 50_000_000));
                } else {
                    let mut names = Vec::new();
                    for s in 1..=3 {
                        let nm = format!("pytorch_model-{s:05}-of-00003.bin");
                        files.push(RepoFile::new(nm.clone(), 400_000_000));
                        names.push(nm);
                    }
                    files.push(RepoFile::new("pytorch_model.bin.index.json", 18_000));
                    indexes.insert("pytorch_model.bin.index.json".to_owned(), names);
                }
                format = if i % 4 == 0 {
                    WeightFormat::PyTorch
                } else {
                    WeightFormat::Auto
                };
            }
            // Hybrid diffusers GGUF with component safetensors + optional index.
            6 => {
                files.push(RepoFile::new("model_index.json", 450));
                files.push(RepoFile::new("transformer/config.json", 700));
                files.push(RepoFile::new("vae/config.json", 800));
                if i % 2 == 0 {
                    files.push(RepoFile::new(
                        "vae/diffusion_pytorch_model.safetensors",
                        168_000_000,
                    ));
                } else {
                    files.push(RepoFile::new(
                        "vae/diffusion_pytorch_model.safetensors.index.json",
                        1024,
                    ));
                    files.push(RepoFile::new(
                        "vae/diffusion_pytorch_model-00001-of-00001.safetensors",
                        168_000_000,
                    ));
                    files.push(RepoFile::new("vae/stray.safetensors", 100));
                    indexes.insert(
                        "vae/diffusion_pytorch_model.safetensors.index.json".to_owned(),
                        vec!["diffusion_pytorch_model-00001-of-00001.safetensors".to_owned()],
                    );
                }
                files.push(RepoFile::new("Model-Q8_0.gguf", 4_200_000_000));
                files.push(RepoFile::new("Model-Q4_K_M.gguf", 2_400_000_000));
                format = if i % 3 == 0 {
                    WeightFormat::Gguf
                } else {
                    WeightFormat::Auto
                };
            }
            // ACE-Music multi-component repo.
            7 => {
                files.push(RepoFile::new("decoder/config.json", 144));
                files.push(RepoFile::new("decoder/weights.safetensors", 724_000_000));
                files.push(RepoFile::new("dit/config.json", 2580));
                files.push(RepoFile::new("dit/weights.safetensors", 5_875_000_000));
                files.push(RepoFile::new("dit/tokenizer/tokenizer.json", 12_800_000));
                files.push(RepoFile::new("drafter/config.json", 1433));
                files.push(RepoFile::new("drafter/model.safetensors", 3_112_000_000));
                files.push(RepoFile::new("lm/config.json", 2671));
                files.push(RepoFile::new("lm/model.safetensors", 3_896_000_000));
                files.push(RepoFile::new("lm/loop/weights.safetensors", 8_397_000));
                files.push(RepoFile::new("lm-fp8/model.safetensors", 2_526_000_000));
                files.push(RepoFile::new("lm-int4/model.safetensors", 1_945_000_000));
                if i % 3 != 0 {
                    files.push(RepoFile::new("lm-mlx-4bit/config.json", 3094));
                    files.push(RepoFile::new(
                        "lm-mlx-4bit/model.safetensors",
                        1_096_000_000,
                    ));
                    files.push(RepoFile::new(
                        "lm-mlx-4bit/loop/weights.safetensors",
                        8_397_000,
                    ));
                }
                if i % 2 == 0 {
                    files.push(RepoFile::new("lm-mlx-8bit/config.json", 3094));
                    files.push(RepoFile::new(
                        "lm-mlx-8bit/model.safetensors",
                        2_070_000_000,
                    ));
                }
            }
            // Path-traversal / missing-shard / missing-index rejection cases.
            8 => {
                files.push(RepoFile::new("model.safetensors.index.json", 512));
                files.push(RepoFile::new("model-00001-of-00002.safetensors", 1000));
                let sub = (i / 10) % 3;
                if sub == 0 {
                    let bad = bad_shards[(i / 10) % bad_shards.len()];
                    indexes.insert(
                        "model.safetensors.index.json".to_owned(),
                        vec![
                            "model-00001-of-00002.safetensors".to_owned(),
                            bad.to_owned(),
                        ],
                    );
                } else if sub == 1 {
                    indexes.insert(
                        "model.safetensors.index.json".to_owned(),
                        vec![
                            "model-00001-of-00002.safetensors".to_owned(),
                            "model-00002-of-00002.safetensors".to_owned(),
                        ],
                    );
                }
                // sub == 2 leaves index absent from `indexes` -> MissingIndex error.
            }
            // No-weights repository (only configs/assets/ONNX).
            _ => {
                format = match i % 4 {
                    0 => WeightFormat::Auto,
                    1 => WeightFormat::Safetensors,
                    2 => WeightFormat::Gguf,
                    _ => WeightFormat::PyTorch,
                };
            }
        }

        push_noise_files(&mut files, &mut rng);
        cases.push(RepoCase {
            label: format!("seed_{seed}_case_{i}_kind_{kind}"),
            files,
            indexes,
            format,
            gguf_quant,
        });
    }
    cases
}

fn verify_err(kind: &str, err: &SelectPlanError, label: &str) {
    let ok = match (kind, err) {
        ("no_weights", SelectPlanError::NoWeights { .. }) => true,
        ("missing_index", SelectPlanError::MissingIndex { .. }) => true,
        ("unsafe_shard", SelectPlanError::UnsafeShardPath { .. }) => true,
        ("missing_shard", SelectPlanError::MissingShard { .. }) => true,
        ("missing_quant", SelectPlanError::MissingGgufQuant { .. }) => true,
        ("missing_ace_lm", SelectPlanError::MissingAceMusicLm { .. }) => true,
        _ => false,
    };
    assert!(ok, "{label}: expected {kind}, got {err:?}");
    assert!(!err.to_string().is_empty(), "{label}: empty error text");
}

fn run_round(seed: u64) -> usize {
    let cases = build_cases(seed);
    let mut score = 0usize;

    for case in &cases {
        let exp_idx = oracle_index_files(&case.files, case.format);
        let exp_plan = oracle_plan(case);
        let exp_variants = oracle_gguf_variants(&case.files);
        let exp_ace = oracle_is_ace(&case.files);

        // Measure index_files_to_read
        let before_live = LIVE.load(Relaxed);
        {
            let start = BYTES.load(Relaxed);
            let got = index_files_to_read(black_box(&case.files), black_box(case.format));
            score += BYTES.load(Relaxed) - start;
            assert_eq!(
                black_box(&got),
                &exp_idx,
                "{}: index_files_to_read",
                case.label
            );
        }
        assert_eq!(
            before_live,
            LIVE.load(Relaxed),
            "{}: live leak after index_files",
            case.label
        );

        // Measure gguf_variants
        let before_live = LIVE.load(Relaxed);
        {
            let start = BYTES.load(Relaxed);
            let got = gguf_variants(black_box(&case.files));
            score += BYTES.load(Relaxed) - start;
            assert_eq!(
                got.len(),
                exp_variants.len(),
                "{}: variant count",
                case.label
            );
            for (v, (eq, epaths, etotal)) in got.iter().zip(&exp_variants) {
                assert_eq!(&v.quant, eq, "{}: variant quant", case.label);
                assert_eq!(
                    v.total_bytes(),
                    *etotal,
                    "{}: variant total_bytes",
                    case.label
                );
                let gpaths: Vec<&str> = v.files.iter().map(|f| f.path.as_str()).collect();
                let e_refs: Vec<&str> = epaths.iter().map(String::as_str).collect();
                assert_eq!(gpaths, e_refs, "{}: variant files", case.label);
            }
        }
        assert_eq!(
            before_live,
            LIVE.load(Relaxed),
            "{}: live leak after gguf_variants",
            case.label
        );

        // Measure is_ace_music_repo
        let before_live = LIVE.load(Relaxed);
        {
            let start = BYTES.load(Relaxed);
            let got = is_ace_music_repo(black_box(&case.files));
            score += BYTES.load(Relaxed) - start;
            assert_eq!(black_box(got), exp_ace, "{}: is_ace_music_repo", case.label);
        }
        assert_eq!(
            before_live,
            LIVE.load(Relaxed),
            "{}: live leak after is_ace_music_repo",
            case.label
        );

        // Measure plan_model
        let before_live = LIVE.load(Relaxed);
        {
            let start = BYTES.load(Relaxed);
            let got = plan_model(
                black_box(&case.files),
                black_box(&case.indexes),
                black_box(case.format),
                black_box(case.gguf_quant.as_deref()),
            );
            score += BYTES.load(Relaxed) - start;
            match (got, &exp_plan) {
                (Ok(plan), Ok((ew, efiles))) => {
                    assert_eq!(&plan.weights, ew, "{}: weights", case.label);
                    let gfiles: Vec<(String, u64)> = plan
                        .files
                        .iter()
                        .map(|f| (f.path.clone(), f.size))
                        .collect();
                    assert_eq!(&gfiles, efiles, "{}: files", case.label);
                    let etotal: u64 = efiles.iter().map(|x| x.1).sum();
                    assert_eq!(plan.total_bytes(), etotal, "{}: total_bytes", case.label);
                    let eweights = efiles.iter().filter(|(p, _)| oracle_is_weight(p)).count();
                    assert_eq!(
                        plan.weight_files().count(),
                        eweights,
                        "{}: weight_files count",
                        case.label
                    );
                }
                (Err(err), Err(kind)) => verify_err(kind, &err, &case.label),
                (Ok(plan), Err(kind)) => {
                    panic!(
                        "{}: expected error {kind}, got Ok({:?})",
                        case.label, plan.weights
                    );
                }
                (Err(err), Ok(_)) => {
                    panic!("{}: expected Ok, got Err({err})", case.label);
                }
            }
        }
        assert_eq!(
            before_live,
            LIVE.load(Relaxed),
            "{}: live leak after plan_model",
            case.label
        );

        // Measure explicit ACE-Music planning (no drafter / explicit variant / missing variant).
        if exp_ace {
            for pref in [None, Some("lm-mlx-8bit"), Some("lm-missing")] {
                let exp = oracle_ace(&case.files, pref, false);
                let before_live = LIVE.load(Relaxed);
                let start = BYTES.load(Relaxed);
                let got =
                    plan_ace_music_model(black_box(&case.files), black_box(pref), black_box(false));
                score += BYTES.load(Relaxed) - start;
                match (got, &exp) {
                    (Ok(plan), Ok((ew, emap))) => {
                        assert_eq!(&plan.weights, ew, "{}: ace weights", case.label);
                        let gfiles: BTreeMap<String, u64> = plan
                            .files
                            .iter()
                            .map(|f| (f.path.clone(), f.size))
                            .collect();
                        assert_eq!(&gfiles, emap, "{}: ace files", case.label);
                    }
                    (Err(err), Err(kind)) => verify_err(kind, &err, &case.label),
                    other => panic!("{}: ace mismatch for {pref:?}: {other:?}", case.label),
                }
                assert_eq!(
                    before_live,
                    LIVE.load(Relaxed),
                    "{}: live leak after ace plan",
                    case.label
                );
            }
        }
    }

    // Direct path-traversal checks through both is_safe_relative_path and plan_model.
    let traversal_files = [
        RepoFile::new("model.safetensors.index.json", 512),
        RepoFile::new("model-00001-of-00002.safetensors", 1000),
    ];
    let before_live = LIVE.load(Relaxed);
    for (p, expected) in [
        ("model.safetensors", true),
        ("text/model-00001.safetensors", true),
        ("a.b/c", true),
        ("", false),
        ("/etc/passwd", false),
        ("../x", false),
        ("a/../../x", false),
        ("a//b", false),
        ("./a", false),
        ("a/.", false),
        ("a\\b", false),
        ("a\0b", false),
    ] {
        let start = BYTES.load(Relaxed);
        let got = is_safe_relative_path(black_box(p));
        score += BYTES.load(Relaxed) - start;
        assert_eq!(got, expected, "is_safe_relative_path({p:?})");
        if !expected {
            let indexes = HashMap::from([(
                "model.safetensors.index.json".to_owned(),
                vec![p.to_owned()],
            )]);
            let start = BYTES.load(Relaxed);
            let res = plan_model(
                black_box(&traversal_files),
                black_box(&indexes),
                WeightFormat::Safetensors,
                None,
            );
            score += BYTES.load(Relaxed) - start;
            let err = res.expect_err("unsafe shard must be rejected");
            verify_err("unsafe_shard", &err, p);
        }
    }
    for (name, expected) in [
        ("Qwen3-0.6B-Q4_K_M.gguf", Some("Q4_K_M")),
        ("Qwen3-0.6B-UD-Q4_K_XL.gguf", Some("Q4_K_XL")),
        ("gemma-3-1b-it-IQ4_XS.gguf", Some("IQ4_XS")),
        ("Qwen3-0.6B-BF16.gguf", Some("BF16")),
        ("llama-2-7b.Q5_K_S.gguf", Some("Q5_K_S")),
        ("model-f16.gguf", Some("F16")),
        ("model-MXFP4.gguf", Some("MXFP4")),
        ("Meta-Llama-3-8B.gguf", None),
        ("Qwen2.5-7B.gguf", None),
    ] {
        let start = BYTES.load(Relaxed);
        let got = gguf_quant_label(black_box(name));
        score += BYTES.load(Relaxed) - start;
        assert_eq!(got.as_deref(), expected, "gguf_quant_label({name:?})");
    }
    assert_eq!(
        before_live,
        LIVE.load(Relaxed),
        "live leak after helper checks"
    );

    score
}

fn main() {
    let score = run_round(0x5eed_cafe_1234_5678) + run_round(0xa1b2_c3d4_e5f6_0708);
    println!("{{\"score\":{score}}}");
}
