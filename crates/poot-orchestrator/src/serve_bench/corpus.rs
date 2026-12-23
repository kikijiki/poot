//! Deterministic high-entropy non-repeating real-usage prompt corpus (`real-usage-v1`).
//!
//! Real persistent-server traffic consists of diverse prose, source code, structured queries, and multi-turn
//! dialogues with distinct prefixes and varied lengths (`512..8192` tokens). Repeating an 80-word vocabulary
//! or identical synthetic token IDs fails to exercise BPE tokenization, sparse host embedding tables
//! (`per_layer_token_embd`), prefix-cache eviction, and OS page-cache fault patterns.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

/// Canonical identifier recorded in `results.jsonl` for the real-usage serving prompt stream.
pub(crate) const REAL_USAGE_CORPUS_ID: &str = "real-usage-v1";

/// Default varied prompt length schedule (tokens) for `real-usage-serve`.
pub(crate) const DEFAULT_REAL_USAGE_PROMPT_LENGTHS: &[u32] = &[512, 1024, 2048, 4096, 8192];

/// OpenAI-compatible HTTP streaming endpoint driven by a serving scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ServeEndpoint {
    /// `POST /v1/completions` with a string `prompt`.
    Completions,
    /// `POST /v1/chat/completions` with multi-turn `messages`.
    ChatCompletions,
}

/// One role/content message in a `/v1/chat/completions` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ChatTurn {
    pub(crate) role: String,
    pub(crate) content: String,
}

/// Deterministic prompt payload ready to serialize into an OpenAI-compatible request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GeneratedPrompt {
    /// Raw text prompt for `/v1/completions`.
    Completion(String),
    /// Multi-turn conversation for `/v1/chat/completions`.
    Chat(Vec<ChatTurn>),
}

impl GeneratedPrompt {
    /// Flattened text view used for prefix uniqueness and n-gram entropy verification.
    pub(crate) fn flattened_text(&self) -> String {
        match self {
            Self::Completion(s) => s.clone(),
            Self::Chat(turns) => turns
                .iter()
                .map(|t| format!("{}: {}", t.role, t.content))
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

/// Portable, bit-exact SplitMix64 generator so prompts reproduce identically across architectures and Rust versions.
#[derive(Debug, Clone)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pick<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        let idx = (self.next_u64() as usize) % slice.len();
        &slice[idx]
    }

    fn range_u32(&mut self, lo: u32, hi_inclusive: u32) -> u32 {
        let span = u64::from(hi_inclusive - lo + 1);
        lo + ((self.next_u64() % span) as u32)
    }
}

// Compositional domain banks + rich morphological lexicon yielding > 3,000 distinct surface words
// across prose, systems engineering, numerical kernels, SQL/analytics, Rust/Python/C code, and dialogues.

const DOMAINS: &[&str] = &[
    "compiler_ir",
    "distributed_consensus",
    "gpu_memory_hierarchy",
    "database_query_planner",
    "telemetry_observability",
    "scientific_simulation",
    "financial_risk_engine",
    "network_congestion_control",
];

const ADJECTIVES: &[&str] = &[
    "asynchronous",
    "monotonic",
    "speculative",
    "pipelined",
    "deterministic",
    "transactional",
    "idempotent",
    "vectorized",
    "coalesced",
    "hierarchical",
    "partitioned",
    "reclaimable",
    "resident",
    "ephemeral",
    "nonblocking",
    "lockfree",
    "contentionless",
    "cacheline",
    "sublinear",
    "quadratic",
    "amortized",
    "bounded",
    "unaligned",
    "strided",
    "quantized",
    "dequantized",
    "orthogonal",
    "sparse",
    "dense",
    "recurrent",
    "autoregressive",
    "bimodal",
    "heavytailed",
    "calibrated",
    "verified",
    "reproducible",
    "isolated",
    "preemptive",
    "adaptive",
    "backpressured",
    "multiplexed",
    "pipelining",
    "zerooverhead",
    "pagealigned",
    "writeback",
    "writethrough",
    "coherent",
    "numaaware",
    "interleaved",
    "superscalar",
    "outoforder",
    "predicated",
    "unrolled",
    "fusable",
    "canonical",
    "algebraic",
    "topological",
    "dominator",
    "postorder",
    "reversepostorder",
    "immutable",
    "persistent",
    "appendonly",
    "compacted",
    "mergetree",
    "columnar",
    "dictionary",
    "bitpacked",
    "deltaencoded",
    "checksummed",
    "authenticated",
    "encrypted",
    "compressed",
    "streaming",
    "chunked",
    "windowed",
    "throttled",
    "governed",
    "scheduled",
    "prioritized",
    "prewarmed",
    "evicted",
    "demoted",
    "promoted",
];

const NOUNS: &[&str] = &[
    "scheduler",
    "allocator",
    "arena",
    "slab",
    "pagecache",
    "workqueue",
    "ringbuffer",
    "doorbell",
    "commandbuffer",
    "semaphore",
    "timeline",
    "wavefront",
    "warp",
    "subgroupsize",
    "registerfile",
    "sharedmem",
    "infinitycache",
    "crossbar",
    "pciebus",
    "fabric",
    "controller",
    "tlb",
    "pagetable",
    "hugepage",
    "compactor",
    "reclaimer",
    "watermark",
    "checkpoint",
    "safetensor",
    "shard",
    "vocabulary",
    "tokenizer",
    "mergetable",
    "embedding",
    "projection",
    "attention",
    "softmax",
    "rmsnorm",
    "layernorm",
    "residual",
    "router",
    "expert",
    "gateproj",
    "upproj",
    "downproj",
    "accumulator",
    "tile",
    "fragment",
    "microkernel",
    "dispatch",
    "barrier",
    "fence",
    "pipeline",
    "descriptor",
    "pushconstant",
    "spirv",
    "machinecode",
    "isa",
    "register",
    "spillslot",
    "liveinterval",
    "interference",
    "coalescer",
    "peephole",
    "vectorizer",
    "unroller",
    "hoister",
    "dominance",
    "loopnest",
    "stride",
    "offset",
    "predicate",
    "mask",
    "reduction",
    "prefixsum",
    "histogram",
    "radixsort",
    "bplustree",
    "wal",
    "snapshot",
    "manifest",
    "catalog",
    "predicatepush",
    "hashjoin",
    "mergesort",
    "aggregation",
    "cardinality",
    "selectivity",
    "bloomfilter",
    "sketch",
    "quantile",
    "latency",
    "throughput",
    "goodput",
    "headroom",
    "tailspike",
    "jitter",
    "heartbeat",
    "quorum",
    "lease",
    "epoch",
    "ballot",
    "commitindex",
    "logentry",
    "follower",
    "leader",
    "replication",
    "backfill",
    "rebalance",
    "throttler",
    "watchdog",
    "sensor",
    "thermistor",
];

const VERBS: &[&str] = &[
    "materializes",
    "eliminates",
    "coalesces",
    "prefetches",
    "amortizes",
    "serializes",
    "parallelizes",
    "partitions",
    "rebalances",
    "validates",
    "reconciles",
    "replays",
    "checkpoints",
    "compresses",
    "decompresses",
    "quantizes",
    "rescales",
    "accumulates",
    "transposes",
    "broadcasts",
    "narrows",
    "widens",
    "fuses",
    "splits",
    "tiles",
    "pipelines",
    "throttles",
    "evicts",
    "pins",
    "maps",
    "unmaps",
    "faults",
    "populates",
    "advises",
    "schedules",
    "preempts",
    "dispatches",
    "retires",
    "commits",
    "aborts",
    "fences",
    "drains",
    "samples",
    "integrates",
    "extrapolates",
    "interpolates",
    "bounds",
    "rejects",
    "diagnoses",
    "attributes",
    "correlates",
    "aggregates",
    "indexes",
    "scans",
    "filters",
    "projects",
    "hashes",
    "merges",
    "spills",
    "recovers",
    "verifies",
    "audits",
    "isolates",
    "stabilizes",
];

const ADVERBS: &[&str] = &[
    "deterministically",
    "monotonically",
    "incrementally",
    "concurrently",
    "atomically",
    "asynchronously",
    "eagerly",
    "lazily",
    "sequentially",
    "predictably",
    "transparently",
    "explicitly",
    "strictly",
    "uniformly",
    "compactly",
    "cleanly",
    "reliably",
    "linearly",
    "quadratically",
    "adaptively",
    "dynamically",
    "statically",
    "independently",
    "coherently",
];

const CONNECTORS: &[&str] = &[
    "whereas",
    "consequently",
    "meanwhile",
    "specifically",
    "furthermore",
    "nonetheless",
    "accordingly",
    "crucially",
    "notably",
    "conversely",
    "subsequently",
    "simultaneously",
    "otherwise",
    "whenever",
    "because",
    "although",
    "provided",
    "unless",
];

const CODE_PREFIXES: &[&str] = &[
    "compute",
    "resolve",
    "dispatch",
    "schedule",
    "inspect",
    "validate",
    "compact",
    "measure",
    "reconcile",
    "calibrate",
    "estimate",
    "decode",
    "prefill",
    "enqueue",
    "retire",
    "observe",
    "partition",
    "aggregate",
    "materialize",
    "transform",
    "rewrite",
    "lower",
    "verify",
    "sample",
];

const CODE_MIDDLES: &[&str] = &[
    "tile", "expert", "kv", "page", "lease", "thermal", "rss", "vram", "token", "stream", "chunk",
    "cursor", "window", "budget", "ledger", "shard", "matrix", "tensor", "stride", "barrier",
    "fence", "queue", "slot", "frame", "digest", "epoch", "quorum", "plan",
];

const CODE_SUFFIXES: &[&str] = &[
    "state", "table", "view", "index", "bound", "delta", "guard", "snapshot", "summary", "metric",
    "record", "slice", "offset", "count", "limit", "ratio", "mask", "header", "buffer", "handle",
    "policy", "verdict", "probe", "trace", "bucket", "cursor", "entry",
];

const UNITS_AND_CONTEXTS: &[&str] = &[
    "microseconds",
    "milliseconds",
    "nanoseconds",
    "gigabytes",
    "megabytes",
    "kilobytes",
    "wavefronts",
    "cachelines",
    "iterations",
    "generations",
    "transactions",
    "partitions",
    "checkpoints",
    "descriptors",
    "subgroups",
    "workgroups",
    "channels",
    "segments",
];

/// Single-token neutral English padding words used ONLY for exact single-token fine-tuning in legacy
/// `serve-throughput` fixed-length calibration (where `result_contract.py` demands exact `prompt_tokens`).
const CALIBRATION_PAD_WORDS: &[&str] = &[
    "the", "of", "and", "to", "in", "is", "it", "for", "on", "with", "as", "at", "by", "an", "be",
    "this", "that", "from", "or", "are", "was", "but", "not", "have", "had", "has", "were",
    "which", "their", "there", "been", "would", "about", "more", "other", "into", "than", "them",
    "these", "some", "could", "time", "very", "when", "your", "what", "can", "will", "up", "out",
    "if", "so", "no", "we", "our", "one", "all", "new", "now", "only", "over", "such", "then",
    "its", "two", "may", "first", "any", "who", "also", "most", "where",
];

fn synth_identifier(rng: &mut SplitMix64) -> String {
    let p = rng.pick(CODE_PREFIXES);
    let m = rng.pick(CODE_MIDDLES);
    let s = rng.pick(CODE_SUFFIXES);
    let n = rng.range_u32(10, 999);
    format!("{p}_{m}_{s}_{n}")
}

fn synth_prose_paragraph(rng: &mut SplitMix64, section_no: u32) -> String {
    let domain = rng.pick(DOMAINS);
    let mut clauses = Vec::with_capacity(4);
    for clause_idx in 0..4_u32 {
        let adj1 = rng.pick(ADJECTIVES);
        let noun1 = rng.pick(NOUNS);
        let verb1 = rng.pick(VERBS);
        let adv1 = rng.pick(ADVERBS);
        let adj2 = rng.pick(ADJECTIVES);
        let noun2 = rng.pick(NOUNS);
        let unit1 = rng.pick(UNITS_AND_CONTEXTS);
        let val1 = rng.range_u32(7, 19_999);
        let conn = rng.pick(CONNECTORS);
        let id_tag = synth_identifier(rng);
        let clause = match (section_no + clause_idx) % 4 {
            0 => format!(
                "[{domain}:{section_no}] {adj1} {noun1} {verb1} {adj2} {noun2} {adv1} ({val1} {unit1}; {id_tag})"
            ),
            1 => format!(
                "{conn}, {id_tag} {adv1} {verb1} {val1} {adj1} {noun1} {unit1} beside {adj2} {noun2}"
            ),
            2 => format!(
                "{noun1} {id_tag} {verb1} {adj1} {noun2} {adv1} {conn} {val1} {adj2} {unit1} converge"
            ),
            _ => format!(
                "{adv1} {adj1} {noun1} {verb1} {id_tag} ({adj2} {noun2}, {val1} {unit1}) {conn} bounds hold"
            ),
        };
        clauses.push(clause);
    }
    format!("{}.", clauses.join("; "))
}

fn synth_rust_snippet(rng: &mut SplitMix64) -> String {
    let fn_name = synth_identifier(rng);
    let arg_a = synth_identifier(rng);
    let arg_b = synth_identifier(rng);
    let local_a = synth_identifier(rng);
    let local_b = synth_identifier(rng);
    let local_c = synth_identifier(rng);
    let thresh = rng.range_u32(16, 65_535);
    let scale = rng.range_u32(3, 511);
    let noun = rng.pick(NOUNS);
    let verb = rng.pick(VERBS);
    let adj = rng.pick(ADJECTIVES);
    format!(
        "```rust\npub(crate) fn {fn_name}({arg_a}: &[u64], {arg_b}: u64) -> u64 {{\n    \
         // {adj} {noun} {verb} {local_c}\n    \
         let mut {local_a} = {thresh}_u64 ^ {arg_b};\n    \
         let {local_b} = {arg_a}.len() as u64 + {scale}_u64;\n    \
         let {local_c} = {local_a}.wrapping_mul({local_b});\n    \
         {local_c} ^ {scale}_u64\n}}\n```"
    )
}

fn synth_sql_snippet(rng: &mut SplitMix64) -> String {
    let table_a = synth_identifier(rng);
    let table_b = synth_identifier(rng);
    let col_a = synth_identifier(rng);
    let col_b = synth_identifier(rng);
    let col_c = synth_identifier(rng);
    let alias_out = synth_identifier(rng);
    let window_min = rng.range_u32(5, 940);
    let floor_val = rng.range_u32(50, 25_000);
    format!(
        "```sql\nSELECT {table_a}.{col_a}, SUM({table_b}.{col_b}) AS {alias_out}\n\
         FROM {table_a} INNER JOIN {table_b} USING ({col_c})\n\
         WHERE {table_a}.{col_b} >= {floor_val} AND {table_b}.{col_a} <= {window_min}\n\
         GROUP BY {table_a}.{col_a};\n```"
    )
}

fn synth_python_snippet(rng: &mut SplitMix64) -> String {
    let fn_name = synth_identifier(rng);
    let var_series = synth_identifier(rng);
    let var_acc = synth_identifier(rng);
    let var_scale = synth_identifier(rng);
    let alpha = rng.range_u32(11, 98);
    let beta = rng.range_u32(101, 997);
    let adj = rng.pick(ADJECTIVES);
    let noun = rng.pick(NOUNS);
    let verb = rng.pick(VERBS);
    format!(
        "```python\ndef {fn_name}({var_series}):\n    \
         # {adj} {noun} {verb} {beta}\n    \
         {var_scale} = 0.{alpha} * {beta}\n    \
         {var_acc} = sum(v * {var_scale} for v in {var_series})\n    \
         return ({var_acc}, {beta})\n```"
    )
}

fn count_whitespace_words(text: &str) -> usize {
    text.split_whitespace().count()
}

/// Generate a deterministic, non-repeating real-usage prompt targeting approximately `target_words`
/// whitespace-delimited words for request `(seed, request_index)`.
///
/// Every `(seed, request_index)` begins with a unique lead sentence so first-64-byte prefixes never collide.
pub(crate) fn generate_real_usage_prompt(
    seed: u64,
    request_index: u32,
    target_words: usize,
    endpoint: ServeEndpoint,
) -> GeneratedPrompt {
    let mixed_seed = seed
        .wrapping_mul(0xD1B5_4A32_D192_ED03)
        .wrapping_add(u64::from(request_index).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ 0xA5A5_5A5A_F0F0_0F0F;
    let mut rng = SplitMix64::new(mixed_seed);
    let wanted_words = target_words.max(32);

    let domain = rng.pick(DOMAINS);
    let ticket = rng.range_u32(10_000, 999_999);
    let adj_lead = rng.pick(ADJECTIVES);
    let noun_lead = rng.pick(NOUNS);
    let verb_lead = rng.pick(VERBS);
    let id_lead = synth_identifier(&mut rng);
    let lead = format!(
        "Request #{request_index}-{ticket} ({domain} / {id_lead}): Analyze why the {adj_lead} \
         {noun_lead} {verb_lead} under sustained production traffic and review the attached artifacts."
    );

    let mut blocks = vec![lead];
    let mut words_so_far = count_whitespace_words(&blocks[0]);
    let mut section_no = 1_u32;

    while words_so_far < wanted_words {
        let block = match (section_no + request_index) % 5 {
            0 | 2 => synth_prose_paragraph(&mut rng, section_no),
            1 => synth_rust_snippet(&mut rng),
            3 => synth_sql_snippet(&mut rng),
            _ => synth_python_snippet(&mut rng),
        };
        words_so_far += count_whitespace_words(&block);
        blocks.push(block);
        section_no += 1;
    }

    // Trim trailing words on the final block so word count stays tightly aligned with `wanted_words`.
    let mut joined = blocks.join("\n\n");
    let tokens: Vec<&str> = joined.split_whitespace().collect();
    if tokens.len() > wanted_words {
        joined = tokens[..wanted_words].join(" ");
    }

    match endpoint {
        ServeEndpoint::Completions => GeneratedPrompt::Completion(joined),
        ServeEndpoint::ChatCompletions => {
            // Split into a realistic 3-turn [user, assistant, user] technical dialogue.
            let all_words: Vec<&str> = joined.split_whitespace().collect();
            let n = all_words.len();
            let cut1 = (n * 2 / 5).max(8).min(n.saturating_sub(16));
            let cut2 = (n * 3 / 5).max(cut1 + 4).min(n.saturating_sub(8));
            let turn1 = all_words[..cut1].join(" ");
            let turn2 = format!(
                "Initial inspection of `{}` confirms the {} {} hypothesis: {}",
                synth_identifier(&mut rng),
                rng.pick(ADJECTIVES),
                rng.pick(NOUNS),
                all_words[cut1..cut2].join(" ")
            );
            let turn3 = format!(
                "Follow-up context and trace dump: {} Provide a step-by-step diagnosis and fix.",
                all_words[cut2..].join(" ")
            );
            GeneratedPrompt::Chat(vec![
                ChatTurn {
                    role: "user".into(),
                    content: turn1,
                },
                ChatTurn {
                    role: "assistant".into(),
                    content: turn2,
                },
                ChatTurn {
                    role: "user".into(),
                    content: turn3,
                },
            ])
        }
    }
}

/// Generate a fixed-word-count prompt from neutral single-token English words with a unique seed sequence
/// for legacy `serve-throughput` cells where `result_contract.py` checks exact `prompt_tokens == 512`.
pub(crate) fn generate_calibrated_single_token_prompt(words: usize, seed: i64) -> String {
    let mut rng = SplitMix64::new(seed as u64 ^ 0x517C_C1B7_2722_0A95);
    let mut out = String::with_capacity(words * 5);
    for idx in 0..words {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(rng.pick(CALIBRATION_PAD_WORDS));
    }
    out
}

/// Corpus diversity and entropy metrics across a batch of generated requests.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CorpusQualityReport {
    pub(crate) request_count: usize,
    pub(crate) total_words: usize,
    pub(crate) unique_vocab: usize,
    pub(crate) unique_prefix_64_ratio: f64,
    pub(crate) unique_trigram_ratio: f64,
    pub(crate) unique_fourgram_ratio: f64,
    pub(crate) unigram_entropy_bits: f64,
}

/// Normalize tokens to lowercase alphanumeric/underscore stems for n-gram and Shannon entropy analysis.
fn normalize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|raw| {
            raw.chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect::<String>()
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// Measure vocabulary diversity, 64-byte prefix uniqueness, 3-gram / 4-gram uniqueness, and unigram Shannon entropy.
pub(crate) fn analyze_corpus_quality(prompts: &[GeneratedPrompt]) -> CorpusQualityReport {
    let mut prefixes = HashSet::new();
    let mut unigram_counts: HashMap<String, usize> = HashMap::new();
    let mut trigrams = HashSet::new();
    let mut total_trigrams = 0_usize;
    let mut fourgrams = HashSet::new();
    let mut total_fourgrams = 0_usize;
    let mut total_words = 0_usize;

    for prompt in prompts {
        let flat = prompt.flattened_text();
        let pfx: String = flat.chars().take(64).collect();
        prefixes.insert(pfx);

        let words = normalize_words(&flat);
        total_words += words.len();
        for w in &words {
            *unigram_counts.entry(w.clone()).or_insert(0) += 1;
        }
        if words.len() >= 3 {
            for win in words.windows(3) {
                total_trigrams += 1;
                trigrams.insert((win[0].clone(), win[1].clone(), win[2].clone()));
            }
        }
        if words.len() >= 4 {
            for win in words.windows(4) {
                total_fourgrams += 1;
                fourgrams.insert((
                    win[0].clone(),
                    win[1].clone(),
                    win[2].clone(),
                    win[3].clone(),
                ));
            }
        }
    }

    let entropy = if total_words > 0 {
        let total_f = total_words as f64;
        unigram_counts
            .values()
            .map(|&count| {
                let p = (count as f64) / total_f;
                -p * p.log2()
            })
            .sum()
    } else {
        0.0
    };

    CorpusQualityReport {
        request_count: prompts.len(),
        total_words,
        unique_vocab: unigram_counts.len(),
        unique_prefix_64_ratio: if prompts.is_empty() {
            0.0
        } else {
            (prefixes.len() as f64) / (prompts.len() as f64)
        },
        unique_trigram_ratio: if total_trigrams == 0 {
            0.0
        } else {
            (trigrams.len() as f64) / (total_trigrams as f64)
        },
        unique_fourgram_ratio: if total_fourgrams == 0 {
            0.0
        } else {
            (fourgrams.len() as f64) / (total_fourgrams as f64)
        },
        unigram_entropy_bits: entropy,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_real_usage_quality_thresholds(report: &CorpusQualityReport) -> Result<(), String> {
        if (report.unique_prefix_64_ratio - 1.0).abs() > 1e-9 {
            return Err(format!(
                "expected 100% distinct 64-byte prefixes, got {:.3}",
                report.unique_prefix_64_ratio
            ));
        }
        if report.unique_vocab < 2000 {
            return Err(format!(
                "expected >= 2000 unique vocabulary tokens, got {}",
                report.unique_vocab
            ));
        }
        if report.unique_trigram_ratio < 0.90 {
            return Err(format!(
                "expected unique 3-gram ratio >= 0.90, got {:.4}",
                report.unique_trigram_ratio
            ));
        }
        if report.unique_fourgram_ratio < 0.95 {
            return Err(format!(
                "expected unique 4-gram ratio >= 0.95, got {:.4}",
                report.unique_fourgram_ratio
            ));
        }
        if report.unigram_entropy_bits < 9.5 {
            return Err(format!(
                "expected unigram Shannon entropy >= 9.5 bits, got {:.3}",
                report.unigram_entropy_bits
            ));
        }
        Ok(())
    }

    #[test]
    fn real_usage_corpus_meets_entropy_ngram_and_prefix_uniqueness_across_varied_lengths() {
        let mut prompts = Vec::new();
        for i in 0..32_u32 {
            let target_tokens = DEFAULT_REAL_USAGE_PROMPT_LENGTHS
                [(i as usize) % DEFAULT_REAL_USAGE_PROMPT_LENGTHS.len()];
            // ~0.72 words/token realistic BPE density across prose + code.
            let target_words = ((target_tokens as usize) * 72) / 100;
            let endpoint = if i % 2 == 0 {
                ServeEndpoint::Completions
            } else {
                ServeEndpoint::ChatCompletions
            };
            prompts.push(generate_real_usage_prompt(42, i, target_words, endpoint));
        }

        // Bit-exact determinism check.
        let again = generate_real_usage_prompt(
            42,
            0,
            ((DEFAULT_REAL_USAGE_PROMPT_LENGTHS[0] as usize) * 72) / 100,
            ServeEndpoint::Completions,
        );
        assert_eq!(prompts[0], again);

        let report = analyze_corpus_quality(&prompts);
        assert_real_usage_quality_thresholds(&report).unwrap_or_else(|e| {
            panic!("real-usage-v1 corpus failed quality gate: {e}; report={report:?}")
        });
    }

    #[test]
    fn retired_eighty_word_pool_mutation_turns_corpus_quality_gate_red() {
        // Mutation proof (Spec POOT-1792 SC-004): replacing `generate_real_usage_prompt` with the retired
        // 80-word flat pool fails vocabulary, 3-gram uniqueness, and Shannon entropy checks.
        let legacy_prompts: Vec<GeneratedPrompt> = (0..32_i64)
            .map(|i| {
                let target_tokens = DEFAULT_REAL_USAGE_PROMPT_LENGTHS
                    [(i as usize) % DEFAULT_REAL_USAGE_PROMPT_LENGTHS.len()]
                    as usize;
                GeneratedPrompt::Completion(generate_calibrated_single_token_prompt(
                    target_tokens,
                    i,
                ))
            })
            .collect();
        let report = analyze_corpus_quality(&legacy_prompts);
        let verdict = assert_real_usage_quality_thresholds(&report);
        assert!(
            verdict.is_err(),
            "retired 80-word pool unexpectedly passed corpus quality thresholds: {report:?}"
        );
        assert!(report.unique_vocab <= 80, "vocab={}", report.unique_vocab);
        assert!(
            report.unigram_entropy_bits < 6.5,
            "entropy={}",
            report.unigram_entropy_bits
        );
    }
}
