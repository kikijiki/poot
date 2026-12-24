//! The typed serve configuration (POOT-590): every setting is a flag with a strict parser, and no
//! environment variable selects a mode or a limit.

use std::net::{IpAddr, Ipv4Addr};
use std::num::NonZeroUsize;
use std::path::Path;

use clap::Parser;
use poot_executor::DetailedTiming;
use poot_llm::driver::{BackendChoice, DraftPolicy, WidthSplit};
use poot_target::StepWidths;
use poot_text::ChatTemplateOverride;

use super::*;
use crate::admin::{LoraAdminDenial, LoraAdminPolicyMode};
use crate::config::{PlacementSpec, ServeConfig};
use crate::http::AuthorizationHeader;
use crate::startup::engine_args;

fn parse(flags: &[&str]) -> Result<ServeConfig, String> {
    ServeConfig::try_parse_from(["poot-serve"].into_iter().chain(flags.iter().copied()))
        .map_err(|error| error.to_string())
}

fn config(flags: &[&str]) -> ServeConfig {
    parse(flags).unwrap_or_else(|error| panic!("{flags:?} must parse: {error}"))
}

/// POOT-1259: `--stall-timeout-secs` is the stall timeout of the health the server starts with, 60
/// seconds without the flag, and 0 is refused.
///
/// Mutation: build the health with another multiple of the flag's seconds, or leave `with_stall_timeout`
/// out of `engine_health`; the flag's value is not what the health holds.
#[test]
fn the_stall_timeout_flag_reaches_the_engine_health() {
    let timeout =
        |flags: &[&str]| crate::startup::engine_health(&config(flags)).stall_timeout_for_test();
    assert_eq!(timeout(&[]), std::time::Duration::from_secs(60));
    assert_eq!(
        timeout(&["--stall-timeout-secs", "7"]),
        std::time::Duration::from_secs(7)
    );
    let refused = parse(&["--stall-timeout-secs", "0"]).expect_err("zero is refused");
    assert!(refused.contains("the stall timeout"), "{refused}");
}

/// POOT-1281 SC-003 / POOT-1727: `--wide-device`, `--wide-from`, `--wide-step-widths` and `--wide-blob-cache`
/// make the typed width split the engine plan opens, the narrow device being `--backend`'s: an Intel NPU or AMD
/// XDNA2 NPU wide device beside wgpu. A device name no backend has is refused naming it, never read as the iGPU;
/// `auto` is no wide device; each of the two split flags needs the other, an Intel NPU needs its step widths and
/// its blob cache, an AMD XDNA2 NPU needs its step widths (with no blob cache), and a split excludes `--placement`.
/// A split from one token, which would leave the narrow device no step, is refused by name (POOT-1711).
///
/// Mutations, each red: read an unknown wide device as wgpu (`parse_wide_device` falls back on an unknown
/// name); admit `auto` as the wide device; drop `requires = "wide_from"`, any `requires_if` (`vpu` or `xdna`),
/// or `conflicts_with = "placement"`; give `placement_spec` a `wide_blob_cache` of `None`; parse `--wide-from`
/// as any positive integer.
#[test]
fn the_split_flags_name_the_typed_width_split() {
    let split = config(&[
        "--backend",
        "wgpu",
        "--wide-device",
        "vpu",
        "--wide-from",
        "2",
        "--wide-step-widths",
        "64,128",
        "--wide-blob-cache",
        "/var/cache/npu blobs",
    ]);
    assert_eq!(
        engine_args(&split, DraftPolicy::Off).placement,
        PlacementSpec::Split(WidthSplit {
            wide: BackendChoice::Vpu,
            wide_step_widths: StepWidths::new([64, 128]).expect("powers of two"),
            wide_blob_cache: Some("/var/cache/npu blobs".into()),
            narrow: BackendChoice::Wgpu,
            wide_from: NonZeroUsize::new(2).expect("two"),
        })
    );
    let xdna_split = config(&[
        "--backend",
        "rocm",
        "--wide-device",
        "xdna",
        "--wide-from",
        "2",
        "--wide-step-widths",
        "64,128",
    ]);
    assert_eq!(
        engine_args(&xdna_split, DraftPolicy::Off).placement,
        PlacementSpec::Split(WidthSplit {
            wide: BackendChoice::Xdna,
            wide_step_widths: StepWidths::new([64, 128]).expect("powers of two"),
            wide_blob_cache: None,
            narrow: BackendChoice::Rocm,
            wide_from: NonZeroUsize::new(2).expect("two"),
        })
    );
    assert_eq!(
        engine_args(&config(&[]), DraftPolicy::Off).placement,
        PlacementSpec::Single
    );
    for (flags, expected) in [
        (
            &["--wide-device", "metal", "--wide-from", "2"][..],
            "unknown backend \"metal\"",
        ),
        (
            &["--wide-device", "auto", "--wide-from", "2"],
            "auto is not one",
        ),
        (&["--wide-device", "vpu"], "--wide-from"),
        (&["--wide-device", "xdna"], "--wide-from"),
        (
            &["--wide-device", "xdna", "--wide-from", "2"],
            "--wide-step-widths",
        ),
        (
            &[
                "--wide-device",
                "vpu",
                "--wide-from",
                "2",
                "--wide-blob-cache",
                "blobs",
            ],
            "--wide-step-widths",
        ),
        (
            &[
                "--wide-device",
                "vpu",
                "--wide-from",
                "2",
                "--wide-step-widths",
                "128",
            ],
            "--wide-blob-cache",
        ),
        (&["--wide-from", "2"], "--wide-device"),
        (&["--wide-blob-cache", "blobs"], "--wide-device"),
        (
            &["--wide-device", "vpu", "--wide-from", "0"],
            "not a positive integer",
        ),
        (
            &["--wide-device", "vpu", "--wide-from", "1"],
            "the split starts at two tokens or more",
        ),
        (
            &[
                "--wide-device",
                "vpu",
                "--wide-from",
                "2",
                "--wide-step-widths",
                "100",
            ],
            "not a power of two",
        ),
        (
            &[
                "--wide-device",
                "vpu",
                "--wide-from",
                "2",
                "--placement",
                "single",
            ],
            "cannot be used with",
        ),
    ] {
        let refused = parse(flags).expect_err(&format!("{flags:?} is refused"));
        assert!(refused.contains(expected), "{flags:?}: {refused}");
    }
}

/// A scratch file holding `contents`, removed on drop.
struct TempFile(std::path::PathBuf);

impl TempFile {
    fn new(label: &str, contents: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "poot-serve-config-{label}-{}-{}",
            std::process::id(),
            unique_fixture_suffix()
        ));
        std::fs::write(&path, contents).expect("write the scratch file");
        Self(path)
    }

    fn path(&self) -> &str {
        self.0.to_str().expect("a UTF-8 temp path")
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// With no flag every setting has its documented default.
#[test]
fn defaults_are_the_documented_ones() {
    let config = config(&[]);
    assert_eq!(config.model, None);
    assert_eq!(config.addr, "127.0.0.1:8080");
    assert_eq!(config.backend, BackendChoice::Auto);
    assert_eq!(config.draft_lookup, None);
    assert_eq!(config.draft_model, None);
    assert_eq!(config.rate_limit_rpm, 0);
    assert_eq!(config.max_connections, 4096);
    assert_eq!((config.rows, config.max_seq.get()), (None, 4096));
    assert_eq!(config.prefill_chunk, None);
    assert_eq!(config.max_pending_requests.get(), 256);
    assert_eq!(config.max_body_mib, 4);
    assert_eq!(config.max_image_body_mib, 64);
    assert_eq!(config.request_timeout_secs, Duration::from_secs(30));
    assert_eq!(config.write_timeout_secs, Duration::from_secs(30));
    assert_eq!(
        config.drain_timeout_secs.duration(),
        Duration::from_secs(30)
    );
    assert!(config.lora_admin_key_file.is_none());
    assert_eq!(config.telemetry(), TelemetryConfig::CountersOnly);
    assert_eq!(config.load_options().chat_template, None);
}

/// Every flag takes effect; `0` keeps its documented meaning (no limit, no read bound) where one exists.
#[test]
fn flags_set_their_fields() {
    let config = config(&[
        "--backend",
        "vulkan",
        "--rate-limit-rpm",
        "60",
        "--max-connections",
        "0",
        "--max-pending-requests",
        "8",
        "--max-body-mib",
        "2",
        "--max-image-body-mib",
        "16",
        "--request-timeout-secs",
        "5",
        "--write-timeout-secs",
        " 7 ",
        "--drain-timeout-secs",
        "86400",
        "--draft-lookup",
        "3:4",
        "model-dir",
        "0.0.0.0:9000",
    ]);
    assert_eq!(config.backend, BackendChoice::Vulkan);
    assert_eq!(config.rate_limit_rpm, 60);
    assert_eq!(config.max_connections, 0);
    assert_eq!(config.max_pending_requests.get(), 8);
    assert_eq!(config.max_body_mib, 2);
    assert_eq!(config.max_image_body_mib, 16);
    assert_eq!(config.request_timeout_secs, Duration::from_secs(5));
    assert_eq!(config.write_timeout_secs, Duration::from_secs(7));
    assert_eq!(
        config.drain_timeout_secs.duration(),
        Duration::from_secs(86_400)
    );
    let lookup = config.draft_lookup.expect("prompt lookup");
    assert_eq!((lookup.ngram.get(), lookup.k.get()), (3, 4));
    assert_eq!(config.model.as_deref(), Some("model-dir"));
    assert_eq!(config.addr, "0.0.0.0:9000");

    let q8_1 = self::config(&["--matmul-precision", "q8_1"]);
    assert_eq!(
        q8_1.matmul_precision,
        Some(poot_llm::driver::MatmulPrecision::QuantizedActivation)
    );
    assert_eq!(
        engine_args(&q8_1, DraftPolicy::Off).matmul_precision,
        Some(poot_llm::driver::MatmulPrecision::QuantizedActivation)
    );
}

/// The chat template flags become the load options' override: text, or a file, or none; both at once is
/// refused by the parser.
#[test]
fn the_chat_template_flags_become_the_load_override() {
    assert_eq!(
        config(&["--chat-template", "{{ x }}"])
            .load_options()
            .chat_template,
        Some(ChatTemplateOverride::Jinja("{{ x }}".into()))
    );
    assert_eq!(
        config(&["--chat-template-file", "t.jinja"])
            .load_options()
            .chat_template,
        Some(ChatTemplateOverride::File("t.jinja".into()))
    );
    assert!(
        parse(&[
            "--chat-template",
            "{{ x }}",
            "--chat-template-file",
            "t.jinja"
        ])
        .is_err()
    );
}

/// SC-002. An invalid value for any field is a startup error that names the flag and the value, never a
/// silent default. Mutation: make one parser fall back to its default on a bad value (for example
/// `parse_count` returning `Ok(0)` on an error); that row stops being an error and this goes red.
#[test]
fn an_invalid_value_for_any_field_is_a_startup_error() {
    let table: &[(&[&str], &str)] = &[
        (&["--backend", "cuda"], "unknown backend"),
        (&["--backend", "Rocm"], "unknown backend"),
        (&["--rate-limit-rpm", "many"], "must be a whole number"),
        (&["--rate-limit-rpm=-1"], "non-negative"),
        (&["--rate-limit-rpm", ""], "must be a whole number"),
        (&["--max-connections", "garbage"], "must be a whole number"),
        (&["--max-connections=-5"], "non-negative"),
        (
            &["--request-timeout-secs", "garbage"],
            "must be a whole number",
        ),
        (&["--request-timeout-secs=-1"], "non-negative"),
        (&["--request-timeout-secs", "0"], "greater than zero"),
        (&["--max-pending-requests", "0"], "not a positive integer"),
        (
            &["--max-pending-requests", "many"],
            "not a positive integer",
        ),
        (&["--max-body-mib", "0"], "greater than zero"),
        (&["--max-body-mib", "1025"], "at most 1024"),
        (
            &["--max-image-body-mib", "garbage"],
            "must be a whole number",
        ),
        (&["--write-timeout-secs", "0"], "greater than zero"),
        (&["--write-timeout-secs=-1"], "non-negative"),
        (
            &["--write-timeout-secs", "garbage"],
            "must be a whole number",
        ),
        (
            &["--write-timeout-secs", "18446744073709551616"],
            "too large",
        ),
        (&["--drain-timeout-secs", "0"], "greater than zero"),
        (&["--drain-timeout-secs", "86401"], "at most 86400"),
        (
            &["--drain-timeout-secs", "invalid"],
            "must be a whole number",
        ),
        (&["--draft-lookup", "3"], "expected NGRAM:K"),
        (&["--draft-lookup", "3:0"], "not a positive integer"),
        (&["--draft-lookup", "0:4"], "not a positive integer"),
        (&["--draft-lookup", "x:4"], "not a positive integer"),
        (&["--draft-lookup", "3:"], "not a positive integer"),
        (&["--draft-model", "no-colon"], "expected PATH:K"),
        (&["--draft-model", "m:0"], "not a positive integer"),
        (&["--draft-model", ":2"], "model path is empty"),
        (&["--draft-mtp", "0"], "not a positive integer"),
        (&["--draft-mtp", "x"], "not a positive integer"),
        (&["--draft-mtp"], "a value is required"),
        (
            &["--draft-mtp", "2", "--draft-lookup", "3:4"],
            "cannot be used",
        ),
        (
            &["--draft-mtp", "2", "--draft-model", "m:2"],
            "cannot be used",
        ),
        (
            &["--draft-lookup", "3:4", "--draft-model", "m:2"],
            "cannot be used",
        ),
        (
            &["--device-timing", "--timing-max-steps", "0"],
            "greater than zero",
        ),
        (
            &["--device-timing", "--timing-max-steps", "16385"],
            "at most 16384",
        ),
        (
            &["--device-timing", "--timing-max-dispatch-records", "0"],
            "greater than zero",
        ),
        (
            &["--device-timing", "--timing-max-dispatch-records", "262145"],
            "at most 262144",
        ),
        (
            &["--device-timing", "--timing-max-in-flight-queries", "0"],
            "greater than zero",
        ),
        (
            &["--device-timing", "--timing-max-in-flight-queries", "4097"],
            "at most 4096",
        ),
        (
            &["--device-timing", "--timing-sample-every", "0"],
            "greater than zero",
        ),
        (
            &["--device-timing", "--timing-sample-every", "garbage"],
            "must be a whole number",
        ),
        // A timing bound without the mode it bounds is a mistake, not an ignored flag.
        (&["--timing-max-steps", "8"], "--device-timing"),
        (&["--timing-sample-every", "2"], "--device-timing"),
        (
            &["--lora-admin-key-file", "/nonexistent/poot-admin-key"],
            "cannot read the key file",
        ),
        // `split` was a third value once: it is an unknown value now, and the error lists the values that exist.
        (
            &["--matmul-precision", "split"],
            "expected exact, narrow, or q8_1",
        ),
        (
            &["--matmul-precision", "fp8"],
            "expected exact, narrow, or q8_1",
        ),
        (&["--no-such-flag"], "unexpected argument"),
    ];
    for (flags, expected) in table {
        let error = parse(flags).expect_err(&format!("{flags:?} must be refused"));
        assert!(
            error.contains(expected),
            "{flags:?}: expected {expected:?} in {error}"
        );
    }

    let empty = TempFile::new("empty-key", "\n");
    let spaced = TempFile::new("spaced-key", "two words\n");
    for key_file in [&empty, &spaced] {
        let error = parse(&["--lora-admin-key-file", key_file.path()])
            .expect_err("an invalid key file is a startup error");
        assert!(error.contains("RFC 6750 b64token"), "{error}");
    }
}

/// SC-003. The legacy `--profile` is refused on every backend: serve has one timing configuration, the
/// typed one below, and no backend accepts the old boolean. Mutation: add a `--profile` flag to the
/// parser; every row goes red.
#[test]
fn legacy_profile_is_refused_on_every_backend() {
    for backend in ["wgpu", "rocm", "ptx", "vulkan", "auto"] {
        let error =
            parse(&["--backend", backend, "--profile"]).expect_err("--profile must be refused");
        assert!(
            error.contains("unexpected argument '--profile'"),
            "{backend}: {error}"
        );
    }
}

/// SC-003. The default configuration is counters only: no device timing, no detail, no timestamp
/// query. Detailed timing is an explicit flag and carries finite limits. Mutation: make
/// `telemetry()` return `Detailed` without the flag; the first assertion goes red. Drop a limit (set
/// `max_retained_steps` to `usize::MAX`); the bound assertions go red.
#[test]
fn detailed_timing_is_explicit_and_bounded() {
    assert_eq!(config(&[]).telemetry(), TelemetryConfig::CountersOnly);
    assert_eq!(
        config(&["--backend", "wgpu"]).telemetry(),
        TelemetryConfig::CountersOnly
    );

    let TelemetryConfig::Detailed(default) = config(&["--device-timing"]).telemetry() else {
        panic!("--device-timing selects detailed timing");
    };
    assert_eq!(default, DetailedTiming::default_diagnostic());
    assert!(default.max_retained_steps > 0 && default.max_retained_steps <= 1 << 14);
    assert!(default.max_retained_dispatch_records > 0);
    assert!(default.max_in_flight_queries > 0);

    let TelemetryConfig::Detailed(custom) = config(&[
        "--device-timing",
        "--timing-max-steps",
        "8",
        "--timing-max-dispatch-records",
        "32",
        "--timing-max-in-flight-queries",
        "2",
        "--timing-sample-every",
        "5",
    ])
    .telemetry() else {
        panic!("--device-timing selects detailed timing");
    };
    assert_eq!(custom.max_retained_steps, 8);
    assert_eq!(custom.max_retained_dispatch_records, 32);
    assert_eq!(custom.max_in_flight_queries, 2);
    assert_eq!(custom.sample_every, 5);
}

/// SC-005. `--lora-admin-key-file` reads the key from the named file (a trailing line break is
/// trimmed), the policy then requires exactly that key on both listener classes, and a wrong or missing
/// key is refused.
#[test]
fn the_admin_key_file_sets_the_bearer_key_and_rejects_a_wrong_one() {
    let key_file = TempFile::new("admin-key", "card590-admin-secret\n");
    let config = config(&["--lora-admin-key-file", key_file.path()]);
    for listener in [Ipv4Addr::LOCALHOST, Ipv4Addr::UNSPECIFIED] {
        let policy = config
            .lora_admin_policy(IpAddr::V4(listener))
            .expect("the policy builds");
        assert_eq!(policy.mode(), LoraAdminPolicyMode::BearerRequired);
        let bearer = |value: &str| AuthorizationHeader::Single(value.to_string());
        assert_eq!(
            policy.authorize(&bearer("Bearer card590-admin-secret")),
            Ok(())
        );
        assert_eq!(
            policy.authorize(&bearer("Bearer card590-admin-wrong")),
            Err(LoraAdminDenial::Authentication)
        );
        assert_eq!(
            policy.authorize(&AuthorizationHeader::Missing),
            Err(LoraAdminDenial::Authentication)
        );
    }
}

/// Run in a child so environment variables can be set without touching this test process. It parses the
/// flags it is given and prints what the production consumers hold: the transport values the accept loop
/// runs on (`Transport::of`, which `run` uses), the engine arguments (`engine_args`, which `run` uses),
/// the telemetry the executor is opened with and how the admin policy treats a bearer key.
#[test]
fn config_under_environment_child() {
    use crate::startup::{Transport, engine_args};

    let Ok(flags) = std::env::var("POOT_CONFIG_CHILD_FLAGS") else {
        return; // run by the parent, not as a test
    };
    let flags: Vec<&str> = flags.split_whitespace().collect();
    let config = config(&flags);
    let transport = Transport::of(&config, "127.0.0.1:8080".parse().unwrap());
    let args = engine_args(&config, DraftPolicy::Off);
    let policy = config
        .lora_admin_policy(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
        .expect("a policy");
    let bearer = AuthorizationHeader::Single("Bearer env-admin-key".to_string());
    println!(
        "CONFIG {:?} | {:?} | {:?} | rpm={} max_connections={} request={:?} bodies={:?} write={:?} drain={:?} | {:?} | \
         mode={:?} env_key={:?} missing={:?}",
        config,
        config.telemetry(),
        config.load_options().chat_template,
        transport.limits.limiter.rpm,
        transport.max_connections,
        transport.limits.request_timeout,
        transport.limits.bodies,
        transport.write_timeout,
        transport.drain_timeout,
        args,
        policy.mode(),
        policy.authorize(&bearer),
        policy.authorize(&AuthorizationHeader::Missing),
    );
}

/// What the child prints for `flags` with `env` set.
fn config_under(flags: &str, env: &[(&str, &str)]) -> String {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "tests::config::config_under_environment_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("POOT_CONFIG_CHILD_FLAGS", flags);
    for (name, value) in env {
        command.env(name, value);
    }
    let output = command.output().expect("run the config child");
    assert!(
        output.status.success(),
        "child failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // libtest prints its own `test ... ` prefix on the same line, so take what follows the marker.
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let start = stdout
        .find("CONFIG ")
        .unwrap_or_else(|| panic!("no CONFIG line in {stdout:?}"));
    stdout[start..].lines().next().unwrap().to_string()
}

/// SC-001. Every variable that used to choose a mode or a limit now has no effect: what the production
/// consumers hold (configuration, rate limiter, connection cap, read/write/drain bounds, engine arguments,
/// admin policy behaviour) is byte-identical with it set, and the typed flag that replaced it changes it.
/// Mutation: re-add an environment read in a consumer (for example `POOT_RATE_LIMIT_RPM` in
/// `RateLimiter::new`); that variable changes `rpm=` in the child's output and its row goes red.
#[test]
fn former_mode_variables_have_no_effect_and_the_typed_flags_do() {
    let key_file = TempFile::new("env-key", "env-admin-key\n");
    // (the former variable, a value it used to honor, the flag that replaced it, the flag's value)
    let former: &[(&str, &str, &str, &str)] = &[
        ("POOT_SLOTS", "8", "", ""),
        ("POOT_CAP", "512", "", ""),
        ("POOT_KV_QUANT", "q8_0", "", ""),
        // The speculative-decoding variables are deleted too; the stale-name gate keeps their names out of
        // code, and `--draft-lookup` / `--draft-model` are the typed flags that replaced them.
        ("POOT_TP_GPUS", "2", "", ""),
        ("POOT_RATE_LIMIT_RPM", "60", "--rate-limit-rpm", "60"),
        ("POOT_MAX_CONNECTIONS", "7", "--max-connections", "7"),
        ("POOT_READ_TIMEOUT_SECS", "5", "--request-timeout-secs", "5"),
        ("POOT_MAX_BODY_MIB", "1", "--max-body-mib", "1"),
        ("POOT_WRITE_TIMEOUT_SECS", "5", "--write-timeout-secs", "5"),
        ("POOT_DRAIN_TIMEOUT_SECS", "5", "--drain-timeout-secs", "5"),
        (
            "POOT_LORA_ADMIN_KEY",
            "env-admin-key",
            "--lora-admin-key-file",
            key_file.path(),
        ),
        // Even the garbage values the old parsers swallowed or refused are inert now.
        ("POOT_WRITE_TIMEOUT_SECS", "0", "", ""),
        ("POOT_DRAIN_TIMEOUT_SECS", "garbage", "", ""),
        (
            "POOT_CARD327_TEST_ACCEPT_BARRIER_ADDR",
            "127.0.0.1:1",
            "",
            "",
        ),
    ];
    let baseline = config_under("", &[]);
    for &(name, value, flag, flag_value) in former {
        assert_eq!(
            config_under("", &[(name, value)]),
            baseline,
            "{name}={value} changed the configuration"
        );
        if !flag.is_empty() {
            let with_flag = config_under(&format!("{flag} {flag_value}"), &[]);
            assert_ne!(
                with_flag, baseline,
                "{flag} did not change the configuration"
            );
        }
    }
}

/// The key file path of [`the_admin_key_file_sets_the_bearer_key_and_rejects_a_wrong_one`] is read
/// when the flag parses, so a key file that is gone afterwards cannot change a parsed configuration.
#[test]
fn the_key_is_read_once_at_parse_time() {
    let key_file = TempFile::new("read-once", "read-once-key\n");
    let parsed = config(&["--lora-admin-key-file", key_file.path()]);
    assert!(Path::new(key_file.path()).exists());
    drop(key_file);
    let policy = parsed
        .lora_admin_policy(IpAddr::V4(Ipv4Addr::LOCALHOST))
        .unwrap();
    assert_eq!(policy.mode(), LoraAdminPolicyMode::BearerRequired);
}

/// The draft flags are exclusive at the parser, and the startup policy also refuses both: the state is an
/// error, not an unreachable branch. Mutation: pick the lookup policy when both are set; the row goes red.
#[test]
fn both_draft_flags_are_refused_by_the_parser_and_by_the_policy() {
    use crate::config::DraftModel;

    assert!(parse(&["--draft-lookup", "3:4", "--draft-model", "m:2"]).is_err());
    let mut both = config(&["--draft-lookup", "3:4"]);
    both.draft_model = Some(DraftModel {
        path: "m".to_string(),
        k: std::num::NonZeroUsize::new(2).unwrap(),
    });
    let error = crate::startup::draft_policy(&both).expect_err("both draft flags");
    assert!(error.to_string().contains("exclusive"), "{error}");
}

/// `--draft-mtp K` names the model's own MTP layer with a required K, and the policy it builds
/// carries the verify window as its hidden-state carry window. Without it there is no MTP policy.
/// Mutation: build `DraftPolicy::Off` for the flag; the first assertion is red.
#[test]
fn the_draft_mtp_flag_builds_the_mtp_policy_with_its_carry_window() {
    let policy = crate::startup::draft_policy(&config(&["--draft-mtp", "2"])).unwrap();
    let DraftPolicy::Mtp { k } = &policy else {
        panic!("the flag names the MTP policy: {policy:?}");
    };
    assert_eq!(k.get(), 2);
    assert_eq!(
        policy.carry_window().map(std::num::NonZeroUsize::get),
        Some(3)
    );
    assert!(matches!(
        crate::startup::draft_policy(&config(&[])).unwrap(),
        DraftPolicy::Off
    ));
}

/// The placement flag defaults to the one default device and parses a device group strictly: the kind,
/// then at least two distinct GPU ordinals, kept in the order given because the order is the rank order.
/// Mutation: accept a repeated ordinal or a single GPU for a group; those rows go red.
#[test]
fn the_placement_flag_parses_a_device_group_strictly() {
    use crate::config::PlacementSpec;

    assert_eq!(config(&[]).placement, PlacementSpec::Single);
    assert_eq!(
        config(&["--placement", "single"]).placement,
        PlacementSpec::Single
    );
    assert_eq!(
        config(&["--placement", "pipeline:0,1"]).placement,
        PlacementSpec::Pipeline {
            ordinals: vec![0, 1]
        }
    );
    assert_eq!(
        config(&["--placement", "tensor:3,1,2"]).placement,
        PlacementSpec::Tensor {
            ordinals: vec![3, 1, 2]
        }
    );
    for bad in [
        "pipeline",
        "pipeline:",
        "pipeline:0",
        "pipeline:0,0",
        "pipeline:0,",
        "pipeline:0,x",
        "pipeline:0,-1",
        "ring:0,1",
        "tensor:",
        "single:0",
        "",
    ] {
        assert!(
            parse(&["--placement", bad]).is_err(),
            "{bad:?} must be refused"
        );
    }
}

/// `--device-timing` opens a device group timed. `wgpu` devices form no group, so no GPU opens
/// either way, and the two paths are told apart by what each checks first: the timed open refuses
/// the detail's zero bound, and the counters-only open refuses the missing capability.
///
/// Mutation: open every group with `open_group` in `startup::open_ranks`; the detailed open reports
/// the missing capability instead of the bound.
#[test]
fn device_timing_opens_a_timed_device_group() {
    use crate::config::TelemetryConfig;
    use crate::startup::open_ranks;
    use poot_llm::driver::error::{DriverError, InvalidOptions, Unsupported};

    let refusal = |telemetry| match open_ranks(BackendChoice::Wgpu, &[0, 1], telemetry) {
        Err(error) => error,
        Ok(_) => panic!("wgpu devices form no group"),
    };
    let detailed = refusal(TelemetryConfig::Detailed(DetailedTiming {
        max_retained_steps: 0,
        ..DetailedTiming::default_diagnostic()
    }));
    assert!(
        matches!(
            detailed,
            DriverError::InvalidOptions(InvalidOptions::TimingBoundZero {
                bound: "max_retained_steps"
            })
        ),
        "{detailed}"
    );
    let counters = refusal(TelemetryConfig::CountersOnly);
    assert!(
        matches!(
            counters,
            DriverError::Unsupported(Unsupported::MultiDevice { .. })
        ),
        "{counters}"
    );
}

/// POOT-1204 SC-004: `--rows` and `--max-seq` take positive whole numbers; zero and text are refused at
/// parse, naming the value. Mutation: parse them as plain `usize` (accept zero); the zero rows pass and
/// the row goes red.
#[test]
fn rows_and_max_seq_are_positive_whole_numbers() {
    let parsed = config(&["--rows", "2", "--max-seq", "1024"]);
    assert_eq!(
        (parsed.rows.map(|r| r.get()), parsed.max_seq.get()),
        (Some(2), 1024)
    );
    for flags in [
        ["--rows", "0"],
        ["--rows", "-1"],
        ["--rows", "many"],
        ["--max-seq", "0"],
    ] {
        let error = parse(&flags).expect_err("a non-positive count is refused at parse");
        assert!(error.contains(flags[1]), "{flags:?}: {error}");
    }
}

/// A single-file checkpoint has no pooling module: serving a GGUF must not read `<file>/1_Pooling`
/// (ENOTDIR) and refuse to start. A directory with a corrupt module still refuses.
#[test]
fn a_single_file_checkpoint_serves_with_the_default_pooling() {
    let dir = std::env::temp_dir().join(format!("poot-served-pooling-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
    let file = dir.join("model.gguf");
    std::fs::write(&file, b"gguf").unwrap();
    assert_eq!(
        crate::startup::served_pooling(&file).unwrap(),
        poot_llm::encoders::Pooling::Mean
    );
    std::fs::write(dir.join("1_Pooling").join("config.json"), "{not json").unwrap();
    assert!(crate::startup::served_pooling(&dir).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

const README_BEGIN: &str = "<!-- generated:flags:begin -->";
const README_END: &str = "<!-- generated:flags:end -->";
const README_REGEN_ENV: &str = "POOT_SERVE_README_REGEN";

/// The flag list of the crate README, one bullet per argument, written from what clap declares: the
/// name, the value's name, the doc comment and the default. A flag cannot be added, renamed or lose its
/// default without this text moving.
fn readme_flags() -> String {
    use clap::CommandFactory;
    let command = ServeConfig::command();
    let mut out = String::new();
    for arg in command.get_arguments() {
        let help = arg
            .get_help()
            .map(|help| help.to_string())
            .unwrap_or_default();
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        let value = arg
            .get_value_names()
            .and_then(|names| names.first())
            .map(|name| name.to_string());
        let takes_value = arg.get_action().takes_values();
        let name = match (arg.get_long(), &value) {
            (Some(long), Some(value)) if takes_value => format!("--{long} {value}"),
            (Some(long), _) => format!("--{long}"),
            (None, _) => format!("[{}]", arg.get_id().as_str().to_uppercase()),
        };
        let default = arg
            .get_default_values()
            .first()
            .map(|default| format!(" (default `{}`)", default.to_string_lossy()))
            .unwrap_or_default();
        out.push_str(&format!("- `{name}` - {help}{default}\n"));
    }
    out
}

fn splice_readme(page: &str, generated: &str) -> String {
    let begin = page
        .find(README_BEGIN)
        .expect("the README has the begin marker")
        + README_BEGIN.len();
    let end = page
        .find(README_END)
        .expect("the README has the end marker");
    format!("{}\n\n{generated}\n\n{}", &page[..begin], &page[end..])
}

/// The README's flag list is what clap declares (R2-C4-015: it listed 16 of 19 flags). `just
/// serve-readme-regen` rewrites it. Mutation: add a `#[arg(long)]` field to `ServeConfig`; the README
/// differs and the row fails.
#[test]
fn the_readme_flag_list_is_what_clap_declares() {
    let path = poot_test_util::manifest_dir().join("README.md");
    let page = std::fs::read_to_string(&path).expect("read the README");
    let rendered = splice_readme(&page, readme_flags().trim_end());
    if std::env::var_os(README_REGEN_ENV).is_some() {
        std::fs::write(&path, &rendered).expect("write the README");
        return;
    }
    assert!(
        page == rendered,
        "crates/poot-serve/README.md differs from the flags clap declares; run `just serve-readme-regen`"
    );
}

/// POOT-1661: `--decode-chain-steps` parses 2..=255 into `EngineArgs::chain` (default `None`),
/// refuses 0, 1, 256, negative and non-integer inputs, and conflicts with speculation and width
/// splits.
///
/// Mutations: drop `.with_decode_chain_steps(...)` in `engine_args`; admit `1` or `256` in
/// `parse_decode_chain_steps`; drop any entry from `conflicts_with_all`.
#[test]
fn the_decode_chain_steps_flag_reaches_engine_args_and_refuses_bad_values_and_conflicts() {
    assert_eq!(engine_args(&config(&[]), DraftPolicy::Off).chain, None);
    for raw in ["2", "4", "255"] {
        let parsed = config(&["--decode-chain-steps", raw]);
        assert_eq!(
            engine_args(&parsed, DraftPolicy::Off).chain,
            NonZeroUsize::new(raw.parse().unwrap())
        );
    }
    for (flags, expected) in [
        (&["--decode-chain-steps", "0"][..], "not a positive integer"),
        (&["--decode-chain-steps", "1"], "at least 2 steps"),
        (&["--decode-chain-steps", "256"], "at most 255 steps"),
        (&["--decode-chain-steps=-4"], "not a positive integer"),
        (&["--decode-chain-steps", "four"], "not a positive integer"),
        (
            &["--decode-chain-steps", "4", "--draft-lookup", "2:2"],
            "cannot be used with",
        ),
        (
            &["--decode-chain-steps", "4", "--draft-model", "draft:2"],
            "cannot be used with",
        ),
        (
            &["--decode-chain-steps", "4", "--draft-mtp", "2"],
            "cannot be used with",
        ),
        (
            &[
                "--decode-chain-steps",
                "4",
                "--wide-device",
                "vpu",
                "--wide-from",
                "2",
                "--wide-step-widths",
                "64",
                "--wide-blob-cache",
                "/tmp/blobs",
            ],
            "cannot be used with",
        ),
    ] {
        let refused = parse(flags).expect_err(&format!("{flags:?} is refused"));
        assert!(refused.contains(expected), "{flags:?}: {refused}");
    }
}

/// POOT-1770: `--hosted-weights` defaults to `auto`, accepts `auto|resident|stream`, treats `--low-ram`
/// (alone or with `--hosted-weights stream`) as `stream`, and refuses `--low-ram` combined with
/// `--hosted-weights resident` or `--hosted-weights auto` at CLI parse time.
#[test]
fn hosted_weights_and_low_ram_flags_parse_into_engine_args_and_refuse_conflicts() {
    use poot_llm::driver::HostedResidency;

    for (flags, expected) in [
        (&[][..], HostedResidency::Auto),
        (&["--hosted-weights", "auto"], HostedResidency::Auto),
        (&["--hosted-weights", "resident"], HostedResidency::Resident),
        (&["--hosted-weights", "stream"], HostedResidency::Stream),
        (&["--low-ram"], HostedResidency::Stream),
        (
            &["--low-ram", "--hosted-weights", "stream"],
            HostedResidency::Stream,
        ),
    ] {
        let parsed = config(flags);
        assert_eq!(parsed.hosted_residency(), expected, "{flags:?}");
        assert_eq!(
            engine_args(&parsed, DraftPolicy::Off).hosted_residency,
            expected,
            "{flags:?}"
        );
    }

    for (flags, expected) in [
        (
            &["--low-ram", "--hosted-weights", "resident"][..],
            "--low-ram cannot be used with --hosted-weights resident",
        ),
        (
            &["--low-ram", "--hosted-weights", "auto"],
            "--low-ram cannot be used with --hosted-weights auto",
        ),
        (
            &["--hosted-weights", "mmap"],
            "expected auto, resident or stream",
        ),
    ] {
        let refused = parse(flags).expect_err(&format!("{flags:?} must fail at parse"));
        assert!(refused.contains(expected), "{flags:?}: {refused}");
    }
}

/// POOT-1796 SC-001: `--prefill-chunk` defaults to `None`, forwards a positive integer into
/// `EngineArgs::prefill_chunk`, and refuses zero, negative, and non-numeric values at parse.
///
/// Mutation: drop `.with_prefill_chunk(...)` in `startup::engine_args`, or parse `--prefill-chunk`
/// as `usize` (accepting `0`); the assertion or zero refusal goes red.
#[test]
fn prefill_chunk_flag_reaches_engine_args_and_refuses_non_positive_values() {
    assert_eq!(
        engine_args(&config(&[]), DraftPolicy::Off).prefill_chunk,
        None
    );
    let parsed = config(&["--prefill-chunk", "512"]);
    assert_eq!(parsed.prefill_chunk, NonZeroUsize::new(512));
    assert_eq!(
        engine_args(&parsed, DraftPolicy::Off).prefill_chunk,
        NonZeroUsize::new(512)
    );
    for flags in [
        ["--prefill-chunk", "0"],
        ["--prefill-chunk", "-1"],
        ["--prefill-chunk", "many"],
    ] {
        let error = parse(&flags).expect_err("a non-positive prefill chunk is refused at parse");
        assert!(error.contains(flags[1]), "{flags:?}: {error}");
    }
}
