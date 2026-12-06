//! poot-orchestrator: a local, resumable runner for poot benchmark sweeps on rented RunPod GPUs.
//!
//! Builds the poot runner from a git ref, provisions a GPU pod (with retry), sets it up (binary,
//! harness, models, GGUFs), runs the decode-curve sweep per model in tmux, copies the result snapshots
//! into the results root (`POOT_BENCH_RESULTS`, default benchmarks/results/), and always tears the pod down.
//!
//! Every phase and per-model flag is committed to a SQLite run-state DB, so a crash resumes. The sweep
//! runs in tmux on the pod and keeps going while the orchestrator is down; resume reattaches. The pod id
//! is persisted as soon as the pod is created, and `reap` (run at the start of every `run`, or on demand)
//! terminates any pod with our name prefix that is not tied to an in-progress run.
//!
//! Decision logic (manifest parse, model selection, reap targeting, resume) is in pure, unit-tested
//! functions; the I/O wrappers (db, runpod, ssh) are thin.
//!
//! The binary is a thin `main`; the crate is a library so the pod-name types have doctests that prove a
//! pod cannot be created under a name `reap` does not own.

#![expect(unsafe_code, reason = "killpg on a spawned process group")]

mod cuda;
mod db;
mod image_resolve;
mod runpod;
mod ssh;
mod web;

mod cli;
mod clock;
mod gather;
mod hardware;
mod heal;
mod hf;
mod logging;
mod manifest;
mod shell;
mod sim;
mod workflow;

use anyhow::Result;
use clap::Parser;

use cli::{Cli, Command};
use db::Db;
use logging::{log, state_dir};
use runpod::RunPod;
use workflow::{
    cmd_exec, cmd_image, cmd_logs, cmd_reconcile, cmd_run, cmd_state_reset, cmd_status,
    cmd_watchdog, halt_now, reap, reconcile_for_status, runpod_api_key,
};

pub use db::PodOwnerPrefix;
pub use runpod::{CloudType, CreateSpec};

/// The orchestrator command line: parse `argv` and run the command.
pub fn run_from_args() -> Result<()> {
    run(Cli::parse())
}

fn run(cli: Cli) -> Result<()> {
    // Machine-wide state dir, not derived from the checkout (see `state_dir_from`).
    let state_db = cli
        .state_db
        .unwrap_or_else(|| state_dir().join("state.db").to_string_lossy().into_owned());
    // `dev` utilities (`openapi-drift`, `sim`) never open the host state database or read `RUNPOD_API_KEY`.
    if let Command::Dev(a) = &cli.command {
        return match &a.command {
            cli::DevCommand::OpenapiDrift(drift) => {
                sim::cmd_openapi_drift(&drift.url, drift.file.as_deref())
            }
            cli::DevCommand::Sim(sim_args) => {
                sim::cmd_dev_sim(&sim_args.scenario, sim_args.seed, sim_args.crash_matrix)
            }
        };
    }
    // `state reset` is run on a database of another schema, which nothing else opens.
    if let Command::State(a) = &cli.command {
        return match a.command {
            cli::StateCommand::Reset => cmd_state_reset(&state_db),
        };
    }
    let db = Db::open(&state_db)?;
    match cli.command {
        Command::Reconcile => cmd_reconcile(&db, runpod_api_key().and_then(RunPod::new)),
        Command::Watchdog => cmd_watchdog(&db, runpod_api_key().and_then(RunPod::new)),
        Command::Status => {
            workflow::gc_zombies(&db);
            reconcile_for_status(&db);
            cmd_status(&db, &state_db)
        }
        Command::Reap(a) => {
            let rp = RunPod::new(runpod_api_key()?)?;
            let n = reap(&db, &rp, a.all)?;
            log(format!("reaped {n} orphan pod(s)"));
            Ok(())
        }
        Command::Run(a) => cmd_run(db, state_db, a),
        Command::Serve(s) => {
            workflow::gc_zombies(&db);
            web::serve(db, &s.addr)
        }
        Command::Image(a) => cmd_image(&a),
        Command::Logs(a) => cmd_logs(&a),
        Command::Exec(a) => cmd_exec(&db, &state_db, a),
        Command::Halt(a) => halt(&db, &a),
        Command::State(_) => unreachable!("`state` is dispatched before the database is opened"),
        Command::Dev(_) => unreachable!("`dev` is dispatched before the database is opened"),
    }
}

/// `halt`: latch, or lift by id, the durable spend halt. `--now` also deletes every pod this state database owns,
/// which needs the API key, and clearing a `payment` halt checks the live balance reserve first; non-payment latches
/// and clears need nothing but the state database.
fn halt(db: &Db, args: &cli::HaltArgs) -> Result<()> {
    halt_with(
        db,
        args,
        || runpod_api_key().and_then(RunPod::new),
        clock::now_secs(),
    )
}

fn halt_with(
    db: &Db,
    args: &cli::HaltArgs,
    make_rp: impl FnOnce() -> Result<RunPod>,
    now: i64,
) -> Result<()> {
    use anyhow::Context as _;
    use db::{ClearHaltOutcome, HaltKind};

    if args.list {
        let history = db.halt_history()?;
        if history.is_empty() {
            log("no halt was ever latched");
        }
        for record in history {
            let state = match (record.cleared_at, record.clear_reason.as_deref()) {
                (Some(at), Some(why)) => format!("cleared {} ({why})", clock::iso_from_secs(at)),
                (Some(at), None) => format!("cleared {}", clock::iso_from_secs(at)),
                (None, _) => "LATCHED".to_string(),
            };
            println!(
                "{}  {:8}  set {}  {state}  {}",
                record.id,
                record.halt.kind.as_str(),
                clock::iso_from_secs(record.halt.at),
                record.halt.reason
            );
        }
        return Ok(());
    }
    if let Some(id) = args.clear {
        let reason = args
            .reason
            .as_deref()
            .context("`halt --clear <id>` requires `--reason <text>`")?;
        let Some(record) = db.halt_by_id(id)? else {
            anyhow::bail!("no halt with id {id} (run `poot-orchestrator halt --list`)");
        };
        if let Some(cleared_at) = record.cleared_at {
            anyhow::bail!(
                "halt {id} ({}) was already cleared at {}",
                record.halt.kind,
                clock::iso_from_secs(cleared_at)
            );
        }
        let outcome = if record.halt.kind == HaltKind::Payment {
            let rp = make_rp().context("clearing a payment halt requires a live balance check")?;
            runpod::verify_reserve_for_payment_clear(db, &rp, id, reason, now)?
        } else {
            db.clear_halt_by_id(id, reason, now)?
        };
        match outcome {
            ClearHaltOutcome::Cleared(kind) => {
                let remaining = db.spend_halts()?;
                if !remaining.is_empty() {
                    log(format!(
                        "halt {id} ({kind}) cleared ({reason}); {} halt(s) remain latched ({})",
                        remaining.len(),
                        runpod::format_halts(&remaining)
                    ));
                } else {
                    log(format!(
                        "halt {id} ({kind}) cleared ({reason}): creates are allowed again"
                    ));
                }
                return Ok(());
            }
            ClearHaltOutcome::AlreadyCleared { cleared_at, .. } => {
                anyhow::bail!(
                    "halt {id} was already cleared at {}",
                    clock::iso_from_secs(cleared_at)
                );
            }
            ClearHaltOutcome::NotFound => {
                anyhow::bail!("no halt with id {id} (run `poot-orchestrator halt --list`)");
            }
        }
    }
    let reason = args
        .reason
        .as_deref()
        .context("`halt` requires `--reason <text>`")?;
    let kind = if args.now {
        HaltKind::Now
    } else {
        HaltKind::Drain
    };
    db.latch_halt(kind, reason, now)?;
    log(format!(
        "halt latched ({kind}: {reason}): every create is refused until `halt --clear <id> --reason <text>`"
    ));
    if args.now {
        let rp = make_rp()?;
        let n = halt_now(db, &rp, &clock::SystemClock::start())?;
        log(format!("deleted {n} pod(s)"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{exec_run_id_from, iso_from_secs, iso_in_minutes, now_iso, secs_from_iso};
    use crate::logging::{
        LogKind, LogState, classify_log_kind, classify_log_state, safe_log_name, state_dir_from,
    };
    use crate::manifest::{parse_manifest_models, select_models};
    use crate::workflow::{
        PodState, Resume, build_exec_create_env, finish_status_output, parse_env_pair,
        reap_targets, resume_decision,
    };
    use std::path::PathBuf;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use crate::db::{ExecOwner, ReapProtection, Run};
    use crate::runpod::{CloudType, CreateSpec, Pod, PodSsh, PodStatus, SshEndpoint};

    /// `halt --drain --reason ...` latches in the state database with no network and no API key, a second latch of
    /// the same kind does not re-date the first, and `halt --clear <id> --reason ...` lifts only the named halt and
    /// records its clear reason. Mutation: make `halt_with` skip `latch_halt` or ignore `id` on clear and this goes
    /// red.
    #[test]
    fn halt_latches_and_clears_in_the_state_database() {
        let db = Db::open(":memory:").unwrap();
        let args = |argv: &[&str]| {
            let mut full = vec!["poot-orchestrator", "halt"];
            full.extend_from_slice(argv);
            match Cli::try_parse_from(full).unwrap().command {
                Command::Halt(args) => args,
                _ => panic!("halt parses to Command::Halt"),
            }
        };
        let no_rp = || -> Result<RunPod> { panic!("offline halt must not construct RunPod") };
        halt_with(
            &db,
            &args(&["--drain", "--reason", "operator pause"]),
            no_rp,
            100,
        )
        .unwrap();
        let latched = db.spend_halt().unwrap().expect("a halt is latched");
        assert_eq!(latched.kind, db::HaltKind::Drain);
        assert_eq!(latched.reason, "operator pause");
        halt_with(&db, &args(&["--drain", "--reason", "second"]), no_rp, 110).unwrap();
        assert_eq!(db.spend_halt().unwrap().unwrap().at, 100);
        db.latch_halt(db::HaltKind::Burn, "burn spike", 120)
            .unwrap();

        halt_with(
            &db,
            &args(&["--clear", "1", "--reason", "pause ended"]),
            no_rp,
            130,
        )
        .unwrap();
        assert_eq!(
            db.spend_halt().unwrap().map(|h| h.kind),
            Some(db::HaltKind::Burn),
            "clearing id 1 must leave id 2 latched"
        );
        halt_with(
            &db,
            &args(&["--clear", "2", "--reason", "burn verified"]),
            no_rp,
            140,
        )
        .unwrap();
        assert!(db.spend_halt().unwrap().is_none());
        // Clearing an already-cleared or nonexistent id is refused.
        assert!(
            halt_with(
                &db,
                &args(&["--clear", "2", "--reason", "again"]),
                no_rp,
                145,
            )
            .is_err()
        );
        assert!(
            halt_with(
                &db,
                &args(&["--clear", "99", "--reason", "missing"]),
                no_rp,
                146,
            )
            .is_err()
        );
        halt_with(&db, &args(&["--list"]), no_rp, 150).unwrap();
        let history = db.halt_history().unwrap();
        assert_eq!(history.len(), 2, "listing keeps cleared halts");
        assert_eq!(history[0].cleared_at, Some(130));
        assert_eq!(history[0].clear_reason.as_deref(), Some("pause ended"));
        assert_eq!(history[1].cleared_at, Some(140));
        assert_eq!(history[1].clear_reason.as_deref(), Some("burn verified"));

        // Clearing one halt while multiple remain logs every remaining latched halt.
        let log_dir =
            std::env::temp_dir().join(format!("poot-halt-clear-log-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&log_dir);
        std::fs::create_dir_all(&log_dir).unwrap();
        let log_path = log_dir.join("halt.log");
        logging::set_log_sink(&log_path);
        db.latch_halt(db::HaltKind::Drain, "drain first", 200)
            .unwrap();
        db.latch_teardown_halt("pod-stuck-1", "502 on delete", 210)
            .unwrap();
        db.latch_teardown_halt("pod-stuck-2", "timeout on delete", 220)
            .unwrap();
        let drain_id = db
            .halt_history()
            .unwrap()
            .into_iter()
            .find(|r| r.cleared_at.is_none() && r.halt.kind == db::HaltKind::Drain)
            .unwrap()
            .id;
        halt_with(
            &db,
            &args(&["--clear", &drain_id.to_string(), "--reason", "drained"]),
            no_rp,
            230,
        )
        .unwrap();
        let logged = std::fs::read_to_string(&log_path).unwrap();
        let _ = std::fs::remove_dir_all(&log_dir);
        assert!(logged.contains("2 halt(s) remain latched"), "{logged}");
        assert!(
            logged.contains("teardown: pod pod-stuck-1 could not be deleted: 502 on delete"),
            "{logged}"
        );
        assert!(
            logged.contains("teardown: pod pod-stuck-2 could not be deleted: timeout on delete"),
            "{logged}"
        );
    }

    /// POOT-1683 (items 1 & 2): `halt --now --reason` records the operator's reason and deletes owned pods on the
    /// mock; `--clear <id> --reason` clears only row `<id>`; and clearing a `payment` (`account`) halt requires a
    /// live `GET /v2/billing/balance` read showing the reserve is restored over live commitments.
    #[test]
    fn clearing_a_payment_halt_requires_a_live_balance_restoring_the_reserve() {
        use crate::runpod::mock::Mock;
        use crate::runpod::{SpendGuard, SpendLimits, SpendPolicy, SpendRefusal};
        use crate::workflow::PodCreate as _;

        let mock = Mock::start();
        let db = Db::open(":memory:").unwrap();
        let args = |argv: &[&str]| {
            let mut full = vec!["poot-orchestrator", "halt"];
            full.extend_from_slice(argv);
            match Cli::try_parse_from(full).unwrap().command {
                Command::Halt(args) => args,
                _ => panic!("halt parses to Command::Halt"),
            }
        };
        let make_rp = || RunPod::with_base("key".into(), mock.base.clone());
        let policy = SpendPolicy {
            budget_usd: 10.0,
            max_burn_usd_per_hour: 3.0,
            max_pod_age: Duration::from_secs(3 * 3600),
        };
        let guard = SpendGuard::new(
            make_rp().unwrap(),
            &db,
            policy,
            SpendLimits::STANDARD,
            || 1_000_000,
        );
        let owner = db.pod_owner_prefix().unwrap();
        let env = std::collections::HashMap::new();
        let spec = CreateSpec {
            owner: &owner,
            run_id: "run-1",
            class: "NVIDIA GeForce RTX 3090",
            image: "img",
            gpu_type_id: "NVIDIA GeForce RTX 3090",
            cloud_type: CloudType::Community,
            gpu_count: 1,
            container_disk_gb: 10,
            ports: &["22/tcp"],
            env: &env,
            network_volume_id: None,
            data_center_ids: &[],
        };

        // 1. Rent one live pod (`0.22 * 3h = 0.66` USD remaining commitment), then hit 402 on a second create.
        guard.create_pod(&spec).unwrap();
        mock.state.lock().unwrap().create = (
            402,
            r#"{"title":"Payment Required","status":402,"detail":"insufficient balance"}"#.into(),
        );
        guard.create_pod(&spec).unwrap_err();
        assert_eq!(
            db.spend_halt().unwrap().unwrap().kind,
            db::HaltKind::Payment
        );

        // 2. Also latch `halt --now --reason` on a separate DB to verify `--now` records its reason and deletes pods.
        {
            let now_mock = Mock::start();
            now_mock.state.lock().unwrap().rented = Some(vec![(
                "pod-owned".into(),
                db.pod_owner_prefix().unwrap().intent_name(9),
            )]);
            halt_with(
                &db,
                &args(&["--drain", "--reason", "hold creates"]),
                || RunPod::with_base("key".into(), now_mock.base.clone()),
                1_000_001,
            )
            .unwrap();
            // Clear the drain (`id = 2`) offline; `payment` (`id = 1`) must remain latched!
            halt_with(
                &db,
                &args(&["--clear", "2", "--reason", "lifted drain only"]),
                || Err(anyhow::anyhow!("no key needed for non-payment clear")),
                1_000_002,
            )
            .unwrap();
            assert_eq!(
                db.spend_halt().unwrap().unwrap().kind,
                db::HaltKind::Payment
            );
        }

        // 3. Clearing `payment` (`id = 1`) without a key or with an unreadable balance fails and keeps it latched.
        assert!(
            halt_with(
                &db,
                &args(&["--clear", "1", "--reason", "no key"]),
                || Err(anyhow::anyhow!("RUNPOD_API_KEY is not set")),
                1_000_003,
            )
            .is_err()
        );
        mock.state.lock().unwrap().balance = None;
        let unreadable = halt_with(
            &db,
            &args(&["--clear", "1", "--reason", "api down"]),
            make_rp,
            1_000_004,
        )
        .unwrap_err();
        assert!(
            matches!(
                unreadable.downcast_ref::<SpendRefusal>(),
                Some(SpendRefusal::BalanceUnreadable(_))
            ),
            "{unreadable:#}"
        );
        assert_eq!(
            db.spend_halt().unwrap().unwrap().kind,
            db::HaltKind::Payment
        );

        // 4. Balance 1.50 USD leaves `1.50 - 0.66 = 0.84 < 1.00 + 0.22*(10/60)` reserve: clear is refused!
        mock.state.lock().unwrap().balance = Some(1.50);
        let below = halt_with(
            &db,
            &args(&["--clear", "1", "--reason", "not enough top-up"]),
            make_rp,
            1_000_005,
        )
        .unwrap_err();
        assert!(
            matches!(
                below.downcast_ref::<SpendRefusal>(),
                Some(SpendRefusal::BelowReserve { .. })
            ),
            "{below:#}"
        );
        assert_eq!(
            db.spend_halt().unwrap().unwrap().kind,
            db::HaltKind::Payment
        );

        // 5. Balance topped up to 5.00 USD restores the reserve: clear succeeds and records its reason.
        mock.state.lock().unwrap().balance = Some(5.00);
        mock.state.lock().unwrap().create = (201, crate::runpod::mock::POD_WITH_PRICE.to_string());
        let reads_before = mock.count("GET /v2/billing/balance");
        halt_with(
            &db,
            &args(&["--clear", "1", "--reason", "topped up to 5 USD"]),
            make_rp,
            1_000_006,
        )
        .unwrap();
        assert_eq!(
            mock.count("GET /v2/billing/balance"),
            reads_before + 1,
            "clearing a payment halt must read the live balance"
        );
        assert!(db.spend_halt().unwrap().is_none());
        let cleared = db.halt_by_id(1).unwrap().unwrap();
        assert_eq!(cleared.cleared_at, Some(1_000_006));
        assert_eq!(cleared.clear_reason.as_deref(), Some("topped up to 5 USD"));
        guard.create_pod(&spec).expect("creates are allowed again");
    }

    /// SC-001: the `verify-batch` subcommand no longer exists, so the parser refuses it as an unknown
    /// subcommand. Re-adding a `VerifyBatch` arm to `Command` makes the parse succeed and this red.
    #[test]
    fn verify_batch_is_an_unknown_subcommand() {
        let err = match Cli::try_parse_from([
            "poot-orchestrator",
            "verify-batch",
            "--manifest",
            "batch.toml",
            "--remote-available-parallelism",
            "4",
        ]) {
            Ok(_) => panic!("verify-batch must not parse"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), clap::error::ErrorKind::InvalidSubcommand);
        assert!(err.to_string().contains("verify-batch"), "{err}");
    }

    const MANIFEST: &str = r#"
[suite]
models_dir = "/x"
[[scenario]]
id = "decode-curve"
[[model]]
id = "qwen2.5-0.5b"
hf_repo = "Qwen/Qwen2.5-0.5B-Instruct"
local_dir = "qwen2.5-0.5b-instruct"
frameworks.poot = { support = true, precision = "bf16" }
frameworks.candle = { support = true, precision = "bf16" }
[[model]]
id = "deepseek-v2"
hf_repo = "deepseek-ai/DeepSeek-V2-Lite"
frameworks.poot = { support = false, reason = "MoE host route" }
[[model]]
id = "phi-4"
hf_repo = "microsoft/phi-4"
frameworks.poot = { support = false, reason = "no Phi3 decode tracer" }
frameworks.transformers = { support = true, precision = "bf16" }
"#;

    fn pod(id: &str, name: &str, ip: Option<&str>, port22: Option<u16>) -> Pod {
        Pod {
            id: id.into(),
            name: name.into(),
            status: PodStatus::Running,
            ssh: PodSsh {
                direct: ip.zip(port22).map(|(host, port)| SshEndpoint {
                    host: host.into(),
                    port,
                }),
            },
            cuda_version: None,
            cost_per_hr: None,
            created_at: None,
        }
    }

    #[test]
    fn state_dir_prefers_xdg_state_home() {
        assert_eq!(
            state_dir_from(Some("/var/lib/xdg"), Some("/users/u")),
            PathBuf::from("/var/lib/xdg/poot-orchestrator")
        );
    }

    #[test]
    fn status_treats_a_closed_output_pipe_as_a_successful_short_read() {
        let broken_pipe = std::io::Error::from(std::io::ErrorKind::BrokenPipe);
        assert!(finish_status_output(Err(broken_pipe)).is_ok());

        let other = std::io::Error::other("status sink failed");
        assert!(finish_status_output(Err(other)).is_err());
    }

    #[test]
    fn state_dir_falls_back_to_home_local_state() {
        assert_eq!(
            state_dir_from(None, Some("/users/u")),
            PathBuf::from("/users/u/.local/state/poot-orchestrator")
        );
    }

    #[test]
    fn state_dir_ignores_empty_or_relative_xdg() {
        // XDG requires an absolute path; anything else is treated as unset.
        for bad in ["", "   ", "relative/state"] {
            assert_eq!(
                state_dir_from(Some(bad), Some("/users/u")),
                PathBuf::from("/users/u/.local/state/poot-orchestrator"),
                "XDG_STATE_HOME={bad:?} should be ignored"
            );
        }
    }

    #[test]
    fn state_dir_last_resort_when_no_home() {
        assert_eq!(
            state_dir_from(None, None),
            PathBuf::from("/tmp/poot-orchestrator")
        );
        assert_eq!(
            state_dir_from(None, Some("")),
            PathBuf::from("/tmp/poot-orchestrator")
        );
    }

    /// Builds from different worktrees must resolve to the same state dir so `reap` sees every pod;
    /// only the env decides.
    #[test]
    fn state_dir_is_identical_across_worktrees() {
        let a = state_dir_from(None, Some("/users/u"));
        let b = state_dir_from(None, Some("/users/u"));
        assert_eq!(a, b);
        // not under any checkout
        assert!(!a.to_string_lossy().contains("worktree"));
        assert!(!a.to_string_lossy().contains(".orchestrator"));
    }

    #[test]
    fn parse_env_pair_splits_on_first_equals() {
        assert_eq!(
            parse_env_pair("NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics").unwrap(),
            (
                "NVIDIA_DRIVER_CAPABILITIES".into(),
                "compute,utility,graphics".into()
            )
        );
        assert_eq!(
            parse_env_pair("FOO=a=b=c").unwrap(),
            ("FOO".into(), "a=b=c".into())
        );
    }

    #[test]
    fn parse_env_pair_rejects_missing_equals_or_empty_key() {
        assert!(parse_env_pair("NOEQUALS").is_err());
        assert!(parse_env_pair("=novaluekey").is_err());
    }

    #[test]
    fn build_exec_create_env_defaults_driver_caps_and_keeps_public_key() {
        let env = build_exec_create_env("ssh-ed25519 AAAA", &[]).unwrap();
        assert_eq!(
            env.get("PUBLIC_KEY").map(String::as_str),
            Some("ssh-ed25519 AAAA")
        );
        assert_eq!(
            env.get("NVIDIA_DRIVER_CAPABILITIES").map(String::as_str),
            Some("compute,utility,graphics")
        );
    }

    #[test]
    fn build_exec_create_env_merges_overrides_and_protects_public_key() {
        let extra = vec![
            "NVIDIA_DRIVER_CAPABILITIES=all".to_string(),
            "FOO=bar".to_string(),
            "PUBLIC_KEY=should-not-win".to_string(),
        ];
        let env = build_exec_create_env(" real-key \n", &extra).unwrap();
        assert_eq!(env.get("PUBLIC_KEY").map(String::as_str), Some("real-key"));
        assert_eq!(
            env.get("NVIDIA_DRIVER_CAPABILITIES").map(String::as_str),
            Some("all")
        );
        assert_eq!(env.get("FOO").map(String::as_str), Some("bar"));
    }

    /// `build_exec_create_env` -> `create_pod_body` must put the default driver-caps pair on the REST v2
    /// `env` object (not a GraphQL key/value array).
    #[test]
    fn exec_create_pod_body_includes_default_driver_caps_as_rest_object() {
        use runpod::create_pod_body;
        let env = build_exec_create_env("ssh-ed25519 AAAA", &[]).unwrap();
        let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
        let spec = CreateSpec {
            owner: &owner,
            run_id: "exec-test",
            class: "NVIDIA RTX A5000",
            image: "ghcr.io/kikijiki/poot-bench:latest",
            gpu_type_id: "NVIDIA RTX A5000",
            cloud_type: CloudType::Secure,
            gpu_count: 1,
            container_disk_gb: 40,
            ports: &["22/tcp"],
            env: &env,
            network_volume_id: None,
            data_center_ids: &[],
        };
        let body = create_pod_body(&spec, "n");
        let env_val = &body["env"];
        assert!(
            env_val.is_object(),
            "REST env must be object, got {env_val}"
        );
        assert!(
            !env_val.is_array(),
            "REST env must not be a GraphQL-style [{{key,value}}] array: {env_val}"
        );
        assert_eq!(
            env_val["NVIDIA_DRIVER_CAPABILITIES"].as_str(),
            Some("compute,utility,graphics")
        );
        assert_eq!(env_val["PUBLIC_KEY"].as_str(), Some("ssh-ed25519 AAAA"));
    }

    #[test]
    fn parse_manifest_picks_models_and_support() {
        let ms = parse_manifest_models(MANIFEST).unwrap();
        assert_eq!(ms.len(), 3);
        let q = ms.iter().find(|m| m.id == "qwen2.5-0.5b").unwrap();
        assert!(q.poot_supported);
        assert!(q.any_framework_supported);
        assert_eq!(q.hf_repo.as_deref(), Some("Qwen/Qwen2.5-0.5B-Instruct"));
        // dir_name follows local_dir (matches the harness's MODELS_DIR/<dir>).
        assert_eq!(q.dir_name(), "qwen2.5-0.5b-instruct");
        let ds = ms.iter().find(|m| m.id == "deepseek-v2").unwrap();
        assert!(!ds.poot_supported);
        assert!(!ds.any_framework_supported); // only frameworks.poot is declared, and it's false
        assert_eq!(ds.dir_name(), "deepseek-v2"); // no local_dir -> falls back to id
        // phi-4: poot cannot run it, but transformers can; select_models accepts it when requested.
        let p4 = ms.iter().find(|m| m.id == "phi-4").unwrap();
        assert!(!p4.poot_supported);
        assert!(p4.any_framework_supported);
    }

    #[test]
    fn select_models_default_is_supported_only() {
        let ms = parse_manifest_models(MANIFEST).unwrap();
        let sel = select_models(&ms, None).unwrap();
        assert_eq!(
            sel.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["qwen2.5-0.5b"]
        );
    }

    #[test]
    fn select_models_rejects_unknown_and_unsupported() {
        let ms = parse_manifest_models(MANIFEST).unwrap();
        assert!(select_models(&ms, Some("nope")).is_err());
        // deepseek-v2 has no supporting framework, so it is rejected.
        assert!(select_models(&ms, Some("deepseek-v2")).is_err());
        assert_eq!(select_models(&ms, Some("qwen2.5-0.5b")).unwrap().len(), 1);
    }

    #[test]
    fn select_models_accepts_explicit_poot_unsupported_model_with_other_framework_support() {
        // phi-4: poot support = false but transformers = true. An explicit --models request succeeds;
        // only the default selection is poot-supported-only.
        let ms = parse_manifest_models(MANIFEST).unwrap();
        let sel = select_models(&ms, Some("phi-4")).unwrap();
        assert_eq!(
            sel.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["phi-4"]
        );
    }

    #[test]
    fn exec_run_ids_keep_seconds_prefix_but_are_unique_within_a_second() {
        let t0 = UNIX_EPOCH + Duration::new(1_788_523_412, 42);
        let t1 = UNIX_EPOCH + Duration::new(1_788_523_412, 43);
        let a = exec_run_id_from(t0, 1234, 0);
        let b = exec_run_id_from(t0, 1234, 1);
        let c = exec_run_id_from(t1, 1234, 0);
        let d = exec_run_id_from(t0, 5678, 0);

        assert_eq!(a, "exec-1788523412-000000042-1234-0");
        assert!(a.starts_with("exec-1788523412-"));
        assert_ne!(
            a, b,
            "same-process exec starts in the same second use the sequence"
        );
        assert_ne!(a, c, "same-second timestamps keep subsecond precision");
        assert_ne!(a, d, "parallel exec processes use the pid in the run id");
    }

    #[test]
    fn pod_parses_from_runpod_rest_json() {
        // Validates the serde field names of the v2 pod (status, ssh.direct).
        let json = r#"{
            "id": "abc123",
            "name": "poot-bench-run-a1",
            "status": "RUNNING",
            "ssh": {"proxy": null, "direct": {"host": "194.26.0.7", "port": 40123,
                    "username": "root", "command": "ssh -p 40123 root@194.26.0.7"}},
            "image": "ghcr.io/kikijiki/poot-bench:latest",
            "extraFieldWeIgnore": 42
        }"#;
        let pod: Pod = serde_json::from_str(json).unwrap();
        assert_eq!(pod.id, "abc123");
        assert_eq!(pod.status, PodStatus::Running);
        assert_eq!(pod.ssh_endpoint(), Some(("194.26.0.7".into(), 40123)));
        // A booting pod (no direct ssh yet) reports no endpoint.
        let booting: Pod =
            serde_json::from_str(r#"{"id":"x","name":"poot-bench-x","status":"STARTING"}"#)
                .unwrap();
        assert_eq!(booting.ssh_endpoint(), None);
    }

    #[test]
    fn ssh_endpoint_needs_ip_and_port() {
        assert_eq!(
            pod("p", "n", Some("1.2.3.4"), Some(40000)).ssh_endpoint(),
            Some(("1.2.3.4".into(), 40000))
        );
        assert_eq!(pod("p", "n", None, Some(40000)).ssh_endpoint(), None);
        assert_eq!(pod("p", "n", Some("1.2.3.4"), None).ssh_endpoint(), None);
        assert_eq!(pod("p", "n", Some(""), Some(40000)).ssh_endpoint(), None);
    }

    #[test]
    fn reap_targets_kills_prefixed_orphans_only() {
        let prefix = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
        let pods = vec![
            pod("a", &prefix.intent_name(1), None, None), // orphan (prefixed, not live)
            pod("b", &prefix.intent_name(2), None, None), // live
            pod("c", "someones-other-pod", None, None),   // not ours - never touch
        ];
        let protection = ReapProtection {
            pod_ids: vec!["b".to_string()],
            ..ReapProtection::default()
        };
        assert_eq!(
            reap_targets(&pods, &prefix, &protection, false),
            vec!["a".to_string()]
        );
        // force kills all prefixed pods, never the foreign one.
        let mut forced = reap_targets(&pods, &prefix, &protection, true);
        forced.sort();
        assert_eq!(forced, vec!["a".to_string(), "b".to_string()]);
    }

    /// A cloud-visible pod is protected at every moment from its create on: by its open intent while the
    /// create has no answer, and by its run once the answer closes the intent (one transaction). Mutations: drop `open_intent_names` from `reap_targets`, or the run attach from
    /// `intent_created`, and a live run's pod is reaped.
    #[test]
    fn reap_protects_a_cloud_visible_pod_before_and_after_its_create_answers() {
        let db = Db::open(":memory:").unwrap();
        let run_id = "exec-1788530213-892720615-3077622-0";
        let exec = provisioning_exec(run_id);
        db.create_run_with_owner(&exec, Some(&ExecOwner::current().unwrap()))
            .unwrap();
        let intent = exec_intent(&db, run_id);
        let prefix = db.pod_owner_prefix().unwrap();
        let pods = vec![pod(
            "4dmn0aykzpftwj",
            &prefix.intent_name(intent),
            None,
            None,
        )];
        let targets = |db: &Db| reap_targets(&pods, &prefix, &db.reap_protection().unwrap(), false);
        assert!(targets(&db).is_empty(), "the open intent names the pod");

        db.intent_created(intent, "4dmn0aykzpftwj", 0.22, 100)
            .unwrap();
        assert!(db.open_intents().unwrap().is_empty());
        assert!(
            targets(&db).is_empty(),
            "the closed intent made the pod its run's"
        );
    }

    fn provisioning_exec(run_id: &str) -> Run {
        Run {
            id: run_id.into(),
            kind: "exec".into(),
            git_ref: "abc".into(),
            scenario: "provisioning regression".into(),
            repeats: 1,
            models: vec![],
            gpu_types: "NVIDIA L40S".into(),
            image: "img".into(),
            status: "new".into(),
            pod_id: None,
        }
    }

    fn exec_intent(db: &Db, run_id: &str) -> i64 {
        db.insert_intent(
            &db::NewIntent {
                plan_id: run_id,
                class: "NVIDIA L40S",
                gpu: "NVIDIA L40S",
                cloud: "SECURE",
                rate: 0.22,
                expires_at: 90 + 3 * 3600,
            },
            90,
        )
        .unwrap()
    }

    #[test]
    fn post_cloud_db_snapshot_closes_incident_ordering_race() {
        let db = Db::open(":memory:").unwrap();
        let run_id = "exec-1788530213-892720615-3077622-0";
        let exec = Run {
            id: run_id.into(),
            kind: "exec".into(),
            git_ref: "885c0279".into(),
            scenario: "card 149 live provisioning".into(),
            repeats: 1,
            models: vec![],
            gpu_types: "NVIDIA L40S".into(),
            image: "img".into(),
            status: "new".into(),
            pod_id: None,
        };
        db.create_run_with_owner(&exec, Some(&ExecOwner::current().unwrap()))
            .unwrap();

        // Stale pre-list snapshot (the old ID-only implementation): the live row exists but the run does not
        // record its pod yet.
        let stale = ReapProtection {
            pod_ids: db.live_pod_ids().unwrap(),
            ..ReapProtection::default()
        };
        let prefix = db.pod_owner_prefix().unwrap();
        let cloud = vec![pod("4dmn0aykzpftwj", &prefix.intent_name(1), None, None)];
        assert_eq!(
            reap_targets(&cloud, &prefix, &stale, false),
            vec!["4dmn0aykzpftwj".to_string()],
            "the old ID-only snapshot deterministically reproduces the wrongful target"
        );

        // The run records its pod after the cloud snapshot; current reap reads protection afterwards.
        db.set_pod(run_id, "4dmn0aykzpftwj", None, None).unwrap();
        let current = db.reap_protection().unwrap();
        assert!(reap_targets(&cloud, &prefix, &current, false).is_empty());
        assert_eq!(db.run_status(run_id).unwrap().as_deref(), Some("new"));
    }

    #[test]
    fn resume_decision_branches() {
        let mut r = Run {
            id: "r".into(),
            kind: "sweep".into(),
            git_ref: "x".into(),
            scenario: "s".into(),
            repeats: 1,
            models: vec![],
            gpu_types: "g".into(),
            image: "i".into(),
            status: "sweeping".into(),
            pod_id: Some("p".into()),
        };
        assert_eq!(
            resume_decision(&r, PodState::Ready("h".into(), 22)),
            Resume::Reattach("h".into(), 22)
        );
        assert_eq!(resume_decision(&r, PodState::Gone), Resume::AbortStale);
        // Booting or unknowable is not gone: a booting pod is waited for.
        assert_eq!(resume_decision(&r, PodState::Booting), Resume::AwaitBoot);
        assert_eq!(resume_decision(&r, PodState::Unknown), Resume::Leave);
        r.pod_id = None;
        assert_eq!(resume_decision(&r, PodState::Gone), Resume::Reprovision);
    }

    /// The one resumable run of `run`'s request, as another process would see it once `run`'s owner died.
    fn resumable(db: &Db, run: &Run) -> Option<Run> {
        db.set_owner(&run.id, &ExecOwner::current().unwrap())
            .unwrap();
        let asker = Run {
            id: "asker".into(),
            ..run.clone()
        };
        db.resumable_runs(&asker, |_| db::runs::OwnerLiveness::Dead)
            .unwrap()
            .into_iter()
            .map(|(run, _)| run)
            .next()
    }

    #[test]
    fn db_state_machine_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("pbo-test-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let db = Db::open(tmp.to_str().unwrap()).unwrap();
        let run = Run {
            id: "run-id-column".into(),
            kind: "sweep".into(),
            git_ref: "git-ref-column".into(),
            scenario: "scenario-column".into(),
            repeats: 1,
            models: vec!["model-column-a".into(), "model-column-b".into()],
            gpu_types: "gpu-types-column".into(),
            image: "image-column".into(),
            status: "new".into(),
            pod_id: None,
        };
        db.create_run(&run).unwrap();
        let assert_run_fields = |actual: &Run, pod_id: Option<&str>| {
            assert_eq!(actual.id, run.id);
            assert_eq!(actual.git_ref, run.git_ref);
            assert_eq!(actual.scenario, run.scenario);
            assert_eq!(actual.models, run.models);
            assert_eq!(actual.gpu_types, run.gpu_types);
            assert_eq!(actual.image, run.image);
            assert_eq!(actual.status, run.status);
            assert_eq!(actual.pod_id.as_deref(), pod_id);
            assert_eq!(actual.kind, run.kind);
        };
        let active = resumable(&db, &run).unwrap();
        assert_run_fields(&active, None);
        // pod recorded -> shows up as a live id
        db.set_pod(
            "run-id-column",
            "pod-id-column",
            Some("stale-db-host-column"),
            Some(40000),
        )
        .unwrap();
        assert_run_fields(&resumable(&db, &run).unwrap(), Some("pod-id-column"));
        assert_eq!(
            db.live_pod_ids().unwrap(),
            vec!["pod-id-column".to_string()]
        );
        let recent = db.recent_runs(1).unwrap();
        assert_eq!(recent.len(), 1);
        assert_run_fields(&recent[0].0, Some("pod-id-column"));
        assert_eq!(recent[0].1, db.dashboard(1).unwrap()[0].updated_at);
        // per-model flags roundtrip
        assert!(
            !db.model_state("run-id-column", "model-column-b")
                .unwrap()
                .setup_done
        );
        db.set_model_setup("run-id-column", "model-column-b", true)
            .unwrap();
        db.set_model_sweep(
            "run-id-column",
            "model-column-b",
            true,
            Some("result-dir-column"),
        )
        .unwrap();
        let st = db.model_state("run-id-column", "model-column-b").unwrap();
        assert!(st.setup_done && st.sweep_done);
        assert_eq!(st.pod_run_id.as_deref(), Some("result-dir-column"));
        // terminal status -> no longer active, no longer a live pod id
        db.set_status("run-id-column", "done").unwrap();
        assert!(resumable(&db, &run).is_none());
        assert!(db.live_pod_ids().unwrap().is_empty());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn pod_id_for_run_resolves_the_current_pod_for_the_sigterm_handler() {
        // Card 230: unlike `live_pod_ids`, `pod_id_for_run` must not filter on run status.
        let tmp = std::env::temp_dir().join(format!("pbo-pidfor-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let db = Db::open(tmp.to_str().unwrap()).unwrap();
        let run = Run {
            id: "run-pid".into(),
            kind: "sweep".into(),
            git_ref: "abc".into(),
            scenario: "decode-128".into(),
            repeats: 1,
            models: vec!["qwen2.5-0.5b".into()],
            gpu_types: "RTX 3090".into(),
            image: "img".into(),
            status: "new".into(),
            pod_id: None,
        };
        db.create_run(&run).unwrap();
        // No pod yet -> None (handler skips teardown).
        assert_eq!(db.pod_id_for_run("run-pid").unwrap(), None);
        // After provisioning the pod resolves.
        db.set_pod("run-pid", "pod-abc", Some("1.2.3.4"), Some(22))
            .unwrap();
        assert_eq!(
            db.pod_id_for_run("run-pid").unwrap(),
            Some("pod-abc".to_string())
        );
        // Still resolvable once the row is terminal (the column is not cleared).
        db.set_status("run-pid", "done").unwrap();
        assert_eq!(
            db.pod_id_for_run("run-pid").unwrap(),
            Some("pod-abc".to_string())
        );
        // Unknown run id -> None, not an error.
        assert_eq!(db.pod_id_for_run("no-such-run").unwrap(), None);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn exec_run_is_tracked_but_never_resumed_as_a_sweep() {
        let tmp = std::env::temp_dir().join(format!("pbo-exec-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let db = Db::open(tmp.to_str().unwrap()).unwrap();
        let exec = Run {
            id: "exec-123".into(),
            kind: "exec".into(),
            git_ref: "abc".into(),
            scenario: "poot-bench-runner --prefill".into(),
            repeats: 1,
            models: vec![],
            gpu_types: "NVIDIA H100 80GB HBM3".into(),
            image: "img".into(),
            status: "running".into(),
            pod_id: None,
        };
        db.create_run(&exec).unwrap();
        // Tracked: pod recorded and protected from reap while non-terminal, shown on the dashboard.
        db.set_pod("exec-123", "pod-exec", Some("5.6.7.8"), Some(22))
            .unwrap();
        assert_eq!(db.live_pod_ids().unwrap(), vec!["pod-exec".to_string()]);
        let view = db.dashboard(50).unwrap();
        assert_eq!(view.len(), 1);
        assert_eq!(view[0].kind, "exec");
        // Not eligible for sweep-resume even while non-terminal (kind filter).
        assert!(resumable(&db, &exec).is_none());

        // A killed exec leaves a non-terminal row; abort_stale_execs finalizes it and frees its pod for
        // reaping, while a non-terminal sweep is left alone.
        let sweep = Run {
            id: "run-keep".into(),
            kind: "sweep".into(),
            git_ref: "x".into(),
            scenario: "decode-128".into(),
            repeats: 1,
            models: vec![],
            gpu_types: "g".into(),
            image: "i".into(),
            status: "sweeping".into(),
            pod_id: None,
        };
        db.create_run(&sweep).unwrap();
        db.set_exec_owner("exec-123", &ExecOwner::current().unwrap())
            .unwrap();
        assert_eq!(
            db.abort_stale_execs_with(false, |_| db::runs::OwnerLiveness::Dead)
                .unwrap()
                .aborted,
            1
        ); // only the exec row
        assert_eq!(db.live_pod_ids().unwrap().len(), 0); // exec pod no longer protected
        assert!(resumable(&db, &sweep).is_some()); // the sweep is still resumable
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn an_expired_warm_exec_row_stays_until_its_pod_is_deleted() {
        let tmp = std::env::temp_dir().join(format!("pbo-warm-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let db = Db::open(tmp.to_str().unwrap()).unwrap();
        let mk = |id: &str, image: &str| Run {
            id: id.into(),
            kind: "exec".into(),
            git_ref: "abc".into(),
            scenario: "--scatter-check".into(),
            repeats: 1,
            models: vec![],
            gpu_types: "NVIDIA L40S".into(),
            image: image.into(),
            status: "running".into(),
            pod_id: None,
        };
        db.create_run_with_owner(
            &mk("exec-warm", "ghcr-img"),
            Some(&ExecOwner::current().unwrap()),
        )
        .unwrap();
        db.set_pod("exec-warm", "pod-warm", Some("1.2.3.4"), Some(40000))
            .unwrap();

        // Warm in-window: adoptable and protected from reap.
        db.set_warm("exec-warm", &iso_in_minutes(30)).unwrap();
        let w = db
            .find_warm_execs("ghcr-img")
            .unwrap()
            .into_iter()
            .next()
            .expect("warm pod found");
        assert_eq!(w.pod_id, "pod-warm");
        assert_eq!((w.host.as_str(), w.port), ("1.2.3.4", 40000));
        assert_eq!(
            db.abort_stale_execs_with(false, |_| db::runs::OwnerLiveness::Dead)
                .unwrap()
                .aborted,
            0,
            "in-window warm row is not stale"
        );
        assert_eq!(db.live_pod_ids().unwrap(), vec!["pod-warm".to_string()]);
        // A different image must not adopt this warm pod.
        assert!(db.find_warm_execs("other-img").unwrap().is_empty());

        // Expired warm: no longer adoptable, but a dead owner does not finalize it. Only the delete of its pod
        // closes the row, so a refused delete is tried again.
        db.set_warm("exec-warm", &iso_in_minutes(0)).unwrap(); // warm_until == ~now, not strictly > now
        assert_eq!(
            db.abort_stale_execs_with(false, |_| db::runs::OwnerLiveness::Dead)
                .unwrap()
                .aborted,
            0,
            "an expired warm row is not a stale exec"
        );
        assert_eq!(db.live_pod_ids().unwrap(), vec!["pod-warm".to_string()]);
        let due = db.expired_warm_execs(&now_iso()).unwrap();
        assert_eq!(
            due.iter().map(|w| w.pod_id.as_str()).collect::<Vec<_>>(),
            ["pod-warm"]
        );
        let _ = std::fs::remove_file(&tmp);
    }

    /// Card 437 fixture: a run whose pod is kept warm and still inside its window.
    fn card437_warm_row(tag: &str) -> (Db, std::path::PathBuf) {
        let tmp = std::env::temp_dir().join(format!("pbo-437-{tag}-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let db = Db::open(tmp.to_str().unwrap()).unwrap();
        let run = Run {
            id: "exec-437".into(),
            kind: "exec".into(),
            git_ref: "abc".into(),
            scenario: "packed mutation row".into(),
            repeats: 1,
            models: vec![],
            gpu_types: "NVIDIA L40S".into(),
            image: "ghcr-img".into(),
            status: "running".into(),
            pod_id: None,
        };
        db.create_run_with_owner(&run, Some(&ExecOwner::current().unwrap()))
            .unwrap();
        db.set_pod("exec-437", "pod-437", Some("1.2.3.4"), Some(40000))
            .unwrap();
        db.set_warm("exec-437", &iso_in_minutes(30)).unwrap();
        (db, tmp)
    }

    /// Card 437 (1 of 2): a terminal `set_status` must not make a live keep-warm row unadoptable.
    /// `set_warm` stores warm-ness in `status`, and `find_warm_execs` filters `status='warm'`. Kept
    /// separate from half 2 so each claim can fail independently.
    #[test]
    fn card437_terminal_status_must_not_make_a_live_warm_row_unadoptable() {
        let (db, tmp) = card437_warm_row("adopt");
        assert!(
            !db.find_warm_execs("ghcr-img").unwrap().is_empty(),
            "precondition: a freshly warmed row is adoptable"
        );

        db.set_status("exec-437", "failed").unwrap();

        assert!(
            !db.find_warm_execs("ghcr-img").unwrap().is_empty(),
            "a terminal status write must not make a live warm row unadoptable - \
             find_warm_execs filters status='warm', so clobbering that column hides the pod"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    /// Card 437 (2 of 2): a terminal `set_status` must not strip reap protection from a live keep-warm
    /// row. `reap_protection` treats terminal statuses as reapable, so the next `exec`'s opening reap
    /// would terminate a pod still inside its warm window (reap runs before adoption).
    #[test]
    fn card437_terminal_status_must_not_strip_reap_protection_from_a_live_warm_row() {
        let (db, tmp) = card437_warm_row("reap");
        assert!(
            db.reap_protection()
                .unwrap()
                .pod_ids
                .contains(&"pod-437".to_string()),
            "precondition: a freshly warmed row's pod is reap-protected"
        );

        db.set_status("exec-437", "failed").unwrap();

        assert!(
            db.reap_protection()
                .unwrap()
                .pod_ids
                .contains(&"pod-437".to_string()),
            "a terminal status write must not strip reap protection from a live warm row - \
             the next exec's opening reap would terminate a pod still inside its warm window"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    /// Card 437: the guard covers only a live window; an expired warm row must accept a terminal status.
    #[test]
    fn card437_expired_warm_row_still_accepts_a_terminal_status() {
        let (db, tmp) = card437_warm_row("expired");
        db.set_warm("exec-437", &iso_in_minutes(0)).unwrap();
        db.set_status("exec-437", "failed").unwrap();
        assert_eq!(
            db.run_status("exec-437").unwrap().as_deref(),
            Some("failed"),
            "an EXPIRED warm row must still accept a terminal status"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "legacy test generates unique temp db filename with SystemTime"
    )]
    fn concurrent_reap_process_protects_live_exec_before_pod_id_callback() {
        let tmp = std::env::temp_dir().join(format!(
            "pbo-two-process-reap-{}-{}.db",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_file(&tmp);
        let db = Db::open(tmp.to_str().unwrap()).unwrap();
        let exec = Run {
            id: "exec-1788530213-892720615-3077622-0".into(),
            kind: "exec".into(),
            git_ref: "abc".into(),
            scenario: "provisioning regression".into(),
            repeats: 1,
            models: vec![],
            gpu_types: "NVIDIA L40S".into(),
            image: "img".into(),
            status: "new".into(),
            pod_id: None,
        };
        let owner = ExecOwner::current().unwrap();
        db.create_run_with_owner(&exec, Some(&owner)).unwrap();
        exec_intent(&db, &exec.id);
        assert!(
            db.live_pod_ids().unwrap().is_empty(),
            "reproduce the interval before the create answered"
        );

        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("reap_child_process_helper")
            .arg("--nocapture")
            .env("POOT_ORCH_REAP_CHILD_DB", tmp.to_str().unwrap())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "child reap failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let child_pid = stdout
            .lines()
            .find_map(|line| line.split_once("child pid: ").map(|(_, pid)| pid.trim()))
            .and_then(|pid| pid.parse::<u32>().ok())
            .expect("child helper must print its OS pid");
        assert_ne!(
            child_pid,
            std::process::id(),
            "the regression must run stale-exec finalization from a separate process"
        );
        assert_eq!(
            db.run_status("exec-1788530213-892720615-3077622-0")
                .unwrap()
                .as_deref(),
            Some("new"),
            "normal reap from another process must not abort a live exec owner"
        );
        assert!(
            stdout.contains("child targets: []"),
            "the separate process must protect the cloud-visible pod before its DB id callback:\n{stdout}"
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn reap_child_process_helper() {
        let Some(path) = std::env::var("POOT_ORCH_REAP_CHILD_DB").ok() else {
            return;
        };
        let db = Db::open(&path).unwrap();
        let report = db.abort_stale_execs(false).unwrap();
        let prefix = db.pod_owner_prefix().unwrap();
        let cloud = vec![pod("4dmn0aykzpftwj", &prefix.intent_name(1), None, None)];
        let protection = db.reap_protection().unwrap();
        let targets = reap_targets(&cloud, &prefix, &protection, false);
        println!("child pid: {}", std::process::id());
        println!(
            "child report: aborted={} kept_live={} kept_unknown={}",
            report.aborted, report.kept_live, report.kept_unknown
        );
        println!("child targets: {targets:?}");
    }

    #[test]
    fn dashboard_view_serializes_with_per_model_progress() {
        let tmp = std::env::temp_dir().join(format!("pbo-dash-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&tmp);
        let db = Db::open(tmp.to_str().unwrap()).unwrap();
        let run = Run {
            id: "run-9".into(),
            kind: "sweep".into(),
            git_ref: "deadbeef".into(),
            scenario: "decode-128".into(),
            repeats: 1,
            models: vec!["qwen2.5-0.5b".into()],
            gpu_types: "NVIDIA GeForce RTX 3090".into(),
            image: "img:latest".into(),
            status: "sweeping".into(),
            pod_id: None,
        };
        db.create_run(&run).unwrap();
        db.set_pod("run-9", "pod-9", Some("9.9.9.9"), Some(8787))
            .unwrap();
        db.set_model_setup("run-9", "qwen2.5-0.5b", true).unwrap();

        let view = db.dashboard(50).unwrap();
        assert_eq!(view.len(), 1);
        let r = &view[0];
        assert_eq!(r.id, "run-9");
        assert_eq!(r.status, "sweeping");
        assert_eq!(r.pod_id.as_deref(), Some("pod-9"));
        assert_eq!(r.ssh_host.as_deref(), Some("9.9.9.9"));
        assert_eq!(r.ssh_port, Some(8787));
        assert_eq!(r.models.len(), 1);
        assert!(r.models[0].setup_done && !r.models[0].sweep_done);

        // /api/state serializes this view.
        let json = serde_json::to_string(&view).unwrap();
        assert!(json.contains("\"status\":\"sweeping\""));
        assert!(json.contains("\"ssh_host\":\"9.9.9.9\""));
        assert!(json.contains("\"ssh_port\":8787"));
        assert!(json.contains("\"setup_done\":true"));
        assert!(json.contains("\"model\":\"qwen2.5-0.5b\""));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn safe_log_name_blocks_traversal() {
        assert!(safe_log_name("run-123.log"));
        assert!(safe_log_name("image-slim.log"));
        assert!(!safe_log_name(""));
        assert!(!safe_log_name("../Cargo.toml"));
        assert!(!safe_log_name("a/b.log"));
        assert!(!safe_log_name(".."));
        assert!(!safe_log_name("x\\y")); // windows-style separator
    }

    #[test]
    fn classify_log_kind_splits_runs_and_images() {
        assert_eq!(classify_log_kind("image-slim.log"), LogKind::Image);
        assert_eq!(classify_log_kind("image-latest.log"), LogKind::Image);
        assert_eq!(classify_log_kind("run-1234.log"), LogKind::Run);
        assert_eq!(classify_log_kind("run-demo.log"), LogKind::Run);
    }

    #[test]
    fn classify_log_state_reads_markers_and_phrases() {
        // Mid-flight sweep: no terminal marker.
        let running = "[12:00:00] === sweep: qwen3-0.6b ===\n  qwen3-0.6b: [progress] tok/s=44.1\n";
        assert_eq!(classify_log_state(running), LogState::Running);
        // Clean exit, code embedded in a phrase.
        let ok = "  qwen3-0.6b sweep finished (SWEEP_EXIT=0)\n";
        assert_eq!(classify_log_state(ok), LogState::Done);
        // Failed exit.
        let bad = "  qwen3-0.6b: oom\nSWEEP_EXIT=137\n";
        assert_eq!(classify_log_state(bad), LogState::Failed);
        // Build completion phrase.
        let built =
            "[1/2] STEP 8/8 : CMD ...\n[12:40:00] build complete: ghcr.io/x/poot-bench:slim\n";
        assert_eq!(classify_log_state(built), LogState::Done);
        // An exit marker overrides an earlier phrase.
        let build_fail = "[12:00:00] build complete\nBUILD_EXIT=2\n";
        assert_eq!(classify_log_state(build_fail), LogState::Failed);
        // Failure phrase.
        assert_eq!(
            classify_log_state("run failed: pod gone\n"),
            LogState::Failed
        );
        assert_eq!(
            classify_log_state("image smoke failed (rc=1)\n"),
            LogState::Failed
        );
        // An empty log defaults to running.
        assert_eq!(classify_log_state(""), LogState::Running);
    }

    #[test]
    fn now_iso_is_well_formed() {
        let s = now_iso();
        assert_eq!(s.len(), 20, "{s}");
        assert!(s.ends_with('Z') && &s[4..5] == "-" && &s[10..11] == "T");
    }

    #[test]
    fn iso_from_secs_known_values() {
        // The civil-from-days conversion and zero-padding must reproduce known timestamps exactly.
        assert_eq!(iso_from_secs(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_from_secs(86_400), "1970-01-02T00:00:00Z");
        // 1_000_000_000 = 2001-09-09T01:46:40Z.
        assert_eq!(iso_from_secs(1_000_000_000), "2001-09-09T01:46:40Z");
        // Leap day: 2024-02-29T12:00:00Z = 1709208000.
        assert_eq!(iso_from_secs(1_709_208_000), "2024-02-29T12:00:00Z");
    }

    /// `secs_from_iso` inverts `iso_from_secs` across leap days, century years and the epoch, and refuses other shapes.
    #[test]
    fn secs_from_iso_inverts_iso_from_secs() {
        for secs in [
            0,
            86_399,
            951_782_400,
            1_000_000_000,
            1_709_208_000,
            4_102_444_799,
        ] {
            assert_eq!(secs_from_iso(&iso_from_secs(secs)), Some(secs), "{secs}");
        }
        assert_eq!(secs_from_iso("2026-10-23T15:39:26"), None);
        assert_eq!(secs_from_iso("2026-13-23T15:39:26Z"), None);
        assert_eq!(secs_from_iso("not a time at all!!"), None);
    }

    #[test]
    fn iso_from_secs_string_order_matches_time_order() {
        // The `--keep-warm` expiry compares `warm_until > now_iso()` as plain strings, so the ISO strings
        // must sort chronologically, including across month boundaries.
        let times = [
            0i64,
            59,
            60,
            86_399,
            86_400,
            1_000_000_000,
            1_709_207_999,
            1_709_208_000,
        ];
        for w in times.windows(2) {
            let (a, b) = (iso_from_secs(w[0]), iso_from_secs(w[1]));
            assert!(a < b, "expected {a} < {b} for {} < {}", w[0], w[1]);
        }
        // Month boundary (Jan 31 vs Feb 1, 2023).
        assert!(iso_from_secs(1_675_209_599) < iso_from_secs(1_675_209_600));
    }
}
