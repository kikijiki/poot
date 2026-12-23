//! Live results: while a set is being swept, its rows so far are mirrored off the pod into
//! `results/<committed name>.partial/` so the dashboard (which only reads the DB and the results directory) can show
//! the cells as they finish. The harness appends one row per finished cell to the pod's `results.jsonl`.
//!
//! A `.partial` directory is not a result set: the harness tools skip it (`bench.PARTIAL_SUFFIX`), git ignores it,
//! and it is removed when the complete set is gathered.

use std::path::{Path, PathBuf};

use super::{GatherError, GatherResult, PodSet, canonical_dir, recorded_gpu};

/// The suffix of the directory a set's in-progress rows are mirrored into.
pub(crate) const PARTIAL_SUFFIX: &str = ".partial";

/// Frame markers of [`mirror_command`]'s output, each on a line of its own.
const BEGIN: &str = "@@poot-partial ";
const ENV: &str = "@@poot-env";
const PROGRESS: &str = "@@poot-progress";
const END: &str = "@@poot-end";

/// The in-progress rows of one set as the pod has them.
#[derive(Debug, PartialEq, Eq)]
struct PodPartial {
    dir: String,
    rows: Vec<String>,
    env: Option<String>,
    progress: Option<String>,
}

/// The shell command that prints, for each of `dirs` that has rows or a live `progress.json`, its
/// `results.jsonl`, `env.json`, and optional `progress.json` in frames.
/// Each marker is preceded by a newline, so a file without a final newline cannot swallow it.
pub(crate) fn mirror_command(root: &str, dirs: &[String]) -> String {
    format!(
        "for d in {}; do f={root}/\"$d\"; [ -s \"$f\"/results.jsonl ] || [ -s \"$f\"/progress.json ] || continue; \
         printf '\\n{BEGIN}%s\\n' \"$d\"; cat \"$f\"/results.jsonl 2>/dev/null; printf '\\n{ENV}\\n'; \
         cat \"$f\"/env.json 2>/dev/null; \
         if [ -s \"$f\"/progress.json ]; then printf '\\n{PROGRESS}\\n'; cat \"$f\"/progress.json 2>/dev/null; fi; \
         printf '\\n{END}\\n'; done",
        dirs.join(" ")
    )
}

/// [`mirror_command`]'s output for sets `(dir, rows, env)` (what a pod prints; the simulated pod builds it here).
pub(crate) fn render_frames(sets: &[(String, Vec<String>, Option<String>)]) -> String {
    let mut out = String::new();
    for (dir, rows, env) in sets {
        out.push_str(&format!("\n{BEGIN}{dir}\n{}\n{ENV}\n", rows.join("\n")));
        if let Some(env) = env {
            out.push_str(env);
        }
        out.push_str(&format!("\n{END}\n"));
    }
    out
}

/// Parse [`mirror_command`]'s output. A row is kept only if it is a whole JSON line, so a cell the pod is writing
/// right now cannot leave a torn row; an `env.json` or `progress.json` is kept only if it parses.
fn parse_frames(stdout: &str) -> Vec<PodPartial> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Rows,
        Env,
        Progress,
    }
    let mut sets = Vec::new();
    let mut current: Option<PodPartial> = None;
    let mut env = String::new();
    let mut progress = String::new();
    let mut section = Section::Rows;
    for line in stdout.lines() {
        if let Some(dir) = line.strip_prefix(BEGIN) {
            current = Some(PodPartial {
                dir: dir.trim().to_string(),
                rows: Vec::new(),
                env: None,
                progress: None,
            });
            env.clear();
            progress.clear();
            section = Section::Rows;
        } else if line == ENV {
            section = Section::Env;
        } else if line == PROGRESS {
            section = Section::Progress;
        } else if line == END {
            if let Some(mut set) = current.take() {
                set.env = serde_json::from_str::<serde_json::Value>(&env)
                    .ok()
                    .map(|_| env.clone());
                set.progress = crate::progress::parse_progress_json(&progress)
                    .and_then(|p| serde_json::to_string_pretty(&p).ok());
                sets.push(set);
            }
            section = Section::Rows;
        } else if let Some(set) = current.as_mut() {
            match section {
                Section::Env => {
                    env.push_str(line);
                    env.push('\n');
                }
                Section::Progress => {
                    progress.push_str(line);
                    progress.push('\n');
                }
                Section::Rows => {
                    if serde_json::from_str::<serde_json::Value>(line).is_ok() {
                        set.rows.push(line.to_string());
                    }
                }
            }
        }
    }
    sets
}

/// `<results>/<committed name>.partial` of the set the pod calls `pod_dir`, for a set whose env recorded `gpu`.
fn partial_dir(results: &Path, pod_dir: &str, gpu: Option<&str>) -> GatherResult<PathBuf> {
    Ok(results.join(format!("{}{PARTIAL_SUFFIX}", canonical_dir(pod_dir, gpu)?)))
}

/// Remove the mirror of the set the pod calls `pod_dir`, whichever GPU name it was mirrored under (a mirror made
/// before the pod wrote `env.json` is named `nogpu`).
pub(crate) fn clear_partial(results: &Path, pod_dir: &str, gpu: Option<&str>) -> GatherResult<()> {
    for gpu in [gpu, None] {
        let dir = partial_dir(results, pod_dir, gpu)?;
        if dir.exists() {
            std::fs::remove_dir_all(&dir).map_err(|source| GatherError::RemovePath {
                path: dir.clone(),
                source,
            })?;
        }
    }
    Ok(())
}

/// Mirror open sets and, when `job_id` is supplied, persist the latest non-terminal `progress.json` mirrored off
/// the pod into the orchestrator's structured progress sidecar (`progress/<job_id>.json` and `.txt`).
pub(crate) fn mirror_partials_for_job<E>(
    read_frames: impl FnOnce(&[String]) -> std::result::Result<String, E>,
    results: &Path,
    dirs: &[String],
    job_id: Option<&str>,
) -> GatherResult<Vec<String>>
where
    E: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let mut open = Vec::new();
    for dir in dirs {
        let gathered = super::local_set(results, dir)
            .map(|name| results.join(name))
            .or_else(|| {
                super::local_failed_set(results, dir)
                    .map(|name| super::failed_dir(results).join(name))
            });
        match gathered {
            Some(home) => clear_partial(
                results,
                dir,
                recorded_gpu(&home.join("env.json")).as_deref(),
            )?,
            None => open.push(dir.clone()),
        }
    }
    if open.is_empty() {
        return Ok(Vec::new());
    }
    let frames =
        read_frames(&open).map_err(|error| GatherError::ReadPartialFrames(error.into()))?;
    let mut mirrored = Vec::new();
    let mut latest_progress: Option<crate::progress::LiveBenchProgress> = None;
    for set in parse_frames(&frames) {
        if !open.contains(&set.dir) {
            continue;
        }
        if let Some(raw_prog) = &set.progress
            && let Some(mut prog) = crate::progress::parse_progress_json(raw_prog)
        {
            prog.target = crate::progress::BenchTarget::Runpod;
            if let Some(jid) = job_id {
                prog.plan_id = Some(jid.to_string());
            }
            let replace = match &latest_progress {
                None => true,
                Some(prev) => prog.updated_at_utc >= prev.updated_at_utc,
            };
            if replace {
                latest_progress = Some(prog);
            }
        }
        if set.rows.is_empty() {
            continue;
        }
        let gpu = set.env.as_deref().and_then(|env| {
            serde_json::from_str::<serde_json::Value>(env)
                .ok()?
                .get("gpu_name")?
                .as_str()
                .map(String::from)
        });
        // The env arrives after the first cells: the nogpu mirror it supersedes is removed.
        clear_partial(results, &set.dir, None)?;
        let dir = partial_dir(results, &set.dir, gpu.as_deref())?;
        write_replacing(&dir, &set)?;
        mirrored.push(set.dir);
    }
    if let (Some(jid), Some(prog)) = (job_id, latest_progress) {
        let _ = prog.write_for_run(results, None, jid);
        let _ = write_progress(results, jid, &prog.summary_line());
    }
    Ok(mirrored)
}

/// Remove the `.partial` directories under `results` that mirror none of `active_pod_dirs` (the sets of the runs
/// still in flight): a run that crashed or was killed leaves its mirror behind, and nothing gathers it. Returns the
/// names removed.
pub(crate) fn remove_orphan_partials(
    results: &Path,
    active_pod_dirs: &[String],
) -> GatherResult<Vec<String>> {
    let live: Vec<String> = active_pod_dirs
        .iter()
        .filter_map(|dir| local_partial(results, dir))
        .collect();
    let mut removed = Vec::new();
    let Ok(entries) = std::fs::read_dir(results) else {
        return Ok(removed);
    };
    for entry in entries {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.ends_with(PARTIAL_SUFFIX) && !live.contains(&name) && entry.path().is_dir() {
            let path = entry.path();
            std::fs::remove_dir_all(&path)
                .map_err(|source| GatherError::RemovePath { path, source })?;
            removed.push(name);
        }
    }
    Ok(removed)
}

/// Write `set`'s files into `dir` so a reader sees the old copy or the new one, never a torn file.
fn write_replacing(dir: &Path, set: &PodPartial) -> GatherResult<()> {
    std::fs::create_dir_all(dir)?;
    let write = |name: &str, body: &str| -> GatherResult<()> {
        let tmp = dir.join(format!(".{name}.tmp"));
        std::fs::write(&tmp, body)?;
        std::fs::rename(&tmp, dir.join(name))?;
        Ok(())
    };
    write("results.jsonl", &format!("{}\n", set.rows.join("\n")))?;
    if let Some(env) = &set.env {
        write("env.json", env)?;
    }
    Ok(())
}

/// The mirror of the set the pod calls `pod_dir`, if there is one: its directory name under `results`.
pub(crate) fn local_partial(results: &Path, pod_dir: &str) -> Option<String> {
    let set = PodSet::parse(pod_dir).ok()?;
    std::fs::read_dir(results)
        .ok()?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .find(|name| {
            name.strip_suffix(PARTIAL_SUFFIX).is_some_and(|stem| {
                let gpu = recorded_gpu(&results.join(name).join("env.json"));
                stem == set.canonical(gpu.as_deref())
            })
        })
}

/// The file the run's latest pod-side progress line is kept in, beside the other orchestrator side files.
pub(crate) fn progress_file(results: &Path, run_id: &str) -> PathBuf {
    let (staging, _) = super::side_dirs(results);
    staging
        .with_file_name("progress")
        .join(format!("{run_id}.txt"))
}

/// Record the harness's latest progress line (`isl N done (k/4) ... ETA`) for the dashboard.
pub(crate) fn write_progress(results: &Path, run_id: &str, line: &str) -> GatherResult<()> {
    let file = progress_file(results, run_id);
    std::fs::create_dir_all(file.parent().expect("a progress file has a directory"))?;
    std::fs::write(&file, line)?;
    Ok(())
}

/// The latest progress line of a run, if the run process recorded one.
pub(crate) fn read_progress(results: &Path, run_id: &str) -> Option<String> {
    std::fs::read_to_string(progress_file(results, run_id))
        .ok()
        .map(|line| line.trim().to_string())
        .filter(|line| !line.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The command runs in a real shell, as it would on the pod, and its frames parse back: a quoting error in
    /// the command string shows here without a pod. Mutation: drop the `printf` newline before a marker and a
    /// results file without a final newline swallows it, so the env frame is lost.
    #[test]
    fn the_mirror_command_runs_in_a_real_shell_and_its_frames_parse() {
        let root = std::env::temp_dir().join(format!("poot-mirror-cmd-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (with_rows, no_rows) = ("run-1-2-m-r1", "run-1-2-m-r2");
        std::fs::create_dir_all(root.join(with_rows)).unwrap();
        std::fs::create_dir_all(root.join(no_rows)).unwrap();
        // No final newline after the last row, as a harness killed mid-write would leave it.
        std::fs::write(
            root.join(with_rows).join("results.jsonl"),
            "{\"status\":\"ok\"}\n{\"status\":\"error\"}",
        )
        .unwrap();
        std::fs::write(
            root.join(with_rows).join("env.json"),
            "{\"gpu_name\":\"X\"}",
        )
        .unwrap();

        let dirs = [with_rows.to_string(), no_rows.to_string()];
        let out = std::process::Command::new("sh")
            .arg("-c")
            .arg(mirror_command(root.to_str().unwrap(), &dirs))
            .output()
            .unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );

        let sets = parse_frames(&String::from_utf8(out.stdout).unwrap());
        assert_eq!(
            sets,
            [PodPartial {
                dir: with_rows.to_string(),
                rows: vec![
                    "{\"status\":\"ok\"}".into(),
                    "{\"status\":\"error\"}".into()
                ],
                env: Some("{\"gpu_name\":\"X\"}\n".into()),
                progress: None,
            }]
        );
    }

    #[test]
    fn mirror_command_captures_live_progress_json_even_before_first_result_row() {
        let root =
            std::env::temp_dir().join(format!("poot-mirror-progress-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let pod_dir = "run-1792632197-3202502-qwen3-0.6b-r1";
        std::fs::create_dir_all(root.join(pod_dir)).unwrap();
        let mut p = crate::progress::LiveBenchProgress::new(
            pod_dir,
            Some("plan-pod-1".into()),
            crate::progress::BenchTarget::Runpod,
            "2026-12-23T14:05:00Z".into(),
            3,
            1,
        );
        p.phase = crate::progress::BenchPhase::Measuring;
        p.step_unit = Some("request".into());
        p.step_current = Some(2);
        p.step_total = Some(8);
        p.eta_secs = Some(36.0);
        p.write_atomic(&root.join(pod_dir).join("progress.json"))
            .unwrap();

        let dirs = [pod_dir.to_string()];
        let out = std::process::Command::new("sh")
            .arg("-c")
            .arg(mirror_command(root.to_str().unwrap(), &dirs))
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let results_local = root.join("local-results");
        std::fs::create_dir_all(&results_local).unwrap();
        let mirrored = mirror_partials_for_job(
            |_| Ok::<String, std::io::Error>(stdout),
            &results_local,
            &dirs,
            Some("plan-pod-1"),
        )
        .unwrap();
        assert!(mirrored.is_empty());
        let saved = crate::progress::read_progress_json(&results_local, "plan-pod-1")
            .expect("mirrored pod progress.json");
        assert_eq!(saved.phase, crate::progress::BenchPhase::Measuring);
        assert_eq!(saved.step_current, Some(2));
        assert_eq!(saved.eta_secs, Some(36.0));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
