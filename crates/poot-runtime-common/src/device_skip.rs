//! Device-test open and skip helpers (card 671: `poot-runtime-common::DeviceBackend`'s
//! `open_or_skip[_with]` had no production caller, only device-row tests across the GPU backend crates -
//! dead under the strict dead-pub rule: a test reference is never a use).
//!
//! [`fail_if_required`] panics with the exact "required {label} device unavailable instead of skipping" message
//! when the backend is required, otherwise hands the error straight back; the skip helpers print their own
//! `POOT-SKIP:` line after it. Device constructors never read the switch: a test opens through these helpers.
//!
//! The open also installs the test log ([`log_to_test_output`]), so every device row that opens through these
//! helpers reports what the libraries logged under it.
//!
//! `skip_unavailable`/`skip_unavailable_with` (the no-value-to-pass-through twins of these) were deleted by
//! card 548: ROCm's own device-row tests (`poot-rocm-device/src/tests/helpers.rs`) were their last caller.

use crate::DeviceBackend;

/// Pass `error` back, or panic when `backend` is required: the failure message of every required device that is
/// not there. A skip guard that handed the error on would turn a broken environment into a silent pass.
/// `get` reads the environment (injected so a test can set only one variable).
pub fn fail_if_required<E: std::fmt::Display>(
    backend: DeviceBackend,
    get: impl Fn(&str) -> Option<String>,
    error: E,
) -> E {
    if backend.required(get) {
        panic!(
            "required {} device unavailable instead of skipping ({}=1): {error}",
            backend.label(),
            backend.variable(),
        );
    }
    error
}

/// Write the libraries' warnings and errors to the output the test harness captures, so a lane log holds
/// them. Part of what a lost device says is only logged: the engine logs the error of an abort that is the
/// first call to see the loss, and the driver logs a reset that fails. The process keeps its first
/// subscriber, so later opens (and a test that scopes its own subscriber) change nothing.
fn log_to_test_output() {
    // `Err` means a subscriber is already installed, which is what this call is for.
    let _ = tracing_subscriber::fmt()
        .with_max_level(tracing_subscriber::filter::LevelFilter::WARN)
        .with_ansi(false)
        .with_test_writer()
        .try_init();
}

/// Pass a successfully opened device through, or skip (panicking first when `backend` is required). The
/// test log is installed from here on ([`log_to_test_output`]); what the open itself logged came earlier.
pub fn open_or_skip<T, E: std::fmt::Display>(
    backend: DeviceBackend,
    opened: Result<T, E>,
) -> Option<T> {
    open_or_skip_with(backend, |name| std::env::var(name).ok(), opened)
}

/// [`open_or_skip`] with an injected environment reader, for a test that sets only one variable.
pub fn open_or_skip_with<T, E: std::fmt::Display>(
    backend: DeviceBackend,
    get: impl Fn(&str) -> Option<String>,
    opened: Result<T, E>,
) -> Option<T> {
    log_to_test_output();
    match opened {
        Ok(device) => Some(device),
        Err(error) => {
            let error = fail_if_required(backend, get, error);
            eprintln!("POOT-SKIP: {} device unavailable: {error}", backend.label());
            None
        }
    }
}

/// Skip a row whose device opened but lacks a capability the row needs (`what`), panicking first when `backend` is
/// required: a lane that claims the device claims the capability too.
pub fn skip_unsupported(backend: DeviceBackend, what: &str) {
    skip_unsupported_with(backend, |name| std::env::var(name).ok(), what);
}

/// [`skip_unsupported`] with an injected environment reader, for a test that sets only one variable.
pub fn skip_unsupported_with(
    backend: DeviceBackend,
    get: impl Fn(&str) -> Option<String>,
    what: &str,
) {
    let what = fail_if_required(backend, get, what);
    eprintln!("POOT-SKIP: {} device lacks {what}", backend.label());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// POOT-1659: after a device row has opened its device, a library's `tracing` error is in the output
    /// the test harness reports for that row. Some of what a lost device says is only logged (the engine
    /// when an abort is the first call to see the loss, the driver when a reset fails), so without this
    /// the lane log never holds it. The row runs itself in a child process, because the subscriber and
    /// the output are process-wide. Mutation: do not call `log_to_test_output` in `open_or_skip_with`;
    /// the child's output holds no logged line.
    #[test]
    fn an_opened_device_rows_logged_errors_are_in_its_output() {
        const CHILD: &str = "POOT_TEST_LOG_CHILD";
        const LOGGED: &str = "logged by a library under a device row";
        if std::env::var_os(CHILD).is_some() {
            let opened: Result<(), &str> = Ok(());
            open_or_skip_with(DeviceBackend::Rocm, |_| None, opened);
            tracing::error!("{LOGGED}");
            return;
        }
        let name = std::thread::current().name().unwrap().to_owned();
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert!(child.status.success(), "the child failed: {child:?}");
        assert!(
            stdout.contains("1 passed"),
            "the child ran no row: {stdout}"
        );
        assert!(
            stdout.contains(LOGGED),
            "the logged error must be in the row's output, got {stdout:?}"
        );
    }

    /// An environment that sets exactly the named variables to `1`.
    fn env_with(names: &'static [&'static str]) -> impl Fn(&str) -> Option<String> {
        move |name| names.contains(&name).then(|| "1".to_string())
    }

    /// Card 671: these two tests moved here from poot-runtime-common (which deleted
    /// skip_unavailable[_with]/open_or_skip[_with] as dead production code) - the
    /// Option-wrapping/skip-printing behavior this module reconstructs.
    #[test]
    fn a_device_that_opened_is_returned_even_when_required() {
        let opened: Result<u32, &str> = Ok(7);
        assert_eq!(
            open_or_skip_with(DeviceBackend::Ptx, env_with(&["POOT_REQUIRE_PTX"]), opened),
            Some(7)
        );
    }

    #[test]
    fn a_missing_device_is_a_skip_when_the_backend_is_not_required() {
        for backend in DeviceBackend::ALL {
            let opened: Result<u32, &str> = Err("no device");
            assert_eq!(open_or_skip_with(backend, |_| None, opened), None);
        }
        // Another backend's variable does not turn this backend's skip into a failure.
        let opened: Result<u32, &str> = Err("no device");
        assert_eq!(
            open_or_skip_with(DeviceBackend::Ptx, env_with(&["POOT_REQUIRE_ROCM"]), opened),
            None
        );
    }

    #[test]
    #[should_panic(expected = "required wgpu device unavailable")]
    fn a_missing_capability_fails_when_the_backend_is_required() {
        skip_unsupported_with(
            DeviceBackend::Wgpu,
            env_with(&["POOT_REQUIRE_WGPU"]),
            "TIMESTAMP_QUERY",
        );
    }

    /// The skip guard hands the error back untouched unless the backend is required.
    #[test]
    fn fail_if_required_passes_the_error_through_unless_required() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        assert_eq!(
            fail_if_required(DeviceBackend::Rocm, |_| None, "no agent"),
            "no agent"
        );
        let payload = catch_unwind(AssertUnwindSafe(|| {
            fail_if_required(
                DeviceBackend::Rocm,
                env_with(&["POOT_REQUIRE_ROCM"]),
                "no agent",
            );
        }))
        .expect_err("a required backend must fail the open");
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .expect("device backend panics carry a message");
        assert!(
            message.contains("required ROCm device unavailable"),
            "{message}"
        );
        assert!(message.contains("POOT_REQUIRE_ROCM=1"), "{message}");
        assert!(message.contains("no agent"), "{message}");
    }

    #[test]
    fn a_missing_capability_is_a_skip_when_the_backend_is_not_required() {
        skip_unsupported_with(DeviceBackend::Wgpu, |_| None, "TIMESTAMP_QUERY");
        skip_unsupported_with(
            DeviceBackend::Wgpu,
            env_with(&["POOT_REQUIRE_ROCM"]),
            "TIMESTAMP_QUERY",
        );
    }
}
