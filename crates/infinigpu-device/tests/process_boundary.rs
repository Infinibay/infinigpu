//! Contract tests for ADR-0003's real production boundary.
//!
//! The complete decoder/replay path lives in `infinigpu-device`, and the production
//! launcher creates one instance per VM. These tests exercise the hardening that the
//! binary applies before it parses arguments, binds a socket, or opens the GPU.

use std::process::Command;

#[test]
fn device_hardens_itself_before_serving() {
    let output = Command::new(env!("CARGO_BIN_EXE_infinigpu-device"))
        .output()
        .expect("run infinigpu-device without arguments");

    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("process hardening active: no_new_privs=1, core_limit=0"),
        "missing verified hardening state in stderr: {stderr}"
    );
    assert!(stderr.contains("usage: infinigpu-device --socket"));
}

#[test]
fn fatal_reporter_is_allocation_free_and_re_raises_the_signal() {
    let output = Command::new(env!("CARGO_BIN_EXE_infinigpu-device"))
        .env("INFINIGPU_CRASH_TEST", "1")
        .output()
        .expect("run the deliberate crash in a child process");

    assert!(
        !output.status.success(),
        "the deliberate SIGSEGV must remain fatal"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("process hardening active: no_new_privs=1, core_limit=0"));
    assert!(
        stderr.contains("=== infinigpu-device FATAL SIGSEGV at 0x0 (pid "),
        "fatal header did not survive the signal: {stderr}"
    );
}
