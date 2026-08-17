//! `infinigpu-device --socket <path> [--vm-id <id>]`
//!
//! Spawned by infinization before QEMU; serves the vfio-user PCI device on a UNIX
//! socket for the lifetime of one VM. QEMU attaches with
//! `-device vfio-user-pci,socket=<path>`.

use std::path::PathBuf;

/// Log a fatal signal — with the faulting address and a backtrace — before dying.
///
/// **Why this earns its keep.** This process replays guest-controlled Vulkan on a vendor driver, and
/// when a malformed or unhandled workload makes that driver fault, the process vanishes: no panic, no
/// log line, no exit message. All that is left is one kernel line in the HOST journal
/// (`infinigpu-devic[...]: segfault at f8 ... in libnvidia-eglcore.so`), which is outside the
/// container and says nothing about which workload did it. Meanwhile every VM served by this process
/// silently loses its GPU. That has cost real debugging time more than once, and the environment
/// makes the usual answers unavailable: no `gdb` in the container, `ptrace_scope=1` on the host, and
/// core dumps routed to apport. Reporting our own death is the one thing that does not depend on any
/// of that.
///
/// The handler re-raises with the default disposition afterwards, so the exit status stays honest and
/// a core is still produced wherever cores are collected.
///
/// The stack comes from glibc's `backtrace` + `backtrace_symbols_fd`, which write straight to the fd
/// and do not allocate. `std::backtrace::Backtrace::force_capture()` was the obvious choice and is the
/// wrong one here: it allocates and symbolises, and doing that from a SIGSEGV handler faulted again —
/// and since the signal stays blocked for the duration of its own handler, that second fault killed
/// the process outright. The header made it out and the stack never did. Frames print as
/// `module(symbol+offset)`, which is all this needs to answer the question it exists for: whose code
/// was on top, ours or the vendor driver's.
fn install_crash_handler() {
    unsafe extern "C" fn on_fatal(sig: i32, info: *mut libc::siginfo_t, _ctx: *mut libc::c_void) {
        // SAFETY: `info` is the kernel's siginfo for this signal; only read when non-null.
        let addr = unsafe { info.as_ref() }.map_or(std::ptr::null_mut(), |i| unsafe { i.si_addr() });
        let name = match sig {
            libc::SIGSEGV => "SIGSEGV",
            libc::SIGBUS => "SIGBUS",
            libc::SIGILL => "SIGILL",
            libc::SIGFPE => "SIGFPE",
            libc::SIGABRT => "SIGABRT",
            _ => "signal",
        };
        let head = format!("\n=== infinigpu-device FATAL {name} at {addr:p} (pid {}) ===\n", std::process::id());
        // SAFETY: writing a byte range we own to fd 2; async-signal-safe.
        unsafe { libc::write(2, head.as_ptr().cast(), head.len()) };

        // SAFETY: `frames` is a stack array we own; glibc fills at most `len` entries and writes the
        // symbolised frames to fd 2 without allocating.
        unsafe {
            let mut frames = [std::ptr::null_mut::<libc::c_void>(); 64];
            let n = libc::backtrace(frames.as_mut_ptr(), frames.len() as libc::c_int);
            if n > 0 {
                libc::backtrace_symbols_fd(frames.as_ptr(), n, 2);
            }
        }

        // SAFETY: restore the default disposition and re-raise, so the status and any core are real.
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
    }

    // PRIME glibc's unwinder before we need it. `backtrace()` lazily `dlopen`s `libgcc_s.so.1` on its
    // FIRST call, and doing that from inside a SIGSEGV handler does not work — it came back with zero
    // frames, so the report had a header and no stack. One throwaway call here loads it while the
    // process is still healthy; every later call, including the one in the handler, is then
    // allocation-free and cannot fail this way.
    // SAFETY: `frames` is a stack array we own and glibc fills at most `len` entries.
    unsafe {
        let mut frames = [std::ptr::null_mut::<libc::c_void>(); 8];
        libc::backtrace(frames.as_mut_ptr(), frames.len() as libc::c_int);
    }

    for sig in [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE, libc::SIGABRT] {
        // SAFETY: a zeroed sigaction is valid; we fill in the handler and flags before installing it.
        let mut sa: libc::sigaction = unsafe { std::mem::zeroed() };
        sa.sa_sigaction = on_fatal as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
        // SAFETY: `sa` is initialised above and outlives the call.
        unsafe { libc::sigaction(sig, &sa, std::ptr::null_mut()) };
    }
}

/// Apply the minimum production hardening before parsing arguments, binding a socket, or opening
/// the GPU. Two pieces, both chosen because they are the only mitigations a non-root process can
/// apply that meaningfully reduce blast radius while still letting this binary run as a normal user
/// inside a container:
///
/// * `PR_SET_NO_NEW_PRIVS` — once set, the kernel will never grant this process new privileges
///   via execve of a setuid/setgid binary, file capabilities, or any other ambient escalation.
///   This is the only escalation lock a non-root process can take; seccomp, namespaces, and
///   `noatime` mounts all need privileges we don't have. After this, an attacker who controls
///   the workload can still call into the vendor driver but cannot pivot out of our uid.
/// * `RLIMIT_CORE = 0` — refuse to write a core dump. The replay path handles guest-controlled
///   Vulkan, and a vendor driver fault would otherwise dump guest VRAM (texture pixels, UBOs,
///   SSBOs) into a world-readable file under the host's core pattern. Apport + `ptrace_scope=1`
///   already make cores inconvenient, but "inconvenient" leaks; "rejected at the source" doesn't.
///
/// Both calls fail loudly on error: a half-applied hardening is worse than none, because it makes
/// the audit log claim protection it does not provide.
fn harden_process() {
    // SAFETY: `PR_SET_NO_NEW_PRIVS` takes five integer arguments; only the first is meaningful and
    // the kernel ignores the rest. The syscall is allowed without any capability.
    let nnp = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if nnp != 0 {
        let e = std::io::Error::last_os_error();
        eprintln!("infinigpu-device: failed to set PR_SET_NO_NEW_PRIVS: {e}");
        std::process::exit(1);
    }

    // SAFETY: `RLIMIT_CORE` accepts a well-formed `rlimit`; both fields zero is a valid "never
    // write a core" setting and is honoured by the kernel unconditionally.
    let no_core = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    let rc = unsafe { libc::setrlimit(libc::RLIMIT_CORE, &no_core) };
    if rc != 0 {
        let e = std::io::Error::last_os_error();
        eprintln!("infinigpu-device: failed to set RLIMIT_CORE: {e}");
        std::process::exit(1);
    }

    eprintln!("process hardening active: no_new_privs=1, core_limit=0");
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    install_crash_handler();
    harden_process();
    // Prove the reporter works, on demand. A crash handler is only ever exercised by the crash you
    // needed it for, so without this the way you learn it was silently broken is by losing that one.
    if std::env::var_os("INFINIGPU_CRASH_TEST").is_some() {
        log::error!("INFINIGPU_CRASH_TEST set — faulting on purpose to exercise the crash handler");
        // SAFETY: deliberate null dereference; the whole point is to take SIGSEGV.
        unsafe { std::ptr::null_mut::<u8>().write_volatile(1) };
    }

    let mut socket: Option<String> = None;
    let mut vm_id: Option<String> = None;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--socket" | "-s" => socket = args.next(),
            "--vm-id" => vm_id = args.next(),
            other => {
                eprintln!("infinigpu-device: unknown argument {other:?}");
                std::process::exit(2);
            }
        }
    }

    let Some(socket) = socket else {
        eprintln!("usage: infinigpu-device --socket <path> [--vm-id <id>]");
        std::process::exit(2);
    };

    let path = PathBuf::from(&socket);
    // Server::new refuses to bind if the path already exists.
    let _ = std::fs::remove_file(&path);
    eprintln!(
        "infinigpu-device: serving vfio-user on {socket}{}",
        vm_id.map(|id| format!(" (vm {id})")).unwrap_or_default()
    );

    if let Err(e) = infinigpu_device::serve(&path) {
        eprintln!("infinigpu-device: {e}");
        std::process::exit(1);
    }
}
