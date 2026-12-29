use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_dm_core)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DM_BIN");
    println!("cargo:rerun-if-env-changed=INFINIGPU_DISABLE_DM_CORE");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=usb-1.0");
        println!("cargo:rustc-link-lib=usbredirhost");
    }

    if env::var("INFINIGPU_DISABLE_DM_CORE").as_deref() == Ok("1") {
        return;
    }

    let manifest_dir = match env::var_os("CARGO_MANIFEST_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => return,
    };
    let dm_core_dir = manifest_dir.join("../../dm/infinigpu-client-core");
    let dm_proto_dir = manifest_dir.join("../../dm/infinigpu-proto");
    let ffi_entry = dm_core_dir.join("src/ffi_exports.dm");

    register_rerun_paths(&dm_core_dir);
    register_rerun_paths(&dm_proto_dir);

    if !ffi_entry.is_file() {
        return;
    }

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let is_linux_x64 = target_arch == "x86_64" && target_os == "linux";
    let is_win_gnu_x64 = target_arch == "x86_64" && target_os == "windows" && target_env == "gnu";
    if !is_linux_x64 && !is_win_gnu_x64 {
        return;
    }

    let Some(dm_bin) = find_dm_compiler(&manifest_dir) else {
        println!(
            "cargo:warning=Demantoid compiler `dm` not found; building infinigpu-client without verified dm_core C-ABI"
        );
        return;
    };

    let out_dir = match env::var_os("OUT_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => return,
    };
    let obj_path = out_dir.join("igpu_client_core.o");
    let lib_path = out_dir.join("libigpu_client_core.a");

    let mut dm_cmd = Command::new(&dm_bin);
    dm_cmd
        .current_dir(&dm_core_dir)
        .arg("build")
        .arg("--verified")
        .arg("--no-runtime-contracts")
        .arg("--freestanding");

    if is_win_gnu_x64 {
        dm_cmd.arg("--target").arg("x86_64-pc-windows-gnu");
    } else {
        // Use portable x86-64-v3 (AVX2+BMI2+FMA+SSE4.2+POPCNT) for Linux x64 builds
        // instead of downgrading to SSE2; allow overriding via INFINIGPU_DM_CPU.
        let dm_cpu = env::var("INFINIGPU_DM_CPU")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "x86-64-v3".to_string());
        dm_cmd.arg("--cpu").arg(dm_cpu);
    }

    dm_cmd
        .arg("-O3")
        .arg("-o")
        .arg(&obj_path)
        .arg("src/ffi_exports.dm");

    match dm_cmd.output() {
        Ok(out) if out.status.success() => {}
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            panic!(
                "Demantoid build of infinigpu-client-core failed (status={}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
                out.status
            );
        }
        Err(err) => {
            panic!("failed to invoke Demantoid compiler `{}`: {err}", dm_bin.display());
        }
    }

    let _ = fs::remove_file(&lib_path);
    if !archive_object(&obj_path, &lib_path, is_win_gnu_x64) {
        panic!(
            "failed to archive `{}` into `{}` (tried ar / llvm-ar)",
            obj_path.display(),
            lib_path.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=igpu_client_core");
    println!("cargo:rustc-cfg=has_dm_core");
}

fn register_rerun_paths(pkg_dir: &Path) {
    for rel in ["demantoid.toml", "specs.lock"] {
        let p = pkg_dir.join(rel);
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    let src_dir = pkg_dir.join("src");
    if let Ok(entries) = fs::read_dir(&src_dir) {
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("dm"))
            .collect();
        files.sort();
        for f in files {
            println!("cargo:rerun-if-changed={}", f.display());
        }
    }
}

fn find_dm_compiler(manifest_dir: &Path) -> Option<PathBuf> {
    if let Some(env_bin) = env::var_os("DM_BIN") {
        let candidate = PathBuf::from(env_bin);
        if !candidate.as_os_str().is_empty() && candidate.is_file() {
            return Some(candidate);
        }
    }

    if let Some(path_var) = env::var_os("PATH") {
        let exe_name = if cfg!(windows) { "dm.exe" } else { "dm" };
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let known_candidates = [
        PathBuf::from("/home/andres/Proyects/Demantoid/target/release/dm"),
        manifest_dir.join("../../../../Demantoid/target/release/dm"),
    ];
    known_candidates.into_iter().find(|p| p.is_file())
}

fn archive_object(obj_path: &Path, lib_path: &Path, is_win_gnu_x64: bool) -> bool {
    let archivers: &[&str] = if is_win_gnu_x64 {
        &["x86_64-w64-mingw32-ar", "llvm-ar", "ar"]
    } else {
        &["ar", "llvm-ar"]
    };
    for tool in archivers {
        if let Ok(status) = Command::new(tool)
            .arg("rcs")
            .arg(lib_path)
            .arg(obj_path)
            .status()
        {
            if status.success() {
                return true;
            }
        }
    }
    false
}
