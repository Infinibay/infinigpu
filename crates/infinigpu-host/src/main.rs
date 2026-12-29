use infinigpu_host::helios_present::present_sock_path_from_env;
use infinigpu_host::server::{load_tls_config_from_env, run_servers, HostState, ServerConfig};
use infinigpu_host::vulkan_engine::{VulkanEngine, DEFAULT_HOST_VRAM_RESERVE_MB};
use log::{error, info, warn};
use std::env;
use std::sync::Arc;

fn main() {
    if env::var("RUST_LOG").is_err() {
        env::set_var("RUST_LOG", "info");
    }
    env_logger::init();

    let args: Vec<String> = env::args().collect();
    let requested_dev_no_auth = args.iter().any(|a| a == "--dev-no-auth");

    let bind_addr = env::var("INFINIGPU_BIND").unwrap_or_else(|_| "0.0.0.0:9443".to_string());
    let http_bind_addr =
        env::var("INFINIGPU_HTTP_BIND").unwrap_or_else(|_| "0.0.0.0:9444".to_string());
    let internal_bind_addr = env::var("INFINIGPU_INTERNAL_BIND")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let secret = env::var("INFINIGPU_SECRET").ok().filter(|s| !s.is_empty());
    // Never allow --dev-no-auth to bypass HMAC verification when INFINIGPU_SECRET is configured.
    let dev_no_auth = resolve_dev_no_auth(secret.is_some(), requested_dev_no_auth);
    if secret.is_some() && requested_dev_no_auth {
        warn!(
            "Ignoring --dev-no-auth because INFINIGPU_SECRET is set; enforcing HMAC-SHA256 ticket verification"
        );
    }
    let host_vram_reserve_mb = env::var("INFINIGPU_HOST_VRAM_RESERVE_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_HOST_VRAM_RESERVE_MB);

    if dev_no_auth {
        info!("InfiniGPU auth mode: dev/open (--dev-no-auth; no HMAC ticket enforcement)");
    } else if secret.is_some() {
        info!("InfiniGPU auth mode: HMAC-SHA256 ticket verification enabled");
    } else {
        warn!(
            "InfiniGPU auth mode: fail-closed (INFINIGPU_SECRET missing; TCP clients will be rejected until configured or --dev-no-auth is passed)"
        );
    }

    let engine = match VulkanEngine::new(host_vram_reserve_mb) {
        Ok(e) => Arc::new(e),
        Err(e) => {
            error!("Failed to initialize VulkanEngine: {}", e);
            std::process::exit(1);
        }
    };

    info!(
        "Initialized InfiniGPU Host with {} hardware GPU(s), elastic VRAM ballooning (host reserve={} MiB)",
        engine.gpu_count(),
        engine.host_vram_reserve_mb()
    );

    let tls_config = match load_tls_config_from_env() {
        Ok(cfg) => cfg,
        Err(e) => {
            error!("TLS configuration error: {}", e);
            std::process::exit(1);
        }
    };

    let helios_present_sock = present_sock_path_from_env();
    let state = Arc::new(HostState::new(engine, secret, dev_no_auth).with_tls_config(tls_config));
    let config = ServerConfig {
        bind_addr,
        http_bind_addr,
        internal_bind_addr,
        helios_present_sock,
        secret: state.secret.clone(),
        dev_no_auth,
    };

    if let Err(e) = run_servers(config, state) {
        error!("Server error: {}", e);
        std::process::exit(1);
    }
}

fn resolve_dev_no_auth(secret_present: bool, requested_dev_no_auth: bool) -> bool {
    if secret_present {
        false
    } else {
        requested_dev_no_auth
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_dev_no_auth;

    #[test]
    fn secret_always_overrides_dev_no_auth_flag() {
        assert!(!resolve_dev_no_auth(true, true));
        assert!(!resolve_dev_no_auth(true, false));
        assert!(resolve_dev_no_auth(false, true));
        assert!(!resolve_dev_no_auth(false, false));
    }
}
