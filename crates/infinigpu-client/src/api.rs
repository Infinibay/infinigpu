//! Pure-Rust HTTP/1.1 & HTTPS (rustls) GraphQL client for Infinibay.

pub use crate::config::{load_saved_config, save_client_config};
use crate::protocol::build_tls_client_config;
use infinigpu_proto::{is_loopback_host, parse_connection_uri, redact_uri};
use rustls::pki_types::ServerName;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

const HTTP_TIMEOUT: Duration = Duration::from_secs(10);

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct UserInfo {
    pub id: String,
    pub email: String,
    pub first_name: String,
    pub last_name: String,
    pub role: String,
}

impl UserInfo {
    pub fn display_name(&self) -> String {
        let full = format!("{} {}", self.first_name.trim(), self.last_name.trim())
            .trim()
            .to_string();
        if full.is_empty() {
            self.email.clone()
        } else {
            full
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct MachineInfo {
    pub id: String,
    pub name: String,
    pub os: String,
    pub status: String,
    pub cpu_cores: Option<i64>,
    pub ram_gb: Option<i64>,
    pub disk_size_gb: Option<i64>,
    pub gpu_pci_address: Option<String>,
    pub setup_complete: bool,
    pub template_name: Option<String>,
}

impl MachineInfo {
    pub fn specs_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if !self.os.trim().is_empty() {
            parts.push(self.os.clone());
        } else if let Some(t) = &self.template_name {
            if !t.trim().is_empty() {
                parts.push(t.clone());
            }
        }
        if let Some(c) = self.cpu_cores {
            parts.push(format!("{c} vCPU"));
        }
        if let Some(r) = self.ram_gb {
            parts.push(format!("{r} GB RAM"));
        }
        if let Some(d) = self.disk_size_gb {
            parts.push(format!("{d} GB"));
        }
        if self.gpu_pci_address.is_some() {
            parts.push("GPU".to_string());
        }
        if parts.is_empty() {
            "Virtual Desktop".to_string()
        } else {
            parts.join(" | ")
        }
    }

    pub fn is_running(&self) -> bool {
        self.status.eq_ignore_ascii_case("running")
    }

    pub fn is_stopped(&self) -> bool {
        matches!(
            self.status.to_ascii_lowercase().as_str(),
            "off" | "stopped" | "shutdown" | "suspended"
        )
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct InfiniGpuConnection {
    pub host: String,
    pub port: u16,
    pub ticket: String,
    pub vm_id: String,
    pub protocol: String,
    pub raw_link: String,
    pub api_url: Option<String>,
    pub auth_token: Option<String>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct InfinibayApi {
    server_url: String,
    use_tls: bool,
    host: String,
    port: u16,
    graphql_path: String,
    bearer_token: Option<String>,
    cookies: HashMap<String, String>,
}

impl InfinibayApi {
    pub fn new(server_url: &str) -> Result<Self, String> {
        let trimmed = server_url.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return Err("Server URL is required".to_string());
        }

        let (without_scheme, explicit_tls) =
            if let Some(rest) = trimmed.strip_prefix("https://") {
                (rest, Some(true))
            } else if let Some(rest) = trimmed.strip_prefix("http://") {
                (rest, Some(false))
            } else {
                (trimmed, None)
            };

        let (authority, path_part) = match without_scheme.find('/') {
            Some(idx) => (&without_scheme[..idx], &without_scheme[idx..]),
            None => (without_scheme, ""),
        };

        if authority.is_empty() {
            return Err("Invalid server URL: missing host".to_string());
        }

        let (host, explicit_port) = if authority.starts_with('[') {
            let end = authority
                .find(']')
                .ok_or_else(|| "Invalid server URL: unclosed IPv6 bracket".to_string())?;
            let h = &authority[..=end];
            let rest_port = &authority[end + 1..];
            let p = if rest_port.is_empty() {
                None
            } else if let Some(p_str) = rest_port.strip_prefix(':') {
                let parsed: u16 = p_str
                    .parse()
                    .map_err(|_| format!("Invalid port in server URL: '{p_str}'"))?;
                Some(parsed)
            } else {
                return Err("Invalid server URL: malformed IPv6 host:port".to_string());
            };
            (h.to_string(), p)
        } else if let Some(colon) = authority.rfind(':') {
            let h = &authority[..colon];
            let p_str = &authority[colon + 1..];
            let p: u16 = p_str
                .parse()
                .map_err(|_| format!("Invalid port in server URL: '{p_str}'"))?;
            (h.to_string(), Some(p))
        } else {
            (authority.to_string(), None)
        };

        let loopback = is_loopback_host(&host);
        let use_tls = match explicit_tls {
            Some(true) => true,
            Some(false) => {
                if !loopback {
                    return Err(
                        "Plaintext http:// is only permitted for loopback hosts; use https://"
                            .to_string(),
                    );
                }
                false
            }
            // Scheme omitted: default to HTTPS for remote hosts, HTTP for loopback local dev.
            None => !loopback,
        };

        let port = explicit_port.unwrap_or_else(|| {
            if use_tls {
                443
            } else if explicit_tls.is_some() {
                80
            } else {
                4000
            }
        });

        let graphql_path = if path_part.is_empty() || path_part == "/" {
            "/graphql".to_string()
        } else {
            path_part.to_string()
        };

        Ok(Self {
            server_url: trimmed.to_string(),
            use_tls,
            host,
            port,
            graphql_path,
            bearer_token: None,
            cookies: HashMap::new(),
        })
    }

    pub fn is_tls(&self) -> bool {
        self.use_tls
    }

    #[allow(dead_code)]
    pub fn server_url(&self) -> &str {
        &self.server_url
    }

    pub fn from_bearer_token(server_url: &str, token: &str) -> Result<Self, String> {
        let mut api = Self::new(server_url)?;
        let tok = token.trim();
        if tok.is_empty() {
            return Err("Authentication token is required".to_string());
        }
        api.bearer_token = Some(tok.to_string());
        Ok(api)
    }

    pub fn bearer_token(&self) -> Option<&str> {
        self.bearer_token.as_deref()
    }

    pub fn login(&mut self, email: &str, password: &str) -> Result<UserInfo, String> {
        let query = r#"
            mutation Login($email: String!, $password: String!) {
                login(email: $email, password: $password) {
                    token
                    expiresIn
                    user {
                        id
                        email
                        firstName
                        lastName
                        role
                    }
                }
            }
        "#;
        let variables = json!({
            "email": email.trim(),
            "password": password,
        });

        let (data, new_cookies) = self.graphql_request(query, variables)?;
        for (k, v) in new_cookies {
            self.cookies.insert(k, v);
        }

        let login_obj = data
            .get("login")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "Login failed: empty response".to_string())?;

        if let Some(tok) = login_obj.get("token").and_then(|v| v.as_str()) {
            if !tok.is_empty() {
                self.bearer_token = Some(tok.to_string());
            }
        }

        let user = login_obj
            .get("user")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "Login failed: missing user payload".to_string())?;

        Ok(UserInfo {
            id: user
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            email: user
                .get("email")
                .and_then(|v| v.as_str())
                .unwrap_or(email.trim())
                .to_string(),
            first_name: user
                .get("firstName")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            last_name: user
                .get("lastName")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            role: user
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
        })
    }

    pub fn list_machines(&self) -> Result<Vec<MachineInfo>, String> {
        let query = r#"
            query Machines {
                machines {
                    id
                    name
                    os
                    status
                    cpuCores
                    ramGB
                    diskSizeGB
                    gpuPciAddress
                    setupComplete
                    template {
                        name
                    }
                }
            }
        "#;
        let (data, _) = self.graphql_request(query, json!({}))?;
        let arr = data
            .get("machines")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "Unexpected response: missing machines list".to_string())?;

        let mut list = Vec::with_capacity(arr.len());
        for item in arr {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let id = obj
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            if id.is_empty() {
                continue;
            }
            list.push(MachineInfo {
                id,
                name: obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Unnamed VM")
                    .to_string(),
                os: obj
                    .get("os")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string(),
                status: obj
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown")
                    .to_string(),
                cpu_cores: obj.get("cpuCores").and_then(|v| v.as_i64()),
                ram_gb: obj.get("ramGB").and_then(|v| v.as_i64()),
                disk_size_gb: obj.get("diskSizeGB").and_then(|v| v.as_i64()),
                gpu_pci_address: obj
                    .get("gpuPciAddress")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                setup_complete: obj
                    .get("setupComplete")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                template_name: obj
                    .get("template")
                    .and_then(|t| t.get("name"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
            });
        }
        Ok(list)
    }

    pub fn power_on(&self, machine_id: &str) -> Result<(), String> {
        let query = r#"
            mutation PowerOn($id: String!) {
                powerOn(id: $id) {
                    success
                    message
                }
            }
        "#;
        let (data, _) = self.graphql_request(query, json!({ "id": machine_id }))?;
        let res = data
            .get("powerOn")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "Unexpected powerOn response".to_string())?;
        let ok = res.get("success").and_then(|v| v.as_bool()).unwrap_or(false);
        if ok {
            Ok(())
        } else {
            let msg = res
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("Failed to start VM");
            Err(msg.to_string())
        }
    }

    pub fn power_off(&self, machine_id: &str) -> Result<(), String> {
        let query = r#"
            mutation PowerOff($id: String!) {
                powerOff(id: $id) {
                    success
                    message
                }
            }
        "#;
        let (data, _) = self.graphql_request(query, json!({ "id": machine_id }))?;
        let res = data
            .get("powerOff")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "Unexpected powerOff response".to_string())?;
        let ok = res.get("success").and_then(|v| v.as_bool()).unwrap_or(false);
        if ok {
            Ok(())
        } else {
            let msg = res
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("Failed to power off VM");
            Err(msg.to_string())
        }
    }

    pub fn restart_machine(&self, machine_id: &str) -> Result<(), String> {
        let query = r#"
            mutation RestartMachine($id: String!) {
                restartMachine(id: $id) {
                    success
                    message
                }
            }
        "#;
        let (data, _) = self.graphql_request(query, json!({ "id": machine_id }))?;
        let res = data
            .get("restartMachine")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "Unexpected restartMachine response".to_string())?;
        let ok = res.get("success").and_then(|v| v.as_bool()).unwrap_or(false);
        if ok {
            Ok(())
        } else {
            let msg = res
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("Failed to restart VM");
            Err(msg.to_string())
        }
    }

    pub fn get_infinigpu_connection(
        &self,
        machine_id: &str,
    ) -> Result<InfiniGpuConnection, String> {
        let query = r#"
            query GraphicConnection($id: String!) {
                graphicConnection(id: $id) {
                    link
                    password
                    protocol
                }
            }
        "#;
        let (data, _) = self.graphql_request(query, json!({ "id": machine_id }))?;
        let conn = data
            .get("graphicConnection")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "Console connection unavailable for this VM".to_string())?;

        let link = conn
            .get("link")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let protocol = conn
            .get("protocol")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();

        if !protocol.eq_ignore_ascii_case("infinigpu")
            && !link.starts_with("infinibay://")
            && !link.starts_with("infinigpu://")
        {
            return Err(format!(
                "VM uses '{protocol}' protocol instead of InfiniGPU (enable InfiniGPU on backend/VM)"
            ));
        }

        let parsed = parse_connection_uri(&link)
            .map_err(|e| format!("Invalid InfiniGPU URI '{}': {e}", redact_uri(&link)))?;

        let mut host = parsed.host;
        // If backend returned loopback while we're talking to a remote API host, dial the API host.
        if is_loopback_host(&host) && !is_loopback_host(&self.host) {
            host = self.host.clone();
        }

        let ticket = parsed.ticket;

        Ok(InfiniGpuConnection {
            host,
            port: parsed.port,
            ticket,
            vm_id: machine_id.to_string(),
            protocol: "infinigpu".to_string(),
            raw_link: link,
            api_url: parsed.api_url.or_else(|| Some(self.server_url.clone())),
            auth_token: parsed.auth_token.or_else(|| self.bearer_token.clone()),
        })
    }

    fn graphql_request(
        &self,
        query: &str,
        variables: Value,
    ) -> Result<(Value, Vec<(String, String)>), String> {
        let payload = json!({
            "query": query,
            "variables": variables,
        });
        let body = serde_json::to_string(&payload)
            .map_err(|e| format!("Failed to serialize GraphQL request: {e}"))?;

        let endpoint = format!("{}:{}", self.host, self.port);
        let addrs: Vec<_> = endpoint
            .to_socket_addrs()
            .map_err(|e| format!("Could not resolve {endpoint}: {e}"))?
            .collect();
        if addrs.is_empty() {
            return Err(format!("No address resolved for {endpoint}"));
        }

        let mut last_err = None;
        let mut connected = None;
        for addr in &addrs {
            match TcpStream::connect_timeout(addr, HTTP_TIMEOUT) {
                Ok(stream) => {
                    connected = Some(stream);
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                }
            }
        }
        let tcp = connected.ok_or_else(|| {
            format!(
                "Cannot connect to {endpoint}: {}",
                last_err
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "no reachable addresses".to_string())
            )
        })?;
        let _ = tcp.set_read_timeout(Some(HTTP_TIMEOUT));
        let _ = tcp.set_write_timeout(Some(HTTP_TIMEOUT));

        let is_default_port = (self.use_tls && self.port == 443) || (!self.use_tls && self.port == 80);
        let host_header = if is_default_port {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        };

        let mut req = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.graphql_path,
            host_header,
            body.len()
        );
        if let Some(tok) = &self.bearer_token {
            req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
        }
        if !self.cookies.is_empty() {
            let cookie_str: Vec<String> = self
                .cookies
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect();
            req.push_str(&format!("Cookie: {}\r\n", cookie_str.join("; ")));
        }
        req.push_str("\r\n");
        req.push_str(&body);

        let mut raw_resp = Vec::new();
        if self.use_tls {
            let tls_cfg = build_tls_client_config()?;
            let host_clean = self
                .host
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(&self.host)
                .to_string();
            let server_name = ServerName::try_from(host_clean)
                .map_err(|_| format!("Invalid TLS host name '{}'", self.host))?;
            let tls_conn = rustls::ClientConnection::new(tls_cfg, server_name)
                .map_err(|e| format!("TLS setup failed: {e}"))?;
            let mut stream = rustls::StreamOwned::new(tls_conn, tcp);
            stream
                .write_all(req.as_bytes())
                .map_err(|e| format!("Failed to send HTTPS request: {e}"))?;
            stream
                .flush()
                .map_err(|e| format!("Failed to flush HTTPS request: {e}"))?;
            match stream.read_to_end(&mut raw_resp) {
                Ok(_) => {}
                // Some reverse proxies close TCP without sending a TLS close_notify after Connection: close.
                Err(ref e)
                    if e.kind() == std::io::ErrorKind::UnexpectedEof
                        && raw_resp.windows(4).any(|w| w == b"\r\n\r\n") => {}
                Err(e) => return Err(format!("Failed to read HTTPS response: {e}")),
            }
        } else {
            let mut stream = tcp;
            stream
                .write_all(req.as_bytes())
                .map_err(|e| format!("Failed to send request: {e}"))?;
            stream
                .flush()
                .map_err(|e| format!("Failed to flush request: {e}"))?;
            stream
                .read_to_end(&mut raw_resp)
                .map_err(|e| format!("Failed to read response: {e}"))?;
        }

        let (status, headers, resp_body) = parse_http_response(&raw_resp)?;
        let cookies = extract_set_cookies(&headers);

        let parsed_json: Value = serde_json::from_slice(&resp_body).map_err(|e| {
            let snippet = String::from_utf8_lossy(&resp_body);
            let short: String = snippet.chars().take(120).collect();
            format!("Invalid JSON response (HTTP {status}): {e} ({short})")
        })?;

        if let Some(errors) = parsed_json.get("errors").and_then(|v| v.as_array()) {
            if let Some(first) = errors.first() {
                let msg = first
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("GraphQL error");
                return Err(msg.to_string());
            }
        }

        if !(200..300).contains(&status) {
            return Err(format!("Server returned HTTP {status}"));
        }

        let data = parsed_json
            .get("data")
            .cloned()
            .unwrap_or(Value::Null);
        Ok((data, cookies))
    }
}

type ParsedHttpResponse = (u16, Vec<(String, String)>, Vec<u8>);

fn parse_http_response(raw: &[u8]) -> Result<ParsedHttpResponse, String> {
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "Malformed HTTP response: missing header terminator".to_string())?;

    let header_bytes = &raw[..header_end];
    let body_bytes = &raw[header_end + 4..];

    let header_str = String::from_utf8_lossy(header_bytes);
    let mut lines = header_str.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "Malformed HTTP response: missing status line".to_string())?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("Invalid HTTP status line: {status_line}"))?;

    let mut headers = Vec::new();
    let mut is_chunked = false;
    let mut content_length: Option<usize> = None;

    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            } else if key == "content-length" {
                content_length = val.parse().ok();
            }
            headers.push((key, val));
        }
    }

    let body = if is_chunked {
        decode_chunked(body_bytes)?
    } else if let Some(len) = content_length {
        body_bytes[..len.min(body_bytes.len())].to_vec()
    } else {
        body_bytes.to_vec()
    };

    Ok((status, headers, body))
}

fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    while let Some(crlf) = data.windows(2).position(|w| w == b"\r\n") {
        let size_str = std::str::from_utf8(&data[..crlf])
            .map_err(|_| "Invalid UTF-8 in chunk size".to_string())?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| format!("Invalid chunk size '{size_str}'"))?;
        data = &data[crlf + 2..];
        if size == 0 {
            break;
        }
        if data.len() < size {
            out.extend_from_slice(data);
            break;
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size..];
        if data.starts_with(b"\r\n") {
            data = &data[2..];
        }
    }
    Ok(out)
}

fn extract_set_cookies(headers: &[(String, String)]) -> Vec<(String, String)> {
    let mut cookies = Vec::new();
    for (k, v) in headers {
        if k == "set-cookie" {
            if let Some(pair) = v.split(';').next() {
                if let Some((name, val)) = pair.split_once('=') {
                    let n = name.trim();
                    if !n.is_empty() {
                        cookies.push((n.to_string(), val.trim().to_string()));
                    }
                }
            }
        }
    }
    cookies
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn decodes_chunked_body() {
        let raw = b"4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n";
        let decoded = decode_chunked(raw).unwrap();
        assert_eq!(decoded, b"Wikipedia");
    }

    #[test]
    fn login_preserves_cookies_and_bearer_and_lists_machines() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = thread::spawn(move || {
            for idx in 0..3 {
                let (mut sock, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).to_string();

                let resp = match idx {
                    0 => {
                        assert!(req.contains("mutation Login"));
                        let body = r#"{"data":{"login":{"token":"jwt-abc","expiresIn":900,"user":{"id":"u1","email":"admin@infinibay.io","firstName":"Admin","lastName":"User","role":"admin"}}}}"#;
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nSet-Cookie: accessToken=cookie-xyz; HttpOnly; Path=/\r\nContent-Length: {}\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    1 => {
                        assert!(req.contains("Authorization: Bearer jwt-abc"));
                        assert!(req.contains("Cookie: accessToken=cookie-xyz"));
                        let body = r#"{"data":{"machines":[{"id":"vm-123","name":"Workstation 1","os":"Ubuntu 24.04","status":"running","cpuCores":8,"ramGB":16,"diskSizeGB":100,"gpuPciAddress":"0000:01:00.0","setupComplete":true,"template":{"name":"Ubuntu GPU"}}]}}"#;
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                    _ => {
                        let body = r#"{"data":{"graphicConnection":{"link":"infinigpu://tok-999@127.0.0.1/infinigpu/session/tok-999","password":"","protocol":"infinigpu"}}}"#;
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                            body.len(),
                            body
                        )
                    }
                };
                sock.write_all(resp.as_bytes()).unwrap();
            }
        });

        let mut api = InfinibayApi::new(&format!("http://127.0.0.1:{port}")).unwrap();
        let user = api.login("admin@infinibay.io", "secret").unwrap();
        assert_eq!(user.email, "admin@infinibay.io");

        let machines = api.list_machines().unwrap();
        assert_eq!(machines.len(), 1);
        assert_eq!(machines[0].id, "vm-123");
        assert!(machines[0].is_running());

        let conn = api.get_infinigpu_connection("vm-123").unwrap();
        assert_eq!(conn.ticket, "tok-999");
        assert_eq!(conn.port, 9443);
        assert_eq!(conn.vm_id, "vm-123");

        server.join().unwrap();
    }

    #[test]
    fn extract_set_cookies_chunked_extensions_and_api_url_validation() {
        let headers = vec![
            ("content-type".into(), "application/json".into()),
            (
                "set-cookie".into(),
                "accessToken=abc123; Path=/; HttpOnly".into(),
            ),
            ("set-cookie".into(), "refresh=xyz; SameSite=Lax".into()),
            ("set-cookie".into(), "=ignored".into()),
        ];
        assert_eq!(
            extract_set_cookies(&headers),
            vec![
                ("accessToken".into(), "abc123".into()),
                ("refresh".into(), "xyz".into()),
            ]
        );

        // Chunked body with chunk extension and uppercase hex
        let raw = b"A;ext=1\r\n0123456789\r\n0\r\n\r\n";
        assert_eq!(decode_chunked(raw).unwrap(), b"0123456789");
        assert!(decode_chunked(b"ZZZZ\r\nabc\r\n").is_err());

        // URL validation & TLS detection
        assert!(InfinibayApi::new("ftp://invalid.example.com").is_err());
        assert!(InfinibayApi::new("http://").is_err());
        let http_api = InfinibayApi::new("http://127.0.0.1:4000").unwrap();
        assert!(!http_api.is_tls());
        let https_api = InfinibayApi::new("https://app.example.com").unwrap();
        assert!(https_api.is_tls());
    }
}
