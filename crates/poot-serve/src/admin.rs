//! The LoRA administration surface (spec 248, epic 129 B8) and its trust boundary.
//!
//! Card 315 defines the trust boundary. A loopback listener without an admin key uses a local-process
//! trust model. A non-loopback listener without a key disables every admin route. Naming a key file
//! with `--lora-admin-key-file` on either listener class requires the exact bearer credential. Only admin
//! routes are gated; inference stays unauthenticated. After bounded request-head parsing,
//! authorization runs before body handling, route-shape handling or JSON parsing.
//!
//! The route family is `/v1/lora_adapters`, alongside the existing `/v1/models` naming (see
//! `http.rs`'s `handle` dispatch for the other routes): `GET` lists, `POST {"name", "path"}` hot-loads
//! and `DELETE /v1/lora_adapters/{name}` hot-unloads. The operations run on the engine thread, which
//! owns the driver: this module is the channel client (`submit_admin`) and the response mapping. A
//! malformed path is 404 and a method no route takes is 405.

use std::net::{IpAddr, TcpStream};
use std::path::Path;

use anyhow::Result;
use ring::digest;
use serde::Deserialize;
use subtle::ConstantTimeEq;

use crate::config::ConfigError;
use crate::http::{AuthorizationHeader, respond, respond_error};
use crate::lifecycle::submit_admin;
use crate::types::{AdapterInfo, AdminError, AdminReply, AdminRequest, Served};

/// A bearer key read from the file `--lora-admin-key-file` names. The key never appears in `argv`
/// (where `ps` shows it), and the type has no `Display` and a redacted `Debug`, so logging cannot
/// format it.
#[derive(Clone)]
pub(crate) struct AdminKey(String);

impl std::fmt::Debug for AdminKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AdminKey(..)")
    }
}

impl AdminKey {
    /// Read and validate the key in `path`: one RFC 6750 `b64token`, with the trailing line break an
    /// editor or `echo` leaves. An unreadable file, an empty file and a key with any other whitespace
    /// are each an error.
    pub(crate) fn from_file(path: &str) -> std::result::Result<Self, ConfigError> {
        let raw = std::fs::read_to_string(Path::new(path)).map_err(|source| {
            ConfigError::KeyFileUnreadable {
                path: path.into(),
                source,
            }
        })?;
        let key = raw.trim_end_matches(['\n', '\r']);
        check_key(key).map_err(|source| ConfigError::KeyFile {
            path: path.into(),
            source: Box::new(source),
        })?;
        Ok(Self(key.to_string()))
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

fn check_key(key: &str) -> std::result::Result<(), ConfigError> {
    if is_b64token(key) {
        Ok(())
    } else {
        Err(ConfigError::KeyShape)
    }
}

/// Deployment policy for the LoRA administration routes. The credential-bearing variant has no
/// `Debug` or `Display` implementation, so structured logging cannot format its secret.
pub(crate) struct LoraAdminPolicy {
    access: LoraAdminAccess,
}

enum LoraAdminAccess {
    LocalOnly,
    Bearer(AdminCredential),
    Disabled,
}

struct AdminCredential([u8; digest::SHA256_OUTPUT_LEN]);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoraAdminPolicyMode {
    LocalOnly,
    BearerRequired,
    Disabled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoraAdminDenial {
    Authentication,
    Disabled,
}

impl LoraAdminPolicy {
    /// Build the policy from the address the listener bound and an optional configured key.
    /// `configured_key` is the key `--lora-admin-key-file` named, when given.
    pub(crate) fn from_configured_key(
        listener_ip: IpAddr,
        configured_key: Option<&str>,
    ) -> std::result::Result<Self, ConfigError> {
        let access = match configured_key {
            Some(key) => {
                check_key(key)?;
                LoraAdminAccess::Bearer(AdminCredential(credential_digest(key.as_bytes())))
            }
            None if listener_ip.is_loopback() => LoraAdminAccess::LocalOnly,
            None => LoraAdminAccess::Disabled,
        };
        Ok(Self { access })
    }

    pub(crate) fn mode(&self) -> LoraAdminPolicyMode {
        match self.access {
            LoraAdminAccess::LocalOnly => LoraAdminPolicyMode::LocalOnly,
            LoraAdminAccess::Bearer(_) => LoraAdminPolicyMode::BearerRequired,
            LoraAdminAccess::Disabled => LoraAdminPolicyMode::Disabled,
        }
    }

    pub(crate) fn authorize(
        &self,
        authorization: &AuthorizationHeader,
    ) -> std::result::Result<(), LoraAdminDenial> {
        let authorization = match authorization {
            AuthorizationHeader::Missing => None,
            AuthorizationHeader::Single(value) => Some(value.as_str()),
            AuthorizationHeader::Duplicate => return Err(LoraAdminDenial::Authentication),
        };
        match &self.access {
            LoraAdminAccess::LocalOnly => Ok(()),
            LoraAdminAccess::Disabled => Err(LoraAdminDenial::Disabled),
            LoraAdminAccess::Bearer(expected) => {
                let presented = authorization
                    .and_then(parse_bearer_credential)
                    .ok_or(LoraAdminDenial::Authentication)?;
                if credential_matches(&expected.0, presented.as_bytes()) {
                    Ok(())
                } else {
                    Err(LoraAdminDenial::Authentication)
                }
            }
        }
    }
}

/// Parse RFC 6750's `Bearer` credentials shape: a case-insensitive scheme, one or more HTTP SP
/// bytes, and exactly one case-sensitive `b64token`. HTAB is not the separator. Malformed headers
/// take the same response path as a missing or incorrect credential.
fn parse_bearer_credential(raw: &str) -> Option<&str> {
    let separator = raw.find(' ')?;
    let (scheme, rest) = raw.split_at(separator);
    let token = rest.trim_start_matches(' ');
    (scheme.eq_ignore_ascii_case("Bearer") && is_b64token(token)).then_some(token)
}

/// RFC 6750 `b64token`: one or more alphanumeric or `-._~+/` bytes, optionally followed by padding
/// `=`. Narrower than "visible ASCII"; rejects all Unicode and whitespace.
fn is_b64token(token: &str) -> bool {
    let bytes = token.as_bytes();
    let unpadded_len = bytes
        .iter()
        .position(|&byte| byte == b'=')
        .unwrap_or(bytes.len());
    unpadded_len > 0
        && bytes[..unpadded_len].iter().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'+' | b'/')
        })
        && bytes[unpadded_len..].iter().all(|&byte| byte == b'=')
}

fn credential_digest(credential: &[u8]) -> [u8; digest::SHA256_OUTPUT_LEN] {
    digest::digest(&digest::SHA256, credential)
        .as_ref()
        .try_into()
        .expect("SHA-256 has the declared fixed output size")
}

/// Compare fixed-size SHA-256 digests with `subtle`'s constant-time primitive. Parsing and hashing
/// scale with the presented field length, which the caller already knows; stored state and
/// comparison work are independent of the configured credential length.
fn credential_matches(expected_digest: &[u8; digest::SHA256_OUTPUT_LEN], presented: &[u8]) -> bool {
    let presented_digest = credential_digest(presented);
    bool::from(expected_digest.ct_eq(&presented_digest))
}

pub(crate) fn respond_lora_admin_denial(
    stream: &mut TcpStream,
    denial: LoraAdminDenial,
) -> Result<()> {
    match denial {
        LoraAdminDenial::Authentication => respond_error(
            stream,
            401,
            "LoRA administration requires valid bearer credentials",
            "authentication_error",
        ),
        LoraAdminDenial::Disabled => respond_error(
            stream,
            403,
            "LoRA administration is disabled on this listener",
            "permission_error",
        ),
    }
}

#[derive(Deserialize)]
struct LoraHotLoadReq {
    name: String,
    path: String,
}

/// Route one already-authorized `/v1/lora_adapters[/*]` request. Request-head authorization is owned
/// by `http.rs`, so this function cannot move the guard below an adapter operation.
pub(crate) fn handle_lora_admin(
    stream: &mut TcpStream,
    served: &Served,
    method: &str,
    path: &str,
    body: &str,
) -> Result<()> {
    let unknown_path = |stream: &mut TcpStream| {
        respond_error(
            stream,
            404,
            "unknown lora_adapters path",
            "invalid_request_error",
        )
    };
    if path.contains('?') {
        return match method {
            "GET" | "POST" | "DELETE" => unknown_path(stream),
            _ => respond_error(stream, 405, "method not allowed", "invalid_request_error"),
        };
    }
    let request = match (method, path.strip_prefix("/v1/lora_adapters/")) {
        ("GET", None) => AdminRequest::List,
        ("POST", None) => match serde_json::from_str::<LoraHotLoadReq>(body) {
            Ok(req) if !req.name.is_empty() && !req.path.is_empty() => AdminRequest::Load {
                name: req.name,
                path: req.path,
            },
            Ok(_) => {
                return respond_error(
                    stream,
                    400,
                    "both \"name\" and \"path\" must be non-empty",
                    "invalid_request_error",
                );
            }
            Err(e) => return respond_error(stream, 400, e, "invalid_request_error"),
        },
        ("DELETE", Some(name)) if !name.is_empty() => AdminRequest::Unload {
            name: name.to_string(),
        },
        ("GET" | "POST" | "DELETE", _) => return unknown_path(stream),
        _ => return respond_error(stream, 405, "method not allowed", "invalid_request_error"),
    };
    match submit_admin(&served.engine, request) {
        Ok(reply) => respond(stream, 200, &reply_json(&reply)),
        Err(error) => respond_admin_error(stream, &error),
    }
}

fn adapter_json(info: &AdapterInfo) -> serde_json::Value {
    serde_json::json!({ "name": info.name, "index": info.index })
}

/// The 200 body of an administration reply.
fn reply_json(reply: &AdminReply) -> String {
    match reply {
        AdminReply::Adapters(adapters) => {
            let data: Vec<_> = adapters.iter().map(adapter_json).collect();
            serde_json::json!({ "object": "list", "data": data })
        }
        AdminReply::Loaded(info) => adapter_json(info),
        AdminReply::Unloaded(info) => {
            serde_json::json!({ "name": info.name, "freed_index": info.index })
        }
    }
    .to_string()
}

/// An administration failure as its status says: a refusal by its class, 404 for a name nothing holds,
/// 409 for an adapter running requests hold (the request is well-formed but cannot be satisfied right
/// now; retry later).
fn respond_admin_error(stream: &mut TcpStream, error: &AdminError) -> Result<()> {
    let status = error.status();
    let type_ = match error {
        AdminError::Busy(_) => "conflict_error",
        _ if status < 500 => "invalid_request_error",
        _ => "server_error",
    };
    respond_error(stream, status, error, type_)
}
