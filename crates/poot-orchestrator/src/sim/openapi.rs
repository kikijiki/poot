//! Committed RunPod REST v2 OpenAPI 3.1 snapshot, JSON Schema 2020-12 validator, and `dev openapi-drift`.
//!
//! Every request the in-process mock v2 service receives and every response it sends is validated against the
//! committed snapshot of `https://api.runpod.io/v2/openapi.json` (design 9.3, SC-010). Because the validator
//! evaluates JSON Schema 2020-12 keywords including `allOf`, `$ref`, `if`/`then`/`else`, `additionalProperties`,
//! and `unevaluatedProperties: false`, unknown create fields (such as revision 1's `minDownloadMbps`) and
//! responses missing required fields fail immediately instead of being silently accepted by a hand-written mock.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use regex_automata::meta::Regex;
use serde_json::Value;

/// Typed errors parsing, fetching, or diffing a RunPod v2 OpenAPI specification.
#[derive(Debug, thiserror::Error)]
pub(crate) enum OpenApiError {
    #[error("parse OpenAPI JSON")]
    ParseJson(#[from] serde_json::Error),
    #[error("OpenAPI document missing `paths` object")]
    MissingPathsObject,
    #[error("read OpenAPI file {path}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("build HTTP client")]
    BuildClient(#[source] reqwest::Error),
    #[error("GET {url}")]
    Fetch {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("read OpenAPI response body from {url}")]
    ReadBody {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("GET {url} failed with HTTP {status}: {body}")]
    HttpStatus {
        url: String,
        status: u16,
        body: String,
    },
    #[error("RunPod v2 OpenAPI drifted on {count} item(s) in the used surface")]
    DriftDetected { count: usize },
}

/// Production URL of RunPod's public REST v2 OpenAPI document (no API key required).
pub(crate) const OPENAPI_SNAPSHOT_URL: &str = "https://api.runpod.io/v2/openapi.json";

/// UTC date the committed snapshot was fetched.
pub(crate) const OPENAPI_SNAPSHOT_DATE: &str = "2026-12-06";

/// Pinned SHA-256 hex digest of `tests/fixtures/runpod-v2-openapi.json`.
pub(crate) const OPENAPI_SNAPSHOT_SHA256: &str =
    "ee63b7d169e48cfdd7bc7caf28c0c595c07bea8e9507c73cea67cbee6aa8f180";

/// Raw committed OpenAPI 3.1 snapshot bundled into the binary for both tests and `dev openapi-drift`.
pub(crate) const OPENAPI_SNAPSHOT_JSON: &str =
    include_str!("../../tests/fixtures/runpod-v2-openapi.json");

/// The nine RunPod REST v2 operations the orchestrator uses (design 9.3 + stage 0c logs).
pub(crate) const USED_OPERATIONS: &[(&str, &str)] = &[
    ("post", "/v2/pods"),
    ("get", "/v2/pods"),
    ("get", "/v2/pods/{id}"),
    ("get", "/v2/pods/{id}/logs"),
    ("delete", "/v2/pods/{id}"),
    ("get", "/v2/catalog/gpus"),
    ("get", "/v2/billing/balance"),
    ("get", "/v2/account/limits"),
    ("get", "/v2/billing/pods"),
];

/// Compute the lowercase hex SHA-256 digest of `bytes`.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let mut out = String::with_capacity(digest.as_ref().len() * 2);
    for byte in digest.as_ref() {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

enum CompiledRegex {
    Valid(Regex),
    Invalid(String),
}

impl CompiledRegex {
    fn compile(pat: &str) -> Self {
        match Regex::new(pat) {
            Ok(re) => Self::Valid(re),
            Err(err) => Self::Invalid(err.to_string()),
        }
    }
}

/// Parsed OpenAPI 3.1 document used for in-process request/response validation and drift checks.
pub(crate) struct OpenApiSpec {
    root: Value,
    sha256: String,
    path_templates: Vec<PathTemplate>,
    compiled_regexes: HashMap<String, CompiledRegex>,
}

struct PathTemplate {
    template: String,
    segments: Vec<PathSegment>,
}

/// Typed failure resolving a local JSON Pointer `$ref` inside an OpenAPI document.
#[derive(Debug, Clone, thiserror::Error)]
enum RefError {
    #[error("unsupported non-local $ref {pointer:?}")]
    Unsupported { pointer: String },
    #[error("unresolved $ref {pointer:?} at segment {segment:?}")]
    Unresolved { pointer: String, segment: String },
}

/// Typed OpenAPI request or response validation failure carrying every schema violation.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{}", self.violations.join("; "))]
pub(crate) struct ContractFailure {
    pub(crate) violations: Vec<String>,
}

impl ContractFailure {
    fn single(violation: String) -> Self {
        Self {
            violations: vec![violation],
        }
    }
}

enum PathSegment {
    Literal(String),
    Param(String),
}

impl OpenApiSpec {
    /// The committed RunPod v2 snapshot, parsed once per process.
    pub(crate) fn bundled() -> &'static OpenApiSpec {
        static SPEC: OnceLock<OpenApiSpec> = OnceLock::new();
        SPEC.get_or_init(|| {
            Self::from_json(OPENAPI_SNAPSHOT_JSON)
                .inspect(|spec| {
                    assert_eq!(
                        spec.sha256(),
                        OPENAPI_SNAPSHOT_SHA256,
                        "committed RunPod v2 OpenAPI snapshot sha256 mismatch"
                    );
                })
                .expect("committed RunPod v2 OpenAPI snapshot must parse")
        })
    }

    /// Parse an OpenAPI JSON document and index its path templates.
    pub(crate) fn from_json(text: &str) -> Result<Self, OpenApiError> {
        let root: Value = serde_json::from_str(text)?;
        let paths = root
            .get("paths")
            .and_then(Value::as_object)
            .ok_or(OpenApiError::MissingPathsObject)?;
        let mut path_templates = Vec::with_capacity(paths.len());
        for template in paths.keys() {
            let segments = template
                .split('/')
                .filter(|s| !s.is_empty())
                .map(|seg| {
                    if let Some(name) = seg.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
                        PathSegment::Param(name.to_string())
                    } else {
                        PathSegment::Literal(seg.to_string())
                    }
                })
                .collect();
            path_templates.push(PathTemplate {
                template: template.clone(),
                segments,
            });
        }
        // Prefer exact literal matches over parameterized templates when two templates share length.
        path_templates.sort_by_key(|tpl| {
            let params = tpl
                .segments
                .iter()
                .filter(|seg| matches!(seg, PathSegment::Param(_)))
                .count();
            (params, tpl.template.clone())
        });
        let mut compiled_regexes = HashMap::new();
        collect_compiled_regexes(&root, &mut compiled_regexes);
        Ok(Self {
            root,
            sha256: sha256_hex(text.as_bytes()),
            path_templates,
            compiled_regexes,
        })
    }

    fn match_regex(&self, pat: &str, text: &str, path: &str, errors: &mut Vec<String>) {
        let fallback;
        let compiled = match self.compiled_regexes.get(pat) {
            Some(c) => c,
            None => {
                fallback = CompiledRegex::compile(pat);
                &fallback
            }
        };
        match compiled {
            CompiledRegex::Valid(re) => {
                if !re.is_match(text) {
                    errors.push(format!(
                        "{path}: string {text:?} does not match pattern {pat:?}"
                    ));
                }
            }
            CompiledRegex::Invalid(e) => {
                errors.push(format!("{path}: invalid regex {pat:?}: {e}"));
            }
        }
    }

    /// Lowercase hex SHA-256 of the raw JSON text this spec was parsed from.
    pub(crate) fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Match a concrete request path (without query string) to an OpenAPI template and extracted path params.
    fn match_path(&self, path: &str) -> Option<(&str, Vec<(String, String)>)> {
        let concrete: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        for tpl in &self.path_templates {
            if tpl.segments.len() != concrete.len() {
                continue;
            }
            let mut params = Vec::new();
            let mut matched = true;
            for (seg, actual) in tpl.segments.iter().zip(&concrete) {
                match seg {
                    PathSegment::Literal(lit) if lit == actual => {}
                    PathSegment::Param(name) if !actual.is_empty() => {
                        params.push((name.clone(), (*actual).to_string()));
                    }
                    _ => {
                        matched = false;
                        break;
                    }
                }
            }
            if matched {
                return Some((tpl.template.as_str(), params));
            }
        }
        None
    }

    /// Resolve a local JSON pointer (`#/components/schemas/...`) inside this document.
    fn resolve_ref(&self, pointer: &str) -> Result<&Value, RefError> {
        let Some(rest) = pointer.strip_prefix("#/") else {
            return Err(RefError::Unsupported {
                pointer: pointer.to_string(),
            });
        };
        let mut cur = &self.root;
        for raw_part in rest.split('/') {
            let next = if raw_part.contains('~') {
                let part = raw_part.replace("~1", "/").replace("~0", "~");
                cur.get(&part).ok_or_else(|| RefError::Unresolved {
                    pointer: pointer.to_string(),
                    segment: part,
                })?
            } else {
                cur.get(raw_part).ok_or_else(|| RefError::Unresolved {
                    pointer: pointer.to_string(),
                    segment: raw_part.to_string(),
                })?
            };
            cur = next;
        }
        Ok(cur)
    }

    fn resolve_maybe_ref<'a>(&'a self, node: &'a Value) -> Result<&'a Value, RefError> {
        if let Some(pointer) = node.get("$ref").and_then(Value::as_str) {
            self.resolve_ref(pointer)
        } else {
            Ok(node)
        }
    }

    /// Validate an incoming HTTP request against the operation's parameters and request body schema.
    pub(crate) fn validate_request(
        &self,
        method: &str,
        path: &str,
        query: &[(String, String)],
        body: Option<&Value>,
    ) -> Result<(), ContractFailure> {
        let method_lc = method.to_ascii_lowercase();
        let Some((template, path_params)) = self.match_path(path) else {
            return Err(ContractFailure::single(format!(
                "unknown OpenAPI path: {method} {path}"
            )));
        };
        let path_item = &self.root["paths"][template];
        let Some(op) = path_item.get(&method_lc) else {
            return Err(ContractFailure::single(format!(
                "method {method} is not documented for {template}"
            )));
        };

        let mut errors = Vec::new();
        let mut param_specs: Vec<&Value> = Vec::new();
        for holder in [path_item, op] {
            if let Some(list) = holder.get("parameters").and_then(Value::as_array) {
                for item in list {
                    match self.resolve_maybe_ref(item) {
                        Ok(resolved) => param_specs.push(resolved),
                        Err(e) => errors.push(e.to_string()),
                    }
                }
            }
        }

        // Validate path and query parameters.
        let mut known_query_params = HashSet::new();
        for param in &param_specs {
            let loc = param.get("in").and_then(Value::as_str).unwrap_or("");
            let name = param.get("name").and_then(Value::as_str).unwrap_or("");
            let required = param
                .get("required")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let schema = param.get("schema");
            match loc {
                "path" => {
                    let actual = path_params.iter().find(|(k, _)| k == name).map(|(_, v)| v);
                    match actual {
                        Some(raw) => {
                            if let Some(schema) = schema {
                                let coerced = coerce_param_value(self, schema, &[raw.as_str()]);
                                self.validate_node(
                                    schema,
                                    &coerced,
                                    &format!("path.{name}"),
                                    &mut errors,
                                    0,
                                );
                            }
                        }
                        None if required => errors.push(format!("missing path parameter `{name}`")),
                        None => {}
                    }
                }
                "query" => {
                    known_query_params.insert(name);
                    let values: Vec<&str> = query
                        .iter()
                        .filter(|(k, _)| k == name)
                        .map(|(_, v)| v.as_str())
                        .collect();
                    if values.is_empty() {
                        if required {
                            errors.push(format!("missing required query parameter `{name}`"));
                        }
                    } else if let Some(schema) = schema {
                        let coerced = coerce_param_value(self, schema, &values);
                        self.validate_node(
                            schema,
                            &coerced,
                            &format!("query.{name}"),
                            &mut errors,
                            0,
                        );
                    }
                }
                _ => {}
            }
        }
        for (qname, _) in query {
            if !known_query_params.contains(qname.as_str()) {
                errors.push(format!(
                    "undocumented query parameter `{qname}` for {method} {template}"
                ));
            }
        }

        // Validate request body.
        if let Some(raw_rb) = op.get("requestBody") {
            let rb = match self.resolve_maybe_ref(raw_rb) {
                Ok(v) => v,
                Err(e) => {
                    errors.push(e.to_string());
                    return Err(ContractFailure { violations: errors });
                }
            };
            let required = rb.get("required").and_then(Value::as_bool).unwrap_or(false);
            let schema = rb
                .get("content")
                .and_then(|c| c.get("application/json"))
                .and_then(|m| m.get("schema"));
            match (body, schema) {
                (Some(val), Some(schema)) => {
                    self.validate_node(schema, val, "$", &mut errors, 0);
                }
                (None, _) if required => {
                    errors.push(format!(
                        "missing required request body for {method} {template}"
                    ));
                }
                _ => {}
            }
        } else if let Some(val) = body
            && !val.is_null()
        {
            errors.push(format!(
                "unexpected request body on {method} {template} (operation defines no requestBody)"
            ));
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(ContractFailure { violations: errors })
        }
    }

    /// Validate an outgoing HTTP response against the operation's status code and media-type schema.
    pub(crate) fn validate_response(
        &self,
        method: &str,
        path: &str,
        status: u16,
        content_type: Option<&str>,
        body: Option<&Value>,
    ) -> Result<(), ContractFailure> {
        let method_lc = method.to_ascii_lowercase();
        let Some((template, _)) = self.match_path(path) else {
            return Err(ContractFailure::single(format!(
                "unknown OpenAPI path: {method} {path}"
            )));
        };
        let path_item = &self.root["paths"][template];
        let Some(op) = path_item.get(&method_lc) else {
            return Err(ContractFailure::single(format!(
                "method {method} is not documented for {template}"
            )));
        };
        let responses = match op.get("responses").and_then(Value::as_object) {
            Some(r) => r,
            None => {
                return Err(ContractFailure::single(format!(
                    "operation {method} {template} has no `responses`"
                )));
            }
        };
        let status_key = status.to_string();
        let raw_resp = responses
            .get(&status_key)
            .or_else(|| responses.get("default"));
        let Some(raw_resp) = raw_resp else {
            return Err(ContractFailure::single(format!(
                "status {status} is not documented for {method} {template}"
            )));
        };
        let resp = match self.resolve_maybe_ref(raw_resp) {
            Ok(v) => v,
            Err(e) => return Err(ContractFailure::single(e.to_string())),
        };

        let mut errors = Vec::new();
        let content = resp.get("content").and_then(Value::as_object);
        let Some(content) = content else {
            // 204 No Content (or any response without a body schema) must carry no JSON payload.
            if let Some(val) = body
                && !val.is_null()
            {
                errors.push(format!(
                    "response {status} for {method} {template} defines no body, got {val}"
                ));
            }
            return if errors.is_empty() {
                Ok(())
            } else {
                Err(ContractFailure { violations: errors })
            };
        };

        let media_key = content_type
            .and_then(|ct| ct.split(';').next())
            .map(str::trim)
            .filter(|ct| content.contains_key(*ct))
            .or_else(|| {
                if status >= 400 && content.contains_key("application/problem+json") {
                    Some("application/problem+json")
                } else if content.contains_key("application/json") {
                    Some("application/json")
                } else {
                    content.keys().next().map(String::as_str)
                }
            });
        let Some(media_key) = media_key else {
            return Err(ContractFailure::single(format!(
                "response {status} for {method} {template} has empty content map"
            )));
        };

        if let Some(ct) = content_type {
            let bare = ct.split(';').next().unwrap_or(ct).trim();
            if !content.contains_key(bare) {
                errors.push(format!(
                    "response {status} for {method} {template} sent content-type {bare:?}, expected one of {:?}",
                    content.keys().collect::<Vec<_>>()
                ));
            }
        }

        let Some(schema) = content.get(media_key).and_then(|m| m.get("schema")) else {
            return if errors.is_empty() {
                Ok(())
            } else {
                Err(ContractFailure { violations: errors })
            };
        };
        let Some(val) = body else {
            errors.push(format!(
                "response {status} for {method} {template} missing JSON body for {media_key}"
            ));
            return Err(ContractFailure { violations: errors });
        };

        self.validate_node(schema, val, "$", &mut errors, 0);
        if status >= 400
            && let Some(reported) = val.get("status").and_then(Value::as_u64)
            && reported != u64::from(status)
        {
            errors.push(format!(
                "RFC 9457 problem document `status` ({reported}) disagrees with HTTP status ({status})"
            ));
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(ContractFailure { violations: errors })
        }
    }

    /// Recursive JSON Schema 2020-12 validator returning the set of evaluated object properties at this node.
    fn validate_node(
        &self,
        schema: &Value,
        value: &Value,
        path: &str,
        errors: &mut Vec<String>,
        depth: usize,
    ) -> Evaluated {
        if depth > 64 {
            errors.push(format!("{path}: schema recursion limit exceeded"));
            return Evaluated::default();
        }
        if let Some(flag) = schema.as_bool() {
            if !flag {
                errors.push(format!("{path}: value disallowed by false schema"));
            }
            return Evaluated {
                all_props: flag,
                props: HashSet::new(),
            };
        }
        let Some(obj) = schema.as_object() else {
            return Evaluated::default();
        };

        let mut evaluated = Evaluated::default();

        // 1. `$ref` (in Draft 2020-12, siblings alongside `$ref` also apply and share annotations).
        if let Some(pointer) = obj.get("$ref").and_then(Value::as_str) {
            match self.resolve_ref(pointer) {
                Ok(target) => {
                    let sub_eval = self.validate_node(target, value, path, errors, depth + 1);
                    evaluated.merge(sub_eval);
                }
                Err(e) => errors.push(format!("{path}: {e}")),
            }
        }

        // 2. `type`
        if let Some(ty) = obj.get("type")
            && !matches_type(value, ty)
        {
            errors.push(format!(
                "{path}: expected type {ty}, got {}",
                json_type_name(value)
            ));
            // Type mismatch makes type-specific object/array/string/number checks noisy; still check
            // combinators below if any.
        }

        // 3. `const` and `enum`
        if let Some(expected) = obj.get("const")
            && value != expected
        {
            errors.push(format!("{path}: expected const {expected}, got {value}"));
        }
        if let Some(variants) = obj.get("enum").and_then(Value::as_array)
            && !variants.iter().any(|v| v == value)
        {
            errors.push(format!("{path}: value {value} is not in enum {variants:?}"));
        }

        // 4. Combinators: `allOf`, `anyOf`, `oneOf`, `not`, `if`/`then`/`else`.
        if let Some(subs) = obj.get("allOf").and_then(Value::as_array) {
            for sub in subs {
                let sub_eval = self.validate_node(sub, value, path, errors, depth + 1);
                evaluated.merge(sub_eval);
            }
        }
        if let Some(subs) = obj.get("anyOf").and_then(Value::as_array) {
            let mut matched = false;
            let mut sub_errors = Vec::new();
            for sub in subs {
                let mut trial_errors = Vec::new();
                let sub_eval = self.validate_node(sub, value, path, &mut trial_errors, depth + 1);
                if trial_errors.is_empty() {
                    matched = true;
                    evaluated.merge(sub_eval);
                } else {
                    sub_errors.push(trial_errors.join("; "));
                }
            }
            if !matched {
                errors.push(format!(
                    "{path}: value did not match any `anyOf` branch ({})",
                    sub_errors.join(" | ")
                ));
            }
        }
        if let Some(subs) = obj.get("oneOf").and_then(Value::as_array) {
            let mut match_count = 0usize;
            for sub in subs {
                let mut trial_errors = Vec::new();
                let sub_eval = self.validate_node(sub, value, path, &mut trial_errors, depth + 1);
                if trial_errors.is_empty() {
                    match_count += 1;
                    evaluated.merge(sub_eval);
                }
            }
            if match_count != 1 {
                errors.push(format!(
                    "{path}: expected exactly 1 `oneOf` match, got {match_count}"
                ));
            }
        }
        if let Some(not_schema) = obj.get("not") {
            let mut trial_errors = Vec::new();
            let _ = self.validate_node(not_schema, value, path, &mut trial_errors, depth + 1);
            if trial_errors.is_empty() {
                errors.push(format!("{path}: value unexpectedly matched `not` schema"));
            }
        }
        if let Some(if_schema) = obj.get("if") {
            let mut trial_errors = Vec::new();
            let if_eval = self.validate_node(if_schema, value, path, &mut trial_errors, depth + 1);
            if trial_errors.is_empty() {
                evaluated.merge(if_eval);
                if let Some(then_schema) = obj.get("then") {
                    let then_eval = self.validate_node(then_schema, value, path, errors, depth + 1);
                    evaluated.merge(then_eval);
                }
            } else if let Some(else_schema) = obj.get("else") {
                let else_eval = self.validate_node(else_schema, value, path, errors, depth + 1);
                evaluated.merge(else_eval);
            }
        }

        // 5. String constraints
        if let Some(s) = value.as_str() {
            let char_len = s.chars().count();
            if let Some(min) = obj.get("minLength").and_then(Value::as_u64)
                && (char_len as u64) < min
            {
                errors.push(format!(
                    "{path}: string length {char_len} < minLength {min}"
                ));
            }
            if let Some(max) = obj.get("maxLength").and_then(Value::as_u64)
                && (char_len as u64) > max
            {
                errors.push(format!(
                    "{path}: string length {char_len} > maxLength {max}"
                ));
            }
            if let Some(pat) = obj.get("pattern").and_then(Value::as_str) {
                self.match_regex(pat, s, path, errors);
            }
            if obj.get("format").and_then(Value::as_str) == Some("date-time")
                && !is_valid_rfc3339_datetime(s)
            {
                errors.push(format!(
                    "{path}: string {s:?} is not a valid RFC 3339 date-time"
                ));
            }
        }

        // 6. Number constraints
        if let Some(num) = value.as_f64() {
            if let Some(min) = obj.get("minimum").and_then(Value::as_f64)
                && num < min
            {
                errors.push(format!("{path}: {num} < minimum {min}"));
            }
            if let Some(max) = obj.get("maximum").and_then(Value::as_f64)
                && num > max
            {
                errors.push(format!("{path}: {num} > maximum {max}"));
            }
            if let Some(ex_min) = obj.get("exclusiveMinimum").and_then(Value::as_f64)
                && num <= ex_min
            {
                errors.push(format!("{path}: {num} <= exclusiveMinimum {ex_min}"));
            }
            if let Some(ex_max) = obj.get("exclusiveMaximum").and_then(Value::as_f64)
                && num >= ex_max
            {
                errors.push(format!("{path}: {num} >= exclusiveMaximum {ex_max}"));
            }
            if let Some(mult) = obj.get("multipleOf").and_then(Value::as_f64)
                && mult > 0.0
            {
                let rem = (num / mult).fract().abs();
                if rem > 1e-9 && (1.0 - rem).abs() > 1e-9 {
                    errors.push(format!("{path}: {num} is not a multiple of {mult}"));
                }
            }
        }

        // 7. Array constraints
        if let Some(arr) = value.as_array() {
            if let Some(min) = obj.get("minItems").and_then(Value::as_u64)
                && (arr.len() as u64) < min
            {
                errors.push(format!("{path}: array len {} < minItems {min}", arr.len()));
            }
            if let Some(max) = obj.get("maxItems").and_then(Value::as_u64)
                && (arr.len() as u64) > max
            {
                errors.push(format!("{path}: array len {} > maxItems {max}", arr.len()));
            }
            if obj.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
                for i in 0..arr.len() {
                    if arr[i + 1..].iter().any(|other| other == &arr[i]) {
                        errors.push(format!("{path}: duplicate item at index {i}"));
                        break;
                    }
                }
            }
            if let Some(item_schema) = obj.get("items") {
                for (idx, item) in arr.iter().enumerate() {
                    self.validate_node(
                        item_schema,
                        item,
                        &format!("{path}[{idx}]"),
                        errors,
                        depth + 1,
                    );
                }
            }
        }

        // 8. Object constraints
        if let Some(map) = value.as_object() {
            if let Some(min) = obj.get("minProperties").and_then(Value::as_u64)
                && (map.len() as u64) < min
            {
                errors.push(format!(
                    "{path}: object has {} properties < minProperties {min}",
                    map.len()
                ));
            }
            if let Some(max) = obj.get("maxProperties").and_then(Value::as_u64)
                && (map.len() as u64) > max
            {
                errors.push(format!(
                    "{path}: object has {} properties > maxProperties {max}",
                    map.len()
                ));
            }
            if let Some(reqs) = obj.get("required").and_then(Value::as_array) {
                for req in reqs.iter().filter_map(Value::as_str) {
                    if !map.contains_key(req) {
                        errors.push(format!("{path}: missing required property `{req}`"));
                    }
                }
            }

            let mut local_matched = HashSet::new();
            if let Some(props) = obj.get("properties").and_then(Value::as_object) {
                for (prop_name, prop_schema) in props {
                    if let Some(prop_val) = map.get(prop_name) {
                        local_matched.insert(prop_name.clone());
                        evaluated.props.insert(prop_name.clone());
                        self.validate_node(
                            prop_schema,
                            prop_val,
                            &format!("{path}.{prop_name}"),
                            errors,
                            depth + 1,
                        );
                    }
                }
            }
            if let Some(pat_props) = obj.get("patternProperties").and_then(Value::as_object) {
                for (pat, pat_schema) in pat_props {
                    let fallback;
                    let compiled = match self.compiled_regexes.get(pat.as_str()) {
                        Some(c) => c,
                        None => {
                            fallback = CompiledRegex::compile(pat);
                            &fallback
                        }
                    };
                    match compiled {
                        CompiledRegex::Valid(re) => {
                            for (key, val) in map {
                                if re.is_match(key) {
                                    local_matched.insert(key.clone());
                                    evaluated.props.insert(key.clone());
                                    self.validate_node(
                                        pat_schema,
                                        val,
                                        &format!("{path}.{key}"),
                                        errors,
                                        depth + 1,
                                    );
                                }
                            }
                        }
                        CompiledRegex::Invalid(e) => {
                            errors.push(format!("{path}: invalid patternProperty {pat:?}: {e}"))
                        }
                    }
                }
            }
            if let Some(addl) = obj.get("additionalProperties") {
                match addl {
                    Value::Bool(false) => {
                        for key in map.keys() {
                            if !local_matched.contains(key) {
                                errors.push(format!(
                                    "{path}: additional property `{key}` is not allowed"
                                ));
                            }
                        }
                    }
                    Value::Bool(true) => {
                        evaluated.all_props = true;
                    }
                    sub_schema => {
                        evaluated.all_props = true;
                        for (key, val) in map {
                            if !local_matched.contains(key) {
                                self.validate_node(
                                    sub_schema,
                                    val,
                                    &format!("{path}.{key}"),
                                    errors,
                                    depth + 1,
                                );
                            }
                        }
                    }
                }
            }
            // `unevaluatedProperties` runs AFTER every sibling applicator (`$ref`, `allOf`, `anyOf`,
            // `oneOf`, `if`/`then`/`else`, `properties`, `patternProperties`, `additionalProperties`).
            if let Some(uneval) = obj.get("unevaluatedProperties")
                && !evaluated.all_props
            {
                match uneval {
                    Value::Bool(false) => {
                        for key in map.keys() {
                            if !evaluated.props.contains(key) {
                                errors.push(format!(
                                    "{path}: unknown/unevaluated property `{key}` is not allowed"
                                ));
                            }
                        }
                    }
                    Value::Bool(true) => {
                        evaluated.all_props = true;
                    }
                    sub_schema => {
                        for (key, val) in map {
                            if !evaluated.props.contains(key) {
                                self.validate_node(
                                    sub_schema,
                                    val,
                                    &format!("{path}.{key}"),
                                    errors,
                                    depth + 1,
                                );
                            }
                        }
                        evaluated.all_props = true;
                    }
                }
            }
        }

        evaluated
    }
}

#[derive(Default)]
struct Evaluated {
    all_props: bool,
    props: HashSet<String>,
}

/// Pre-compile every JSON Schema `pattern` and `patternProperties` regex found in `node` once at spec load.
fn collect_compiled_regexes(node: &Value, out: &mut HashMap<String, CompiledRegex>) {
    match node {
        Value::Object(map) => {
            if let Some(pat) = map.get("pattern").and_then(Value::as_str)
                && !out.contains_key(pat)
            {
                out.insert(pat.to_string(), CompiledRegex::compile(pat));
            }
            if let Some(pat_props) = map.get("patternProperties").and_then(Value::as_object) {
                for pat in pat_props.keys() {
                    if !out.contains_key(pat.as_str()) {
                        out.insert(pat.clone(), CompiledRegex::compile(pat));
                    }
                }
            }
            for val in map.values() {
                collect_compiled_regexes(val, out);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_compiled_regexes(item, out);
            }
        }
        _ => {}
    }
}

impl Evaluated {
    fn merge(&mut self, other: Evaluated) {
        self.all_props |= other.all_props;
        self.props.extend(other.props);
    }
}

fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if is_json_integer(n) => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn is_json_integer(n: &serde_json::Number) -> bool {
    n.is_i64()
        || n.is_u64()
        || n.as_f64()
            .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
}

fn matches_single_type(v: &Value, expected: &str) -> bool {
    match expected {
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        "integer" => v.as_number().is_some_and(is_json_integer),
        "number" => v.is_number(),
        "string" => v.is_string(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        _ => true,
    }
}

fn matches_type(v: &Value, ty: &Value) -> bool {
    match ty {
        Value::String(s) => matches_single_type(v, s),
        Value::Array(list) => list
            .iter()
            .filter_map(Value::as_str)
            .any(|s| matches_single_type(v, s)),
        _ => true,
    }
}

/// Coerce raw string query/path parameter values into JSON values matching the parameter's declared schema type.
fn coerce_param_value(spec: &OpenApiSpec, schema: &Value, values: &[&str]) -> Value {
    let resolved = spec.resolve_maybe_ref(schema).unwrap_or(schema);
    let ty = resolved.get("type").and_then(Value::as_str);
    match ty {
        Some("array") => {
            let item_schema = resolved.get("items").unwrap_or(&Value::Null);
            let coerced: Vec<Value> = values
                .iter()
                .flat_map(|v| v.split(','))
                .map(|part| coerce_param_value(spec, item_schema, &[part]))
                .collect();
            Value::Array(coerced)
        }
        Some("integer") => {
            let raw = values[0];
            raw.parse::<i64>()
                .map(Value::from)
                .unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        Some("number") => {
            let raw = values[0];
            raw.parse::<f64>()
                .ok()
                .and_then(serde_json::Number::from_f64)
                .map(Value::Number)
                .unwrap_or_else(|| Value::String(raw.to_string()))
        }
        Some("boolean") => match values[0] {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            other => Value::String(other.to_string()),
        },
        _ => Value::String(values[0].to_string()),
    }
}

/// Minimal RFC 3339 `date-time` validation (`YYYY-MM-DDTHH:MM:SS[.frac](Z|+HH:MM|-HH:MM)`).
fn is_valid_rfc3339_datetime(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 20
        || b[4] != b'-'
        || b[7] != b'-'
        || !matches!(b[10], b'T' | b't')
        || b[13] != b':'
        || b[16] != b':'
    {
        return false;
    }
    let parse_u = |range: std::ops::Range<usize>| s.get(range)?.parse::<u32>().ok();
    let Some(year) = parse_u(0..4) else {
        return false;
    };
    let Some(month) = parse_u(5..7) else {
        return false;
    };
    let Some(day) = parse_u(8..10) else {
        return false;
    };
    let Some(hour) = parse_u(11..13) else {
        return false;
    };
    let Some(min) = parse_u(14..16) else {
        return false;
    };
    let Some(sec) = parse_u(17..19) else {
        return false;
    };
    if year == 0
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || min > 59
        || sec > 60
    {
        return false;
    }
    let mut rest = &s[19..];
    if let Some(after_dot) = rest.strip_prefix('.') {
        let digits = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            return false;
        }
        rest = &after_dot[digits..];
    }
    if rest == "Z" || rest == "z" {
        return true;
    }
    let rb = rest.as_bytes();
    rb.len() == 6
        && matches!(rb[0], b'+' | b'-')
        && rb[3] == b':'
        && rest[1..3].parse::<u32>().is_ok_and(|h| h <= 23)
        && rest[4..6].parse::<u32>().is_ok_and(|m| m <= 59)
}

/// Compare two OpenAPI documents across the eight operations `poot-orchestrator` uses and every schema
/// reachable from them, ignoring prose-only fields (`description`, `examples`, `summary`, `x-enum-varnames`).
pub(crate) fn diff_openapi_specs(baseline: &OpenApiSpec, live: &OpenApiSpec) -> Vec<String> {
    let mut diffs = Vec::new();
    let mut base_refs = BTreeSet::new();
    let mut live_refs = BTreeSet::new();

    for &(method, path) in USED_OPERATIONS {
        let b_op = extract_operation(&baseline.root, method, path);
        let l_op = extract_operation(&live.root, method, path);
        match (b_op, l_op) {
            (None, None) => {}
            (Some(_), None) => diffs.push(format!(
                "operation {} {path} was removed from live OpenAPI",
                method.to_ascii_uppercase()
            )),
            (None, Some(_)) => diffs.push(format!(
                "operation {} {path} was added in live OpenAPI",
                method.to_ascii_uppercase()
            )),
            (Some(b), Some(l)) => {
                collect_refs(&baseline.root, &b, &mut base_refs);
                collect_refs(&live.root, &l, &mut live_refs);
                let b_norm = strip_docs(&b);
                let l_norm = strip_docs(&l);
                diff_values(
                    &format!("{} {path}", method.to_ascii_uppercase()),
                    &b_norm,
                    &l_norm,
                    &mut diffs,
                );
            }
        }
    }

    let all_refs: BTreeSet<String> = base_refs.union(&live_refs).cloned().collect();
    for pointer in all_refs {
        match (baseline.resolve_ref(&pointer), live.resolve_ref(&pointer)) {
            (Ok(b), Ok(l)) => {
                let b_norm = strip_docs(b);
                let l_norm = strip_docs(l);
                diff_values(&pointer, &b_norm, &l_norm, &mut diffs);
            }
            (Ok(_), Err(_)) => {
                diffs.push(format!("schema {pointer} was removed from live OpenAPI"))
            }
            (Err(_), Ok(_)) => diffs.push(format!("schema {pointer} was added in live OpenAPI")),
            (Err(_), Err(_)) => {}
        }
    }

    diffs
}

fn extract_operation(root: &Value, method: &str, path: &str) -> Option<Value> {
    let path_item = root.get("paths")?.get(path)?;
    let op = path_item.get(method)?.clone();
    let mut out = serde_json::Map::new();
    if let Some(params) = path_item.get("parameters") {
        out.insert("path_parameters".to_string(), params.clone());
    }
    out.insert("operation".to_string(), op);
    Some(Value::Object(out))
}

fn collect_refs(root: &Value, node: &Value, seen: &mut BTreeSet<String>) {
    match node {
        Value::Object(map) => {
            if let Some(pointer) = map.get("$ref").and_then(Value::as_str)
                && seen.insert(pointer.to_string())
                && let Some(rest) = pointer.strip_prefix("#/")
            {
                let mut cur = root;
                let mut ok = true;
                for raw in rest.split('/') {
                    let part = raw.replace("~1", "/").replace("~0", "~");
                    if let Some(next) = cur.get(&part) {
                        cur = next;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    collect_refs(root, cur, seen);
                }
            }
            for val in map.values() {
                collect_refs(root, val, seen);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                collect_refs(root, item, seen);
            }
        }
        _ => {}
    }
}

fn strip_docs(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, val) in map {
                if matches!(
                    k.as_str(),
                    "description"
                        | "examples"
                        | "example"
                        | "summary"
                        | "x-enum-varnames"
                        | "tags"
                        | "operationId"
                ) {
                    continue;
                }
                out.insert(k.clone(), strip_docs(val));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(strip_docs).collect()),
        other => other.clone(),
    }
}

fn diff_values(prefix: &str, base: &Value, live: &Value, diffs: &mut Vec<String>) {
    if base == live {
        return;
    }
    match (base, live) {
        (Value::Object(b), Value::Object(l)) => {
            let mut keys: BTreeMap<&str, ()> = BTreeMap::new();
            for k in b.keys() {
                keys.insert(k.as_str(), ());
            }
            for k in l.keys() {
                keys.insert(k.as_str(), ());
            }
            for key in keys.keys() {
                let child = format!("{prefix}.{key}");
                match (b.get(*key), l.get(*key)) {
                    (Some(bv), Some(lv)) => diff_values(&child, bv, lv, diffs),
                    (Some(bv), None) => diffs.push(format!("{child}: removed (was {bv})")),
                    (None, Some(lv)) => diffs.push(format!("{child}: added ({lv})")),
                    (None, None) => {}
                }
            }
        }
        _ => diffs.push(format!("{prefix}: changed from {base} to {live}")),
    }
}

/// CLI handler for `poot-orchestrator dev openapi-drift`.
///
/// Read-only: fetches `url` (or reads `--file` when given), compares the 8 operations and reachable schemas
/// against the committed snapshot, prints the report, and exits non-zero when structural drift is found.
pub(crate) fn cmd_openapi_drift(url: &str, file: Option<&Path>) -> Result<(), OpenApiError> {
    let baseline = OpenApiSpec::bundled();
    let live_text = match file {
        Some(path) => std::fs::read_to_string(path).map_err(|source| OpenApiError::ReadFile {
            path: path.to_path_buf(),
            source,
        })?,
        None => {
            let client = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(30))
                .build()
                .map_err(OpenApiError::BuildClient)?;
            let resp = client
                .get(url)
                .send()
                .map_err(|source| OpenApiError::Fetch {
                    url: url.to_string(),
                    source,
                })?;
            let status = resp.status();
            let text = resp.text().map_err(|source| OpenApiError::ReadBody {
                url: url.to_string(),
                source,
            })?;
            if !status.is_success() {
                return Err(OpenApiError::HttpStatus {
                    url: url.to_string(),
                    status: status.as_u16(),
                    body: text,
                });
            }
            text
        }
    };
    let live = OpenApiSpec::from_json(&live_text)?;
    let diffs = diff_openapi_specs(baseline, &live);
    println!(
        "snapshot: date={OPENAPI_SNAPSHOT_DATE} sha256={}",
        baseline.sha256()
    );
    println!("live:     sha256={}", live.sha256());
    if diffs.is_empty() {
        println!(
            "no structural drift across the {} used RunPod v2 operations",
            USED_OPERATIONS.len()
        );
        Ok(())
    } else {
        println!("DRIFT DETECTED ({} difference(s)):", diffs.len());
        for diff in &diffs {
            println!("  - {diff}");
        }
        Err(OpenApiError::DriftDetected { count: diffs.len() })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use super::*;
    use crate::db::Db;
    use crate::runpod::{CloudType, CreateSpec, create_pod_body};

    #[test]
    fn committed_openapi_snapshot_matches_pinned_sha256_and_covers_used_operations() {
        assert_eq!(
            sha256_hex(OPENAPI_SNAPSHOT_JSON.as_bytes()),
            OPENAPI_SNAPSHOT_SHA256,
            "committed fixture sha256 must match pinned OPENAPI_SNAPSHOT_SHA256"
        );
        let spec = OpenApiSpec::bundled();
        for &(method, path) in USED_OPERATIONS {
            assert!(
                extract_operation(&spec.root, method, path).is_some(),
                "snapshot must define {method} {path}"
            );
        }
    }

    /// SC-010: the real `create_pod_body` validates against `CreatePodRequest`, whereas an unknown field
    /// (`minDownloadMbps` from design revision 1) is rejected because `CreatePodRequest` declares
    /// `unevaluatedProperties: false`.
    #[test]
    fn sc010_create_request_accepts_client_body_and_rejects_unknown_field() {
        let spec = OpenApiSpec::bundled();
        let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
        let mut env = HashMap::new();
        env.insert("PUBLIC_KEY".to_string(), "ssh-ed25519 AAAA".to_string());
        let create = CreateSpec {
            owner: &owner,
            run_id: "run-1",
            class: "NVIDIA GeForce RTX 3090",
            image: "ghcr.io/kikijiki/poot-bench:latest",
            gpu_type_id: "NVIDIA GeForce RTX 3090",
            cloud_type: CloudType::Community,
            gpu_count: 1,
            container_disk_gb: 120,
            ports: &["22/tcp"],
            env: &env,
            network_volume_id: None,
            data_center_ids: &[],
            min_cuda_version: None,
        };
        let mut body = create_pod_body(&create, &owner.intent_name(1));
        spec.validate_request("POST", "/v2/pods", &[], Some(&body))
            .expect("real RunPod create_pod_body must conform to OpenAPI CreatePodRequest");

        body["minDownloadMbps"] = json!(1000);
        let errs = spec
            .validate_request("POST", "/v2/pods", &[], Some(&body))
            .expect_err("unknown field minDownloadMbps must fail unevaluatedProperties: false");
        assert!(
            errs.violations
                .iter()
                .any(|e| e.contains("minDownloadMbps")),
            "expected error naming minDownloadMbps, got {errs:?}"
        );
    }

    /// Finding 5 (rv1679): `gpu.minCudaVersion` validates against the committed OpenAPI `^\d+\.\d+$` pattern
    /// (`"12.8"` passes, patch string `"12.8.1"` fails), and `MockV2Server` filters placement on it.
    #[test]
    fn finding5_create_request_min_cuda_version_openapi_and_mock_filter() {
        let spec = OpenApiSpec::bundled();
        let owner = Db::open(":memory:").unwrap().pod_owner_prefix().unwrap();
        let mut env = HashMap::new();
        env.insert("PUBLIC_KEY".to_string(), "ssh-ed25519 AAAA".to_string());
        let create = CreateSpec {
            owner: &owner,
            run_id: "run-cuda",
            class: "NVIDIA GeForce RTX 3090",
            image: "ghcr.io/kikijiki/poot-bench:latest",
            gpu_type_id: "NVIDIA GeForce RTX 3090",
            cloud_type: CloudType::Community,
            gpu_count: 1,
            container_disk_gb: 60,
            ports: &["22/tcp"],
            env: &env,
            network_volume_id: None,
            data_center_ids: &[],
            min_cuda_version: Some("12.8"),
        };
        let mut body = create_pod_body(&create, &owner.intent_name(1));
        assert_eq!(body["gpu"]["minCudaVersion"], json!("12.8"));
        spec.validate_request("POST", "/v2/pods", &[], Some(&body))
            .expect("gpu.minCudaVersion='12.8' must conform to OpenAPI CreatePodRequest");

        body["gpu"]["minCudaVersion"] = json!("12.8.1");
        let errs = spec
            .validate_request("POST", "/v2/pods", &[], Some(&body))
            .expect_err("patch string '12.8.1' must fail OpenAPI ^\\d+\\.\\d+$ regex");
        assert!(
            errs.violations.iter().any(|e| e.contains("minCudaVersion")),
            "expected error naming minCudaVersion, got {errs:?}"
        );

        use crate::clock::Clock as _;
        // MockV2Server placement filtering on `gpu.minCudaVersion`.
        let world = std::sync::Arc::new(crate::sim::world::SimWorld::new(505, 10.0));
        // Set RTX 3090 catalog CUDA to 12.6 so minCudaVersion 13.0 is rejected (400) while 12.6 succeeds.
        for g in &mut world.state().catalog {
            g.cuda_version = "12.6".to_string();
        }
        let sim_env = crate::sim::mock_v2::SimEnv::start(std::sync::Arc::clone(&world)).unwrap();
        let db = Db::open(":memory:").unwrap();
        let rp = sim_env.client().unwrap();
        let guard = crate::runpod::SpendGuard::new(
            rp,
            &db,
            crate::runpod::SpendPolicy {
                budget_usd: 5.0,
                max_burn_usd_per_hour: 2.0,
                max_pod_age: std::time::Duration::from_secs(3600),
            },
            crate::runpod::SpendLimits::STANDARD,
            || world.clock().now().as_secs(),
        );
        let too_high = CreateSpec {
            min_cuda_version: Some("13.0"),
            ..create
        };
        assert!(
            crate::workflow::PodCreate::create_pod(&guard, &too_high).is_err(),
            "offer CUDA 12.6 must be rejected when gpu.minCudaVersion=13.0"
        );
        let ok_spec = CreateSpec {
            min_cuda_version: Some("12.6"),
            ..create
        };
        let pod = crate::workflow::PodCreate::create_pod(&guard, &ok_spec)
            .expect("offer CUDA 12.6 must satisfy gpu.minCudaVersion=12.6");
        assert_eq!(pod.reported_cuda().as_deref(), Some("12.6"));
    }

    /// SC-010: a mock response missing a required field (e.g. `cost` or `createdAt` on `Pod`, or `billingMode`
    /// on `Balance`) fails validation against the committed OpenAPI snapshot.
    #[test]
    fn sc010_response_missing_required_field_fails_validation() {
        let spec = OpenApiSpec::bundled();
        let incomplete_pod = json!({
            "id": "pod-1",
            "name": "poot-orch-abc-i1",
            "status": "RUNNING"
        });
        let errs = spec
            .validate_response(
                "GET",
                "/v2/pods/pod-1",
                200,
                Some("application/json"),
                Some(&incomplete_pod),
            )
            .expect_err("pod missing required fields must fail response validation");
        assert!(
            errs.violations
                .iter()
                .any(|e| e.contains("missing required property `cost`")),
            "expected missing `cost`, got {errs:?}"
        );

        let incomplete_balance = json!({ "balanceAmount": 10.0 });
        let errs = spec
            .validate_response(
                "GET",
                "/v2/billing/balance",
                200,
                Some("application/json"),
                Some(&incomplete_balance),
            )
            .expect_err("balance missing billingMode must fail response validation");
        assert!(
            errs.violations
                .iter()
                .any(|e| e.contains("missing required property `billingMode`")),
            "expected missing `billingMode`, got {errs:?}"
        );
    }

    #[test]
    fn openapi_drift_reports_no_diff_on_identical_and_detects_structural_changes() {
        let base = OpenApiSpec::bundled();
        assert!(
            diff_openapi_specs(base, base).is_empty(),
            "identical spec must report zero drift"
        );

        // Prose-only edit is ignored.
        let mut prose_only = base.root.clone();
        prose_only["components"]["schemas"]["Balance"]["description"] = json!("edited prose");
        let prose_spec = OpenApiSpec::from_json(&prose_only.to_string()).unwrap();
        assert!(
            diff_openapi_specs(base, &prose_spec).is_empty(),
            "prose-only description change must not report structural drift"
        );

        // Structural edit: add a required field on Balance and remove /v2/billing/pods.
        let mut drifted = base.root.clone();
        drifted["components"]["schemas"]["Balance"]["required"]
            .as_array_mut()
            .unwrap()
            .push(json!("currency"));
        drifted["paths"]
            .as_object_mut()
            .unwrap()
            .remove("/v2/billing/pods");
        let drifted_spec = OpenApiSpec::from_json(&drifted.to_string()).unwrap();
        let diffs = diff_openapi_specs(base, &drifted_spec);
        assert!(
            diffs.iter().any(|d| d.contains("/v2/billing/pods")),
            "expected removed path in diffs, got {diffs:?}"
        );
        assert!(
            diffs
                .iter()
                .any(|d| d.contains("Balance") && d.contains("currency")),
            "expected Balance.required drift in diffs, got {diffs:?}"
        );
    }
}
