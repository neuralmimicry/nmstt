//! API authentication (ExecPlan estate-mcp-agentic-interfaces, gap G7).
//!
//! nmstt transcribes and synthesises for anyone who can reach it. On a
//! loopback bind that is only the local host; on any other bind it needs a
//! token:
//!
//! - With `NMSTT_API_TOKEN` set, every route except `/health` needs
//!   `X-STT-Token: <token>` (the scheme in `openapi_stt.yaml`) or
//!   `Authorization: Bearer <token>`, compared in constant time.
//! - Without a token, nmstt refuses to start on a non-loopback bind unless
//!   `NMSTT_INSECURE_ALLOW_UNAUTHENTICATED=1` is set, for local development
//!   only. A loopback bind stays open, as before.
//! - `NMSTT_AUTH_MODE=warn` lets requests without a valid token through and
//!   logs them. It is the rollout phase while clients are given the token;
//!   the default, `enforce`, answers them with 401.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Serialize;
use tracing::warn;

/// Shortest token nmstt accepts, so a placeholder cannot pass for a secret.
pub const MIN_TOKEN_LEN: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Enforcement {
    Enforce,
    Warn,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthPolicy {
    /// No token: a loopback bind.
    OpenLoopback,
    /// No token on a non-loopback bind, allowed by the insecure override.
    OpenInsecure,
    Token {
        token: String,
        enforcement: Enforcement,
    },
}

impl AuthPolicy {
    pub fn describe(&self) -> &'static str {
        match self {
            AuthPolicy::OpenLoopback => "auth off: loopback bind, no NMSTT_API_TOKEN",
            AuthPolicy::OpenInsecure => {
                "auth OFF on a non-loopback bind (NMSTT_INSECURE_ALLOW_UNAUTHENTICATED); local development only"
            }
            AuthPolicy::Token {
                enforcement: Enforcement::Enforce,
                ..
            } => "auth on: X-STT-Token or Authorization: Bearer required (except /health)",
            AuthPolicy::Token {
                enforcement: Enforcement::Warn,
                ..
            } => "auth WARN-ONLY (NMSTT_AUTH_MODE=warn): requests without a valid token are logged, not refused",
        }
    }
}

/// Decides how nmstt authenticates, or why it must not start.
pub fn resolve_policy(
    bind: &SocketAddr,
    token: Option<&str>,
    mode: Option<&str>,
    insecure_allow_unauthenticated: bool,
) -> Result<AuthPolicy, String> {
    let enforcement = match mode.map(|m| m.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("enforce") => Enforcement::Enforce,
        Some("warn") => Enforcement::Warn,
        Some(other) => {
            return Err(format!(
                "NMSTT_AUTH_MODE must be 'enforce' or 'warn', got '{other}'"
            ))
        }
    };
    if let Some(token) = token.map(str::trim).filter(|t| !t.is_empty()) {
        if token.len() < MIN_TOKEN_LEN {
            return Err(format!(
                "NMSTT_API_TOKEN must be at least {MIN_TOKEN_LEN} characters"
            ));
        }
        return Ok(AuthPolicy::Token {
            token: token.to_string(),
            enforcement,
        });
    }
    if bind.ip().is_loopback() {
        return Ok(AuthPolicy::OpenLoopback);
    }
    if insecure_allow_unauthenticated {
        return Ok(AuthPolicy::OpenInsecure);
    }
    Err(format!(
        "refusing to listen on {bind} without NMSTT_API_TOKEN: set the token (clients send \
         X-STT-Token or Authorization: Bearer), bind to a loopback address, or set \
         NMSTT_INSECURE_ALLOW_UNAUTHENTICATED=1 for local development"
    ))
}

/// The token a request presents: `X-STT-Token`, else an `Authorization`
/// bearer.
pub fn presented_token(headers: &HeaderMap) -> Option<&str> {
    if let Some(value) = headers.get("x-stt-token").and_then(|v| v.to_str().ok()) {
        let value = value.trim();
        if !value.is_empty() {
            return Some(value);
        }
    }
    let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?.trim();
    let (scheme, rest) = value.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = rest.trim();
    (!token.is_empty()).then_some(token)
}

/// Compares without an early exit on the first differing byte; only the
/// longer length shows in the timing.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u64;
    for i in 0..a.len().max(b.len()) {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= u64::from(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

pub struct AuthState {
    policy: AuthPolicy,
    last_warn_second: AtomicU64,
    suppressed_warnings: AtomicU64,
}

impl AuthState {
    pub fn new(policy: AuthPolicy) -> Arc<Self> {
        Arc::new(Self {
            policy,
            last_warn_second: AtomicU64::new(0),
            suppressed_warnings: AtomicU64::new(0),
        })
    }

    /// One line per second at most, so warn mode cannot flood the journal.
    fn warn_unauthenticated(&self, path: &str, peer: Option<SocketAddr>, presented: bool) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let last = self.last_warn_second.load(Ordering::Relaxed);
        if now <= last
            || self
                .last_warn_second
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            self.suppressed_warnings.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let suppressed = self.suppressed_warnings.swap(0, Ordering::Relaxed);
        let peer = peer.map_or_else(|| "unknown".to_string(), |p| p.to_string());
        let reason = if presented { "an invalid" } else { "no" };
        warn!(
            "auth warn-only: {path} from {peer} with {reason} token was allowed \
             (NMSTT_AUTH_MODE=warn; {suppressed} similar requests not logged)"
        );
    }
}

#[derive(Serialize)]
struct Unauthorized {
    error: &'static str,
}

/// Axum middleware applying the policy to every route but `/health`, which
/// readiness probes call without credentials.
pub async fn require_token(
    State(auth): State<Arc<AuthState>>,
    request: Request,
    next: Next,
) -> Response {
    let AuthPolicy::Token { token, enforcement } = &auth.policy else {
        return next.run(request).await;
    };
    if request.uri().path() == "/health" {
        return next.run(request).await;
    }
    let presented = presented_token(request.headers());
    if presented.is_some_and(|p| constant_time_eq(p.as_bytes(), token.as_bytes())) {
        return next.run(request).await;
    }
    match enforcement {
        Enforcement::Enforce => (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer")],
            Json(Unauthorized {
                error: "unauthorized",
            }),
        )
            .into_response(),
        Enforcement::Warn => {
            let peer = request
                .extensions()
                .get::<ConnectInfo<SocketAddr>>()
                .map(|info| info.0);
            auth.warn_unauthenticated(request.uri().path(), peer, presented.is_some());
            next.run(request).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use axum::routing::{get, post};
    use axum::Router;
    use tower::ServiceExt;

    const TOKEN: &str = "0123456789abcdef-test-token";

    fn addr(raw: &str) -> SocketAddr {
        raw.parse().unwrap()
    }

    #[test]
    fn loopback_without_token_stays_open() {
        for bind in ["127.0.0.1:7079", "[::1]:7079"] {
            assert_eq!(
                resolve_policy(&addr(bind), None, None, false),
                Ok(AuthPolicy::OpenLoopback)
            );
        }
    }

    #[test]
    fn public_bind_without_token_refuses_to_start() {
        for bind in ["0.0.0.0:7079", "[::]:7079", "192.168.1.61:7079"] {
            let err = resolve_policy(&addr(bind), None, None, false).unwrap_err();
            assert!(err.contains("NMSTT_API_TOKEN"), "{err}");
            let blank = resolve_policy(&addr(bind), Some("   "), None, false);
            assert!(blank.is_err(), "a blank token is no token");
        }
    }

    #[test]
    fn insecure_override_opens_a_public_bind() {
        assert_eq!(
            resolve_policy(&addr("0.0.0.0:7079"), None, None, true),
            Ok(AuthPolicy::OpenInsecure)
        );
    }

    #[test]
    fn token_enables_auth_on_any_bind() {
        for bind in ["127.0.0.1:7079", "0.0.0.0:7079"] {
            assert_eq!(
                resolve_policy(&addr(bind), Some(TOKEN), None, false),
                Ok(AuthPolicy::Token {
                    token: TOKEN.to_string(),
                    enforcement: Enforcement::Enforce
                })
            );
        }
        assert_eq!(
            resolve_policy(&addr("0.0.0.0:7079"), Some(TOKEN), Some(" WARN "), false),
            Ok(AuthPolicy::Token {
                token: TOKEN.to_string(),
                enforcement: Enforcement::Warn
            })
        );
    }

    #[test]
    fn bad_mode_and_short_token_are_refused() {
        assert!(resolve_policy(&addr("0.0.0.0:7079"), Some(TOKEN), Some("off"), false).is_err());
        assert!(resolve_policy(&addr("0.0.0.0:7079"), Some("short"), None, false).is_err());
    }

    #[test]
    fn presented_token_reads_both_headers() {
        let mut headers = HeaderMap::new();
        assert_eq!(presented_token(&headers), None);
        headers.insert(header::AUTHORIZATION, "bearer  abc ".parse().unwrap());
        assert_eq!(presented_token(&headers), Some("abc"));
        headers.insert("x-stt-token", "xyz".parse().unwrap());
        assert_eq!(presented_token(&headers), Some("xyz"));
        let mut basic = HeaderMap::new();
        basic.insert(header::AUTHORIZATION, "Basic abc".parse().unwrap());
        assert_eq!(presented_token(&basic), None);
    }

    #[test]
    fn constant_time_eq_compares_whole_values() {
        assert!(constant_time_eq(b"same-token", b"same-token"));
        assert!(!constant_time_eq(b"same-token", b"same-tokeN"));
        assert!(!constant_time_eq(b"same-token", b"same-token-longer"));
        assert!(!constant_time_eq(b"", b"x"));
    }

    fn app(policy: AuthPolicy) -> Router {
        Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/voices", get(|| async { "[]" }))
            .route("/transcribe", post(|| async { "transcribed" }))
            .layer(axum::middleware::from_fn_with_state(
                AuthState::new(policy),
                require_token,
            ))
    }

    async fn status(
        app: &Router,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
    ) -> StatusCode {
        let mut request = HttpRequest::builder().method(method).uri(path);
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        app.clone()
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap()
            .status()
    }

    #[tokio::test]
    async fn enforce_refuses_missing_and_wrong_tokens_but_not_health() {
        let app = app(AuthPolicy::Token {
            token: TOKEN.to_string(),
            enforcement: Enforcement::Enforce,
        });
        assert_eq!(status(&app, "GET", "/health", &[]).await, StatusCode::OK);
        assert_eq!(
            status(&app, "POST", "/transcribe", &[]).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status(&app, "GET", "/voices", &[]).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status(
                &app,
                "POST",
                "/transcribe",
                &[("x-stt-token", "wrong-token-0123456789")]
            )
            .await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            status(&app, "POST", "/transcribe", &[("x-stt-token", TOKEN)]).await,
            StatusCode::OK
        );
        let bearer = format!("Bearer {TOKEN}");
        assert_eq!(
            status(
                &app,
                "POST",
                "/transcribe",
                &[("authorization", bearer.as_str())]
            )
            .await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn warn_mode_lets_requests_through() {
        let app = app(AuthPolicy::Token {
            token: TOKEN.to_string(),
            enforcement: Enforcement::Warn,
        });
        assert_eq!(
            status(&app, "POST", "/transcribe", &[]).await,
            StatusCode::OK
        );
        assert_eq!(
            status(
                &app,
                "POST",
                "/transcribe",
                &[("x-stt-token", "wrong-token-0123456789")]
            )
            .await,
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn open_policies_need_no_token() {
        for policy in [AuthPolicy::OpenLoopback, AuthPolicy::OpenInsecure] {
            let app = app(policy);
            assert_eq!(
                status(&app, "POST", "/transcribe", &[]).await,
                StatusCode::OK
            );
        }
    }
}
