//! Shared test machinery: a server driven through its JSON-RPC entry point, and
//! a stand-in for the `pmetal` binary.

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pmetal_mcp::PmetalMcpServer;
use pmetal_mcp::jobs::{JobLimits, JobManager};
use pmetal_mcp::policy::PathPolicy;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};
use turbomcp::{
    JsonRpcMessage, JsonRpcNotification, JsonRpcRequest, JsonRpcResponse, Transport as _,
};

/// How the test client answers `roots/list` requests from the server.
#[derive(Clone)]
pub enum RootsPolicy {
    /// Client does not advertise the `roots` capability.
    Unsupported,
    /// Client advertises `roots` and answers with these URIs.
    Respond(Vec<String>),
    /// Client advertises `roots` and never answers `roots/list`.
    Hang,
}

/// A fresh directory that is removed when this is dropped. It derefs to the
/// canonical path, so it compares equal to what the policy returns.
pub struct Scratch {
    path: PathBuf,
    _guard: tempfile::TempDir,
}

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.path
    }
}

impl AsRef<Path> for Scratch {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

pub fn scratch_dir(name: &str) -> Scratch {
    let guard = tempfile::Builder::new()
        .prefix(&format!("pmetal-mcp-test-{name}-"))
        .tempdir()
        .unwrap();
    let path = guard.path().canonicalize().unwrap();
    Scratch {
        path,
        _guard: guard,
    }
}

/// A script that stands in for `pmetal`: `body` runs with the subcommand and its
/// arguments as `$@`.
pub fn fake_pmetal(dir: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join("fake-pmetal");
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

type PumpSender = mpsc::UnboundedSender<(JsonRpcMessage, Option<oneshot::Sender<Value>>)>;

struct Connection {
    tx: PumpSender,
    _pump: tokio::task::JoinHandle<()>,
}

pub struct Harness {
    pub server: PmetalMcpServer,
    /// The directory the policy allows.
    pub dir: PathBuf,
    next_id: AtomicU64,
    initialized: AtomicBool,
    conn: Mutex<Option<Connection>>,
    roots: Arc<Mutex<RootsPolicy>>,
    notifications: Arc<Mutex<Vec<(String, Value)>>>,
    roots_calls: Arc<AtomicU64>,
    init_lock: tokio::sync::Mutex<()>,
    /// The directories above, removed when the harness drops (after the server).
    _scratch: Vec<Scratch>,
}

impl Harness {
    /// A server whose `pmetal` is the script `body`, allowed to use only a new
    /// directory, with default job limits.
    pub fn new(body: &str) -> Self {
        Self::with_limits(body, JobLimits::default())
    }

    pub fn with_limits(body: &str, limits: JobLimits) -> Self {
        let scratch = scratch_dir("harness");
        let dir = scratch.to_path_buf();
        let policy = PathPolicy::new(dir.clone(), vec![dir]);
        Self::build(
            body,
            limits,
            vec![scratch],
            policy,
            RootsPolicy::Unsupported,
        )
    }

    pub fn with_roots(body: &str, roots: RootsPolicy) -> Self {
        let scratch = scratch_dir("harness");
        let dir = scratch.to_path_buf();
        let policy = PathPolicy::new(dir.clone(), vec![dir]);
        Self::build(body, JobLimits::default(), vec![scratch], policy, roots)
    }

    /// As `new`, but the server's working directory is not an allowed root, as
    /// when a launcher starts it in `/`.
    pub fn with_cwd_outside_the_roots(body: &str) -> Self {
        let scratch = scratch_dir("harness");
        let cwd = scratch_dir("cwd");
        let policy = PathPolicy::new(cwd.to_path_buf(), vec![scratch.to_path_buf()]);
        Self::build(
            body,
            JobLimits::default(),
            vec![scratch, cwd],
            policy,
            RootsPolicy::Unsupported,
        )
    }

    /// `scratch[0]` is the directory the policy allows.
    fn build(
        body: &str,
        limits: JobLimits,
        scratch: Vec<Scratch>,
        policy: PathPolicy,
        roots_policy: RootsPolicy,
    ) -> Self {
        let dir = scratch[0].to_path_buf();
        let binary = fake_pmetal(&dir, body);
        let server = PmetalMcpServer::with(JobManager::with_binary(binary, limits), policy);
        Self {
            server,
            dir,
            next_id: AtomicU64::new(1),
            initialized: AtomicBool::new(false),
            conn: Mutex::new(None),
            roots: Arc::new(Mutex::new(roots_policy)),
            notifications: Arc::new(Mutex::new(Vec::new())),
            roots_calls: Arc::new(AtomicU64::new(0)),
            init_lock: tokio::sync::Mutex::new(()),
            _scratch: scratch,
        }
    }

    fn ensure_transport(&self) -> PumpSender {
        let mut slot = self.conn.lock().unwrap();
        if let Some(conn) = slot.as_ref() {
            return conn.tx.clone();
        }
        let mut transport = turbomcp::testing::serve(self.server.into_server_with_roots_cache());
        let (tx, mut rx) =
            mpsc::unbounded_channel::<(JsonRpcMessage, Option<oneshot::Sender<Value>>)>();
        let pump_roots = self.roots.clone();
        let pump_roots_calls = self.roots_calls.clone();
        let pump_notes = self.notifications.clone();
        let pump = tokio::spawn(async move {
            let mut pending: HashMap<String, oneshot::Sender<Value>> = HashMap::new();
            loop {
                tokio::select! {
                    outgoing = rx.recv() => match outgoing {
                        Some((msg, reply)) => {
                            if let (JsonRpcMessage::Request(req), Some(reply)) = (&msg, reply) {
                                pending.insert(req.id.to_string(), reply);
                            }
                            if transport.send(msg).await.is_err() {
                                break;
                            }
                        }
                        None => break,
                    },
                    incoming = transport.recv() => match incoming {
                        Ok(Some(JsonRpcMessage::Response(resp))) => {
                            let key = resp.id.as_ref().map(ToString::to_string);
                            if let Some(reply) = key.and_then(|k| pending.remove(&k)) {
                                let _ = reply.send(serde_json::to_value(resp).unwrap());
                            }
                        }
                        Ok(Some(JsonRpcMessage::Notification(notif))) => {
                            let val = notif.params.unwrap_or(Value::Null);
                            pump_notes.lock().unwrap().push((notif.method, val));
                        }
                        Ok(Some(JsonRpcMessage::Request(srv_req))) => {
                            if srv_req.method == "roots/list" {
                                pump_roots_calls.fetch_add(1, Ordering::SeqCst);
                                let policy = pump_roots.lock().unwrap().clone();
                                if let RootsPolicy::Respond(uris) = policy {
                                    let resp = JsonRpcResponse::success(
                                        srv_req.id,
                                        json!({
                                            "roots": uris
                                                .into_iter()
                                                .map(|u| json!({"uri": u, "name": "root"}))
                                                .collect::<Vec<_>>()
                                        }),
                                    );
                                    if transport.send(JsonRpcMessage::Response(resp)).await.is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                        Ok(None) | Err(_) => break,
                    }
                }
            }
        });
        let ret = tx.clone();
        *slot = Some(Connection { tx, _pump: pump });
        ret
    }

    /// Update how the test client answers `roots/list`.
    pub fn set_roots(&self, policy: RootsPolicy) {
        *self.roots.lock().unwrap() = policy;
    }

    /// Number of `roots/list` requests sent by the server so far.
    pub fn roots_list_calls(&self) -> u64 {
        self.roots_calls.load(Ordering::SeqCst)
    }

    /// Send `notifications/roots/list_changed` from the client to the server.
    pub fn notify_roots_changed(&self) {
        let tx = self.ensure_transport();
        tx.send((
            JsonRpcMessage::Notification(JsonRpcNotification::new(
                "notifications/roots/list_changed",
                Some(json!({})),
            )),
            None,
        ))
        .expect("harness pump alive");
    }

    /// Notifications received from the server so far.
    pub fn notifications(&self) -> Vec<(String, Value)> {
        self.notifications.lock().unwrap().clone()
    }

    async fn send_request(&self, method: &str, params: Value) -> Value {
        let tx = self.ensure_transport();
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let req = JsonRpcRequest::new(id as i64, method, Some(params));
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send((JsonRpcMessage::Request(req), Some(reply_tx)))
            .expect("harness pump alive");
        reply_rx.await.expect("server answered")
    }

    async fn ensure_initialized(&self) {
        if self.initialized.load(Ordering::Acquire) {
            return;
        }
        let _guard = self.init_lock.lock().await;
        if self.initialized.load(Ordering::Acquire) {
            return;
        }
        let has_roots = !matches!(*self.roots.lock().unwrap(), RootsPolicy::Unsupported);
        let caps = if has_roots {
            json!({"roots": {}})
        } else {
            json!({})
        };
        let resp = self
            .send_request(
                "initialize",
                json!({
                    "protocolVersion": "2025-11-25",
                    "capabilities": caps,
                    "clientInfo": {"name": "test", "version": "1"}
                }),
            )
            .await;
        assert!(resp.get("error").is_none(), "initialize failed: {resp}");
        let tx = self.ensure_transport();
        tx.send((
            JsonRpcMessage::Notification(JsonRpcNotification::new(
                "notifications/initialized",
                Some(json!({})),
            )),
            None,
        ))
        .expect("harness pump alive");
        self.initialized.store(true, Ordering::Release);
    }

    /// Send a cancellation notification for an earlier request ID.
    pub fn cancel(&self, request_id: i64) {
        let tx = self.ensure_transport();
        tx.send((
            JsonRpcMessage::Notification(JsonRpcNotification::new(
                "notifications/cancelled",
                Some(json!({"requestId": request_id})),
            )),
            None,
        ))
        .expect("harness pump alive");
    }

    /// The whole JSON-RPC response to a request.
    pub async fn request(&self, method: &str, params: Value) -> Value {
        if method == "initialize" {
            let resp = self.send_request(method, params).await;
            if resp.get("error").is_none() {
                let tx = self.ensure_transport();
                tx.send((
                    JsonRpcMessage::Notification(JsonRpcNotification::new(
                        "notifications/initialized",
                        Some(json!({})),
                    )),
                    None,
                ))
                .expect("harness pump alive");
                self.initialized.store(true, Ordering::Release);
            }
            return resp;
        }
        self.ensure_initialized().await;
        self.send_request(method, params).await
    }

    /// `result` of a request that succeeded.
    pub async fn result(&self, method: &str, params: Value) -> Value {
        let response = self.request(method, params).await;
        assert!(
            response.get("error").is_none(),
            "{method} failed at the protocol level: {response}"
        );
        response["result"].clone()
    }

    /// The `tools/call` result, which may be an `isError` result.
    pub async fn call(&self, tool: &str, args: Value) -> Value {
        self.result("tools/call", json!({"name": tool, "arguments": args}))
            .await
    }

    /// A call that must succeed; its structured content.
    pub async fn call_ok(&self, tool: &str, args: Value) -> Value {
        let result = self.call(tool, args).await;
        assert!(
            !result["isError"].as_bool().unwrap_or(false),
            "{tool} failed: {result}"
        );
        result["structuredContent"].clone()
    }

    /// A call that must come back as a tool error; its message.
    pub async fn call_err(&self, tool: &str, args: Value) -> String {
        let result = self.call(tool, args).await;
        assert_eq!(
            result["isError"],
            json!(true),
            "{tool} should have failed: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }

    /// Poll `job_status` until `done` holds of its result.
    pub async fn wait_for_job(&self, job_id: &str, done: impl Fn(&Value) -> bool) -> Value {
        for _ in 0..200 {
            let status = self.call_ok("job_status", json!({"job_id": job_id})).await;
            if done(&status) {
                return status;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("job {job_id} never reached the expected state");
    }

    /// Path inside the allowed directory.
    pub fn path(&self, name: &str) -> String {
        self.dir.join(name).display().to_string()
    }
}

/// A minimal valid `train` call.
pub fn train_args(h: &Harness) -> Value {
    json!({
        "model": "Qwen/Qwen3-0.6B",
        "dataset": h.path("data.jsonl"),
        "output_dir": h.path("out"),
    })
}
