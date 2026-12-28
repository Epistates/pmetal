//! The tokio runtime the bindings share, and how a Python thread waits on it.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Duration;

use pyo3::exceptions::PyRuntimeError;
use pyo3::panic::PanicException;
use pyo3::prelude::*;
use tokio::sync::Notify;

use crate::error::Exceptions;

/// How often a waiting thread looks for a signal (Ctrl-C).
const SIGNAL_POLL: Duration = Duration::from_millis(50);

/// The shared multi-thread runtime, created on first use.
pub fn runtime() -> PyResult<&'static tokio::runtime::Runtime> {
    static RUNTIME: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_name("pmetal-py-runtime")
                .build()
                .map_err(|e| format!("cannot start the async runtime: {e}"))
        })
        .as_ref()
        .map_err(|e| PyRuntimeError::new_err(e.clone()))
}

/// Run `future` on the runtime and wait for it with the GIL released.
///
/// The calling thread looks for signals every [`SIGNAL_POLL`]: on Ctrl-C the
/// task is aborted at its next await point (a download stops, its partial
/// files stay for the next call to resume) and `KeyboardInterrupt` is raised.
/// A panic inside the task is raised as `PanicException`, as one on the
/// calling thread would be.
pub fn block_on_interruptible<T, F>(py: Python<'_>, future: F) -> PyResult<T>
where
    T: Send + 'static,
    F: Future<Output = T> + Send + 'static,
{
    block_on_interruptible_with(py, future, || None)
}

/// [`block_on_interruptible`] that also asks `poll` on every tick (or
/// immediately when `wake` is notified) whether the task should be abandoned,
/// with the error to raise: how a progress callback that raised ends the
/// transfer it was reporting on without waiting for a signal-poll tick.
pub fn block_on_interruptible_with<T, F>(
    py: Python<'_>,
    future: F,
    mut poll: impl FnMut() -> Option<PyErr>,
) -> PyResult<T>
where
    T: Send + 'static,
    F: Future<Output = T> + Send + 'static,
{
    block_on_interruptible_notified(py, future, None, &mut poll)
}

/// Like [`block_on_interruptible_with`], waking immediately when `wake` fires.
pub fn block_on_interruptible_notified<T, F>(
    py: Python<'_>,
    future: F,
    wake: Option<Arc<Notify>>,
    poll: &mut dyn FnMut() -> Option<PyErr>,
) -> PyResult<T>
where
    T: Send + 'static,
    F: Future<Output = T> + Send + 'static,
{
    let rt = runtime()?;
    let mut task = rt.spawn(future);
    enum Step<T> {
        Done(Result<T, tokio::task::JoinError>),
        Woke,
        Tick,
    }
    loop {
        let step = py.detach(|| {
            rt.block_on(async {
                if let Some(ref notify) = wake {
                    tokio::select! {
                        biased;
                        res = &mut task => Step::Done(res),
                        () = notify.notified() => Step::Woke,
                        () = tokio::time::sleep(SIGNAL_POLL) => Step::Tick,
                    }
                } else {
                    match tokio::time::timeout(SIGNAL_POLL, &mut task).await {
                        Ok(res) => Step::Done(res),
                        Err(_) => Step::Tick,
                    }
                }
            })
        });
        match step {
            Step::Done(Ok(value)) => return Ok(value),
            Step::Done(Err(join)) if join.is_panic() => {
                return Err(PanicException::new_err(panic_message(join.into_panic())));
            }
            Step::Done(Err(_)) => {
                return Err(PyErr::from_type(
                    Exceptions::get(py).cancelled_error.bind(py).clone(),
                    "the operation was cancelled",
                ));
            }
            Step::Woke => {
                if let Some(err) = poll() {
                    task.abort();
                    return Err(err);
                }
                if let Err(signal) = py.check_signals() {
                    task.abort();
                    return Err(signal);
                }
            }
            Step::Tick => {
                if let Err(signal) = py.check_signals() {
                    task.abort();
                    return Err(signal);
                }
                if let Some(err) = poll() {
                    task.abort();
                    return Err(err);
                }
            }
        }
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => payload
            .downcast_ref::<&str>()
            .map_or_else(|| "a task panicked".to_string(), |s| (*s).to_string()),
    }
}

/// The receiving end of a channel from a worker thread. A `Receiver` is not
/// `Sync`, so a closure borrowing one cannot run with the GIL released; behind
/// a lock it can.
pub struct Inbox<T>(Mutex<mpsc::Receiver<T>>);

/// A channel from a worker thread holding at most `bound` unread messages: the
/// worker waits when the reader is behind, so it cannot run ahead of it.
pub fn inbox<T>(bound: usize) -> (mpsc::SyncSender<T>, Inbox<T>) {
    let (tx, rx) = mpsc::sync_channel(bound);
    (tx, Inbox(Mutex::new(rx)))
}

impl<T> Inbox<T> {
    pub fn recv_timeout(&self, wait: Duration) -> Result<T, mpsc::RecvTimeoutError> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .recv_timeout(wait)
    }

    pub fn recv(&self) -> Result<T, mpsc::RecvError> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .recv()
    }
}

/// Resolve an `asyncio.Future` on `event_loop` from a worker thread.
///
/// Silently ignores `RuntimeError` raised if the event loop has already closed
/// before the background operation completed.
pub fn resolve_future(
    event_loop: &Py<PyAny>,
    future: &Py<PyAny>,
    result: Result<Py<PyAny>, PyErr>,
) {
    Python::attach(|py| {
        let fut = future.bind(py);
        let loop_ref = event_loop.bind(py);
        let done = fut
            .call_method0("done")
            .and_then(|v| v.is_truthy())
            .unwrap_or(true);
        if done {
            return;
        }
        let Ok(helper) = py
            .import("pmetal._jobs")
            .and_then(|m| m.getattr("_settle_future"))
        else {
            return;
        };
        let _ = match result {
            Ok(value) => loop_ref.call_method1("call_soon_threadsafe", (helper, fut, value)),
            Err(err) => {
                let exc = err.into_value(py);
                loop_ref.call_method1("call_soon_threadsafe", (helper, fut, py.None(), exc))
            }
        };
    });
}

/// Wait for the next message from a worker thread with the GIL released.
///
/// Signals are looked for on every call, and every [`SIGNAL_POLL`] of a long
/// wait: a worker that produces messages faster than they are read would
/// otherwise never leave a wait that times out. On Ctrl-C `cancel` is set (the
/// worker ends its job at the next token or step) and the next message, or the
/// worker's end, is answered with the interrupt.
pub fn recv_interruptible<T: Send>(
    py: Python<'_>,
    rx: &Inbox<T>,
    cancel: &AtomicBool,
) -> PyResult<Option<T>> {
    let mut interrupt = None;
    loop {
        if interrupt.is_none() {
            if let Err(e) = py.check_signals() {
                cancel.store(true, Ordering::SeqCst);
                interrupt = Some(e);
            }
        }
        match py.detach(|| rx.recv_timeout(SIGNAL_POLL)) {
            Ok(message) => {
                return match interrupt {
                    Some(e) => Err(e),
                    None => Ok(Some(message)),
                };
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return match interrupt {
                    Some(e) => Err(e),
                    None => Ok(None),
                };
            }
        }
    }
}

/// Run a blocking operation on a dedicated thread and wait for it with the
/// GIL released and Ctrl-C honoured. If Ctrl-C fires before the operation
/// finishes, `KeyboardInterrupt` is raised immediately while the worker thread
/// drops any result once it finishes.
pub fn call_interruptible<T, F>(py: Python<'_>, work: F) -> PyResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (tx, rx) = inbox(1);
    let cancel = AtomicBool::new(false);
    std::thread::Builder::new()
        .name("pmetal-py-init".to_string())
        .spawn(move || {
            let value = work();
            let _ = tx.send(value);
        })
        .map_err(|e| crate::error::os_err(format!("cannot start loader thread: {e}")))?;
    recv_interruptible(py, &rx, &cancel)?
        .ok_or_else(|| PanicException::new_err("loader thread panicked"))
}
