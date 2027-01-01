//! Continuous multi-slot request batcher for `ocak-server`.
//! Concurrent requests targeting the same active pure-attention native model are dynamically
//! admitted into the active slot pool and decoded together via `NativeEngine::step_slots`
//! (`forward_multi_slot`) in a single batched Vulkan submit per decode step.
use crate::state::{ActiveNative, Reload};
use crate::AppState;
use ocak_engine::{ActiveSlot, GenRequest, GenResult, Generated, NativeEngine, PendingSlot, TokenLogprob};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

/// Capacity of a request's streamed-token channel. When a client reads slower than the model
/// generates, the batcher would otherwise have to cancel the request once the channel is full
/// (it never blocks the GPU loop). tokio's bounded channel allocates its slots in small blocks as
/// they fill, so this costs nothing up front; pending tokens are short strings.
pub(crate) const TOKEN_CHANNEL_CAP: usize = 1 << 17;

pub const MAX_BATCH_SLOTS: usize = 8;

/// The error of requests that `ocakd` does not get to any more.
const CLOSING: &str = "ocakd is closing";

pub struct BatchJob {
    pub model_id: String,
    pub greq: GenRequest,
    pub token_tx: Option<mpsc::Sender<String>>,
    /// Per-token log-probabilities for streaming requests with `GenRequest::logprobs`. Sent as the
    /// engine produces them. Unbounded: at most `max_tokens` entries.
    pub lp_tx: Option<mpsc::UnboundedSender<TokenLogprob>>,
    pub done_tx: oneshot::Sender<Result<GenResult, String>>,
}

/// Prompt tokens per decode step for a chunked prompt: the executor's native chunk by default (bit-identical to
/// unchunked evaluation); `OCAK_BATCH_PREFILL_CHUNK=<n>` caps it lower for smaller stalls at the cost of
/// slightly different rounding.
fn prefill_chunk(native: usize) -> usize {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| std::env::var("OCAK_BATCH_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()));
    cap.map_or(native, |c: usize| c.clamp(1, native))
}

type JobParts = (
    GenRequest,
    Option<mpsc::Sender<String>>,
    Option<mpsc::UnboundedSender<TokenLogprob>>,
    usize,
    oneshot::Sender<Result<GenResult, String>>,
);

/// Sends the log-probabilities after the first `sent` ones.
fn send_logprobs(tx: &Option<mpsc::UnboundedSender<TokenLogprob>>, all: &[TokenLogprob], sent: &mut usize) {
    if let (Some(tx), Some(new)) = (tx, all.get(*sent..)) {
        for l in new {
            let _ = tx.send(l.clone());
        }
        *sent = all.len();
    }
}

/// The instance cannot be reused: the caller drops the engine. Holds the request, whether nothing of its answer was sent yet, and the error.
struct Retirement(Box<BatchJob>, bool, String, bool);

/// A request being decoded in a slot.
struct LiveJob {
    slot: ActiveSlot,
    greq: GenRequest,
    token_tx: Option<mpsc::Sender<String>>,
    lp_tx: Option<mpsc::UnboundedSender<TokenLogprob>>,
    lp_sent: usize,
    done_tx: oneshot::Sender<Result<GenResult, String>>,
}

/// Work on the engine of a loaded model that cannot wait for the replies being written: a second of a live conversation.
/// Dropped without being run when the model is not loaded any more.
pub(crate) type EngineStep = Box<dyn FnOnce(&mut NativeEngine) -> Result<(), ocak_engine::EngineError> + Send>;

pub struct BatchCoordinator {
    queue: Mutex<VecDeque<BatchJob>>,
    /// Steps of live conversations with the model they belong to. They run between the tokens of replies.
    steps: Mutex<VecDeque<(String, EngineStep)>>,
    /// Live conversations: while there is one, the context is not given back.
    conversations: AtomicUsize,
    /// Dropping the sender cancels this idle period, even if the timer has already fired.
    idle_timer: Mutex<Option<oneshot::Sender<()>>>,
    running: AtomicBool,
    /// The batcher is working on a request (from taking it off the queue until its answer is sent). A request that arrives
    /// while `running` but not `job_active` came after the previous one finished: a client sending turns back to back.
    job_active: AtomicBool,
    /// `ocakd` is closing (`close`).
    closing: AtomicBool,
    /// When a request last arrived while the batcher was already busy (ms since `epoch`, plus one;
    /// 0 = never). Hybrid models use it to decide between the single-request path and slots.
    last_overlap_ms: AtomicU64,
    epoch: Instant,
    /// When requests were last run again after a lost GPU (ms since `epoch`, plus one; 0 = never).
    last_retry_ms: AtomicU64,
}

impl Default for BatchCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchCoordinator {
    pub fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            steps: Mutex::new(VecDeque::new()),
            conversations: AtomicUsize::new(0),
            idle_timer: Mutex::new(None),
            running: AtomicBool::new(false),
            job_active: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            last_overlap_ms: AtomicU64::new(0),
            epoch: Instant::now(),
            last_retry_ms: AtomicU64::new(0),
        }
    }

    /// Ends the running replies at their next token and fails every other request, queued or new.
    pub(crate) fn close(&self) {
        self.closing.store(true, Ordering::Release);
    }

    pub(crate) fn closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    /// After a lost GPU, requests run again at most once in this time.
    const RETRY_WINDOW_MS: u64 = 120_000;

    /// Whether requests may run again after a lost GPU now; notes that they do.
    fn claim_retry(&self) -> bool {
        let (now, last) = (
            self.epoch.elapsed().as_millis() as u64 + 1,
            self.last_retry_ms.load(Ordering::Relaxed),
        );
        let ok = last == 0 || now.saturating_sub(last) >= Self::RETRY_WINDOW_MS;
        if ok {
            self.last_retry_ms.store(now, Ordering::Relaxed);
        }
        ok
    }

    /// Drops the engine after a lost GPU. When it was lost for want of memory, the next load leaves more free, and the
    /// requests whose answer had not begun (`true`) go back to the head of the queue. The others get the error.
    fn recover(&self, st: &AppState, guard: &mut Option<ActiveNative>, model: &str, jobs: Vec<(BatchJob, bool)>, msg: &str, lost: bool) {
        let was_short = st.discard_native(guard, model, lost);
        let retry = was_short && jobs.iter().any(|(j, fresh)| *fresh && !j.done_tx.is_closed()) && self.claim_retry();
        let (again, failed): (Vec<_>, Vec<_>) = jobs.into_iter().partition(|(_, fresh)| retry && *fresh);
        for (job, _) in failed {
            let _ = job.done_tx.send(Err(msg.to_string()));
        }
        if !again.is_empty() {
            tracing::warn!(model, requests = again.len(), "running requests again after the lost GPU");
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            for (job, _) in again.into_iter().rev() {
                q.push_front(job);
            }
        }
    }

    /// How long after overlapping requests hybrid models keep using slots instead of the solo path.
    const OVERLAP_WINDOW_MS: u64 = 30_000;

    fn mark_overlap(&self) {
        self.last_overlap_ms
            .store(self.epoch.elapsed().as_millis() as u64 + 1, Ordering::Relaxed);
    }

    /// True when requests overlapped recently, so a lone request should still go through the slot path: only for
    /// engines that keep earlier turns for slots (`NativeEngine::solo_after_overlap`), as others move to a slot when
    /// needed. `OCAK_HYBRID_SOLO=1` turns this off (always solo when alone).
    fn recent_overlap(&self) -> bool {
        if Self::always_solo() {
            return false;
        }
        let at = self.last_overlap_ms.load(Ordering::Relaxed);
        at != 0 && (self.epoch.elapsed().as_millis() as u64 + 1).saturating_sub(at) < Self::OVERLAP_WINDOW_MS
    }

    fn always_solo() -> bool {
        static ALWAYS_SOLO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ALWAYS_SOLO.get_or_init(|| matches!(std::env::var("OCAK_HYBRID_SOLO").as_deref(), Ok("1" | "always")))
    }

    /// Whether a request for `model_id` is queued; `text_only` skips image requests (most hybrid models run them alone,
    /// so they gain nothing from a slot).
    fn waiting(&self, model_id: &str, text_only: bool) -> bool {
        let q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.iter()
            .any(|j| j.model_id == model_id && !(text_only && !j.greq.images.is_empty()))
    }

    fn step_waiting(&self) -> bool {
        !self.steps.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Runs the waiting steps. Return the first failure requiring retirement.
    fn run_steps(&self, st: &AppState, active: Option<&mut ActiveNative>) -> Option<ocak_engine::EngineError> {
        let mut active = active;
        loop {
            let next = self.steps.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            let (model, step) = next?;
            let Some(a) = active.as_deref_mut().filter(|a| a.id == model) else {
                continue;
            };
            let failed = step(&mut a.engine).err().filter(|e| e.needs_reload());
            st.governor.blocking_lock().touch(&model, Instant::now());
            if failed.is_some() {
                return failed;
            }
        }
    }

    /// Runs `step` on the engine of `model_id`, between the tokens of the replies that it is writing.
    pub(crate) fn submit_step(self: &Arc<Self>, st: &Arc<AppState>, model_id: &str, step: EngineStep) {
        {
            let mut steps = self.steps.lock().unwrap_or_else(|e| e.into_inner());
            self.cancel_idle_timer();
            steps.push_back((model_id.to_string(), step));
        }
        self.start(Arc::clone(st));
    }

    /// Notes that a live conversation goes on until the returned value is dropped.
    pub(crate) fn conversation(self: &Arc<Self>) -> Conversation {
        self.conversations.fetch_add(1, Ordering::AcqRel);
        Conversation(Arc::clone(self))
    }

    /// Runs a request on the single-request path, from its prompt or, with `slot`, from where that slot is. Returns it as
    /// a slot again when another request arrived meanwhile (`hand_over`), or `None` when its answer was sent.
    fn run_solo(
        &self,
        st: &AppState,
        engine: &mut NativeEngine,
        model: &str,
        hand_over: bool,
        (greq, mut token_tx, lp_tx, mut lp_sent, done_tx): JobParts,
        slot: Option<ActiveSlot>,
    ) -> Result<Option<LiveJob>, Retirement> {
        // A resumed answer may have been streamed in part.
        let mut fresh = token_tx.is_none() || slot.is_none();
        let on_chunk = |_: u32, piece: &str, lps: &[TokenLogprob]| {
            send_logprobs(&lp_tx, lps, &mut lp_sent);
            if self.closing() {
                return false;
            }
            if piece.is_empty() {
                return !token_tx.as_ref().map_or(done_tx.is_closed(), |tx| tx.is_closed());
            }
            if let Some(tx) = &mut token_tx {
                fresh = false;
                match tx.try_send(piece.to_string()) {
                    Ok(()) => true,
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        tracing::warn!(model, "SSE client channel full; cancelling slow stream");
                        false
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => false,
                }
            } else {
                !done_tx.is_closed()
            }
        };
        let text_only = !engine.slots_take_images();
        // A closing reply ends here, where its conversation stays the live one, and not in a slot.
        let yield_now = || hand_over && !self.closing() && (self.waiting(model, text_only) || self.step_waiting());
        let res = match slot {
            Some(slot) => engine.resume_solo(slot, &greq, on_chunk, &yield_now),
            None => engine.generate_yielding(&greq, on_chunk, &yield_now),
        };
        let res = match res {
            Ok(Generated::Slot(slot)) => {
                return Ok(Some(LiveJob {
                    slot: *slot,
                    greq,
                    token_tx,
                    lp_tx,
                    lp_sent,
                    done_tx,
                }))
            }
            Ok(Generated::Done(gr)) => Ok(gr),
            Err(e) => Err(e),
        };
        if let Ok(gr) = &res {
            st.tokens_generated_total
                .fetch_add(gr.timings.predicted_n as u64, Ordering::Relaxed);
            st.kv_radix_hits_total.fetch_add(gr.timings.cache_n as u64, Ordering::Relaxed);
            st.prompt_tokens_total
                .fetch_add((gr.timings.prompt_n + gr.timings.cache_n) as u64, Ordering::Relaxed);
        }
        if let Some(e) = res.as_ref().err().filter(|e| e.needs_reload()) {
            let job = BatchJob {
                model_id: model.to_string(),
                greq,
                token_tx,
                lp_tx,
                done_tx,
            };
            return Err(Retirement(Box::new(job), fresh && lp_sent == 0, e.to_string(), e.is_device_lost()));
        }
        if let Ok(gr) = &res {
            send_logprobs(&lp_tx, &gr.logprobs, &mut lp_sent);
        }
        self.job_active.store(false, Ordering::Release);
        let _ = done_tx.send(res.map_err(|e| e.to_string()));
        Ok(None)
    }

    const MAX_QUEUE_DEPTH: usize = 128;

    pub fn submit(self: &Arc<Self>, st: Arc<AppState>, job: BatchJob) {
        // Read before queueing: the loop may take this job and set the flag again before the check below.
        let busy = self.job_active.load(Ordering::Acquire);
        {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if q.len() >= Self::MAX_QUEUE_DEPTH {
                let _ = job.done_tx.send(Err("batch queue full".into()));
                return;
            }
            self.cancel_idle_timer();
            q.push_back(job);
        }
        if !self.start(st) && busy {
            // The batcher was already working on a request: this one overlaps with it. (Between requests the loop
            // still runs for a moment after sending an answer; a client's next turn arriving then is not an overlap.)
            self.mark_overlap();
        }
    }

    /// Starts the loop unless it runs already.
    fn start(self: &Arc<Self>, st: Arc<AppState>) -> bool {
        let start = self
            .running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();
        if start {
            let coord = Arc::clone(self);
            tokio::task::spawn_blocking(move || coord.run_loop(st));
        }
        start
    }

    pub(crate) fn cancel_idle_timer(&self) {
        self.idle_timer.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    fn arm_idle_timer(&self) -> oneshot::Receiver<()> {
        let (tx, rx) = oneshot::channel();
        *self.idle_timer.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
        rx
    }

    fn schedule_idle_shrink(&self, st: &Arc<AppState>) {
        if self.conversations.load(Ordering::Acquire) > 0 {
            return;
        }
        let guard = st.native.blocking_lock();
        let Some(active) = guard.as_ref() else { return };
        let Some((_, grace_ms)) = active.engine.idle_shrink_target() else {
            return;
        };
        let Some(deadline) = Instant::now().checked_add(std::time::Duration::from_millis(grace_ms)) else {
            tracing::warn!(grace_ms, "ocak: idle shrink grace out of range");
            return;
        };
        // Serialize arming with submit, but never hold the queue while waiting for the engine.
        let mut cancelled = {
            let q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if !q.is_empty() {
                return;
            }
            self.arm_idle_timer()
        };
        let id = active.id.clone();
        let weak = Arc::downgrade(st);
        tracing::debug!(model = %id, grace_ms, "ocak: idle shrink grace scheduled");
        tokio::spawn(async move {
            tokio::select! {
                _ = &mut cancelled => return,
                _ = tokio::time::sleep_until(deadline.into()) => {}
            }
            let Some(st) = weak.upgrade() else { return };
            tokio::task::spawn_blocking(move || {
                let mut guard = st.native.blocking_lock();
                let Some(active) = guard.as_mut() else { return };
                // A submit can race the timeout, even finishing a whole turn before we get the lock.
                // Only the original, still-open receiver authorizes this shrink.
                if active.id != id || !st.batcher.claim_idle_timer(&mut cancelled) {
                    return;
                }
                // This task runs outside run_loop's panic guard. Never reuse a partially rebuilt engine.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| active.engine.release_idle_context()));
                let Ok(result) = result else {
                    tracing::error!(model = %id, "ocak: idle shrink panicked; discarding engine");
                    st.discard_native(&mut guard, &id, false);
                    return;
                };
                match result {
                    Ok(true) => tracing::info!(
                        model = %id, capacity = active.engine.kv_capacity(), "ocak: idle context released after grace"
                    ),
                    Ok(false) => return,
                    Err(e) if e.needs_reload() => {
                        st.discard_native(&mut guard, &id, e.is_device_lost());
                        return;
                    }
                    Err(e) => tracing::warn!(model = %id, error = %e, "ocak: idle context release failed"),
                }
                st.cache_engine_status(&active.id, &active.engine);
            });
        });
    }

    fn claim_idle_timer(&self, cancelled: &mut oneshot::Receiver<()>) -> bool {
        let q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let talking = self.conversations.load(Ordering::Acquire) > 0;
        if talking || !q.is_empty() || !matches!(cancelled.try_recv(), Err(oneshot::error::TryRecvError::Empty)) {
            return false;
        }
        self.cancel_idle_timer();
        true
    }

    fn run_loop(&self, st: Arc<AppState>) {
        // If the loop unwinds (engine panic), clear `running` so the next submit can respawn it instead of
        // leaving every later request queued forever, and drop the engine: its live slots and pending
        // prompts were lost mid-flight (leaked KV pages, recurrent slots, hybrid_pending), and the
        // tokio mutex does not poison, so the next request would otherwise run on corrupt state.
        struct RunningGuard<'a>(&'a AtomicBool, &'a Arc<AppState>);
        impl Drop for RunningGuard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    if let Ok(mut g) = self.1.native.try_lock() {
                        if let Some(a) = g.take() {
                            let id = a.id.clone();
                            // A second panic while unwinding would abort the process.
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(a)));
                            self.1.discard_native(&mut g, &id, false);
                        }
                    }
                    self.0.store(false, Ordering::Release);
                }
            }
        }
        let _running_guard = RunningGuard(&self.running, &st);
        /// A request whose prompt is still being evaluated chunk by chunk between other slots' decode steps.
        struct PendingJob {
            slot: PendingSlot,
            greq: GenRequest,
            token_tx: Option<mpsc::Sender<String>>,
            lp_tx: Option<mpsc::UnboundedSender<TokenLogprob>>,
            done_tx: oneshot::Sender<Result<GenResult, String>>,
        }

        'serve: loop {
            if self.step_waiting() {
                let mut guard = st.native.blocking_lock();
                if let Some(e) = self.run_steps(&st, guard.as_mut()) {
                    if let Some(id) = guard.as_ref().map(|a| a.id.clone()) {
                        st.discard_native(&mut guard, &id, e.is_device_lost());
                    }
                }
            }
            let first = {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                q.pop_front()
            };
            let Some(first_job) = first else {
                self.job_active.store(false, Ordering::Release);
                self.schedule_idle_shrink(&st);
                self.running.store(false, Ordering::Release);
                // Double-check against a race between pop_front and store(false)
                if self.queue.lock().unwrap_or_else(|e| e.into_inner()).is_empty() && !self.step_waiting() {
                    break;
                }
                if self
                    .running
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    break;
                }
                continue;
            };

            self.job_active.store(true, Ordering::Release);
            if first_job.done_tx.is_closed() {
                continue; // the client gave up while the job was queued
            }
            if self.closing() {
                let _ = first_job.done_tx.send(Err(CLOSING.into()));
                continue;
            }
            let target_model = first_job.model_id.clone();
            // `ensure_native` releases the load lock before this thread takes the engine lock again, so
            // a request for another model (or the idle watchdog) can swap or unload the model in
            // between. Load again instead of failing the request: each round either finds the model
            // resident or loads it, and a swap that outpaces us several times in a row is reported.
            let mut guard = st.native.blocking_lock();
            let mut attempts = 0;
            while guard.as_ref().map(|a| a.id.as_str()) != Some(target_model.as_str()) && attempts < 5 {
                attempts += 1;
                drop(guard);
                if let Some(entry) = st.find_model(&target_model) {
                    if let Err(e) = tokio::runtime::Handle::current().block_on(st.ensure_native(&entry)) {
                        let _ = first_job.done_tx.send(Err(e));
                        continue 'serve;
                    }
                } else {
                    guard = st.native.blocking_lock();
                    break;
                }
                guard = st.native.blocking_lock();
            }
            let Some(active) = guard.as_mut() else {
                let _ = first_job.done_tx.send(Err("native engine not loaded".into()));
                continue;
            };
            if active.id != target_model {
                let _ = first_job.done_tx.send(Err(format!(
                    "model mismatch: requested '{target_model}' but '{}' is currently loaded",
                    active.id
                )));
                continue;
            }
            // MTP, prompt lookup, DFlash and draft models work on the single-request path: a lone request runs there and
            // moves to a slot as soon as another one arrives.
            // Where requests with images wait for the end of the running ones.
            let text_only = !active.engine.slots_take_images();
            let hand_over = active.engine.can_hand_over() && !Self::always_solo();
            let alone = active.engine.slots_only_when_concurrent(&first_job.greq)
                && ((hand_over && active.engine.solo_after_overlap()) || !self.recent_overlap())
                && !self.waiting(&target_model, false);
            let mut live: Vec<LiveJob> = Vec::new();
            if !active.engine.supports_multi_slot() || alone || active.engine.needs_solo(&first_job.greq) {
                let BatchJob {
                    greq,
                    token_tx,
                    lp_tx,
                    done_tx,
                    ..
                } = first_job;
                match self.run_solo(
                    &st,
                    &mut active.engine,
                    &target_model,
                    hand_over,
                    (greq, token_tx, lp_tx, 0, done_tx),
                    None,
                ) {
                    Ok(Some(job)) => live.push(job),
                    Ok(None) => {
                        st.cache_engine_status(&active.id, &active.engine);
                        st.governor.blocking_lock().touch(&target_model, Instant::now());
                        continue;
                    }
                    Err(Retirement(job, fresh, msg, lost)) => {
                        self.recover(&st, &mut guard, &target_model, vec![(*job, fresh)], &msg, lost);
                        continue;
                    }
                }
            } else {
                match active.engine.open_slot(first_job.greq.clone()) {
                    Ok(slot) => live.push(LiveJob {
                        slot,
                        greq: first_job.greq,
                        token_tx: first_job.token_tx,
                        lp_tx: first_job.lp_tx,
                        lp_sent: 0,
                        done_tx: first_job.done_tx,
                    }),
                    Err(e) if e.needs_reload() => {
                        self.recover(&st, &mut guard, &target_model, vec![(first_job, true)], &e.to_string(), e.is_device_lost());
                        continue;
                    }
                    Err(e) => {
                        let _ = first_job.done_tx.send(Err(e.to_string()));
                        continue;
                    }
                }
            }

            // Continuous batching loop: admit newly arrived compatible jobs between every decode step!
            let mut pending: Vec<PendingJob> = Vec::new();
            let mut busy_at: Option<usize> = None;
            while !live.is_empty() || !pending.is_empty() {
                // A failed restore need not fail the next dispatch. Never wait for another
                // token, park an uncertain slot, or replay a partially delivered request.
                macro_rules! discard_batch {
                    ($e:expr) => {{
                        let msg = $e.to_string();
                        for job in live.drain(..) { let _ = job.done_tx.send(Err(msg.clone())); }
                        for pj in pending.drain(..) { let _ = pj.done_tx.send(Err(msg.clone())); }
                        st.discard_native(&mut guard, &target_model, $e.is_device_lost());
                        continue 'serve;
                    }};
                }
                if let Some(e) = self.run_steps(&st, Some(&mut *active)) { discard_batch!(e); }
                if self.closing() {
                    for pj in pending.drain(..) {
                        active.engine.abort_pending(pj.slot);
                        let _ = pj.done_tx.send(Err(CLOSING.into()));
                    }
                }
                // Admit any queued jobs for the same model up to MAX_BATCH_SLOTS (avoiding HOL blocking)
                while !self.closing() && live.len() + pending.len() < MAX_BATCH_SLOTS {
                    // No device memory was left for another hybrid sequence: do not re-tokenize the
                    // waiting prompt every decode step, wait until a running slot finishes.
                    if busy_at.is_some_and(|n| live.len() + pending.len() >= n) {
                        break;
                    }
                    busy_at = None;
                    // A pending hybrid prompt owns the executor's working recurrent state: nothing else that
                    // touches it (another prompt, an image request) may start until it completes.
                    if active.engine.chunked_prefill_exclusive() && !pending.is_empty() {
                        break;
                    }
                    let next_opt = {
                        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                        q.iter()
                            .position(|j| j.model_id == target_model)
                            // A request that must run solo (an image on a hybrid model) waits at the head of the
                            // queue until the running slots finish, then runs on the single-request path.
                            .filter(|&pos| !active.engine.needs_solo(&q[pos].greq))
                            .and_then(|pos| q.remove(pos).map(|j| (pos, j)))
                    };
                    let Some((qpos, job)) = next_opt else { break };
                    if job.done_tx.is_closed() {
                        continue; // the client gave up while the job was queued
                    }
                    let BatchJob {
                        model_id,
                        greq,
                        token_tx,
                        lp_tx,
                        done_tx,
                    } = job;
                    // While other slots stream, evaluate this prompt in chunks between their decode steps.
                    if (!live.is_empty() || !pending.is_empty()) && active.engine.can_chunk_prefill(&greq) {
                        match active.engine.begin_slot_chunked(greq.clone()) {
                            Ok(slot) => {
                                pending.push(PendingJob {
                                    slot,
                                    greq,
                                    token_tx,
                                    lp_tx,
                                    done_tx,
                                });
                            }
                            Err(e @ (ocak_engine::EngineError::SlotsBusy | ocak_engine::EngineError::KvExhausted))
                                if matches!(e, ocak_engine::EngineError::SlotsBusy) || !(live.is_empty() && pending.is_empty()) =>
                            {
                                // No device memory / KV pages for another sequence: wait for a slot to finish (KV exhaustion only waits
                                // while other slots can free pages, otherwise it fails like before).
                                {
                                    // Back to its original queue position so other models' jobs ahead of it keep theirs.
                                    let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                                    let at = qpos.min(q.len());
                                    q.insert(
                                        at,
                                        BatchJob {
                                            model_id,
                                            greq,
                                            token_tx,
                                            lp_tx,
                                            done_tx,
                                        },
                                    );
                                }
                                busy_at = Some(live.len() + pending.len());
                                break;
                            }
                            Err(e) => {
                                let _ = done_tx.send(Err(e.to_string()));
                                if e.needs_reload() { discard_batch!(e); }
                            }
                        }
                        continue;
                    }
                    match active.engine.open_slot(greq.clone()) {
                        Ok(slot) => live.push(LiveJob {
                            slot,
                            greq,
                            token_tx,
                            lp_tx,
                            lp_sent: 0,
                            done_tx,
                        }),
                        Err(e @ (ocak_engine::EngineError::SlotsBusy | ocak_engine::EngineError::KvExhausted))
                            if matches!(e, ocak_engine::EngineError::SlotsBusy) || !(live.is_empty() && pending.is_empty()) =>
                        {
                            // No device memory / KV pages for another sequence: wait for a slot to finish (KV exhaustion only waits
                            // while other slots can free pages, otherwise it fails like before).
                            {
                                // Back to its original queue position so other models' jobs ahead of it keep theirs.
                                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                                let at = qpos.min(q.len());
                                q.insert(
                                    at,
                                    BatchJob {
                                        model_id,
                                        greq,
                                        token_tx,
                                        lp_tx,
                                        done_tx,
                                    },
                                );
                            }
                            busy_at = Some(live.len() + pending.len());
                            break;
                        }
                        Err(e) => {
                            let _ = done_tx.send(Err(e.to_string()));
                            if e.needs_reload() { discard_batch!(e); }
                        }
                    }
                }

                // One slot left and nobody waiting: back to the single-request path if the model drafts only there.
                if hand_over
                    && pending.is_empty()
                    && live.len() == 1
                    && active.engine.can_resume_solo(&live[0].slot, &live[0].greq)
                    && !self.waiting(&target_model, text_only)
                {
                    if let Some(lj) = live.pop() {
                        let parts = (lj.greq, lj.token_tx, lj.lp_tx, lj.lp_sent, lj.done_tx);
                        match self.run_solo(&st, &mut active.engine, &target_model, hand_over, parts, Some(lj.slot)) {
                            Ok(Some(job)) => live.push(job),
                            Ok(None) => {}
                            Err(Retirement(job, fresh, msg, lost)) => {
                                self.recover(&st, &mut guard, &target_model, vec![(*job, fresh)], &msg, lost);
                                continue 'serve;
                            }
                        }
                    }
                    continue;
                }

                // Evaluate one chunk of the oldest pending prompt; when it completes the slot joins the decode
                // batch right away (the executor still holds that prompt's last logits).
                if !pending.is_empty() {
                    if pending[0].done_tx.is_closed() {
                        let pj = pending.remove(0);
                        active.engine.abort_pending(pj.slot);
                    } else {
                        let adv = // One executor prefill chunk per decode step: long prompts no longer stall the slots that are already
                        // streaming (head-of-line blocking), and the result is bit-identical to unchunked evaluation.
                        active.engine.advance_prefill(&mut pending[0].slot, prefill_chunk(active.engine.prefill_chunk_hint()));
                        match adv {
                            Ok(false) => {}
                            Ok(true) => {
                                let PendingJob {
                                    slot,
                                    greq,
                                    token_tx,
                                    lp_tx,
                                    done_tx,
                                } = pending.remove(0);
                                match active.engine.finish_slot(slot) {
                                    Ok(slot) => live.push(LiveJob {
                                        slot,
                                        greq,
                                        token_tx,
                                        lp_tx,
                                        lp_sent: 0,
                                        done_tx,
                                    }),
                                    Err(e) => {
                                        let _ = done_tx.send(Err(e.to_string()));
                                        if e.needs_reload() { discard_batch!(e); }
                                    }
                                }
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                if e.needs_reload() && !live.is_empty() { discard_batch!(e); }
                                let lost = e.needs_reload();
                                // A failed evaluation may have left the executor inconsistent: fail this
                                // request, and on device loss every other pending one too.
                                let failed: Vec<PendingJob> = if lost {
                                    std::mem::take(&mut pending)
                                } else {
                                    vec![pending.remove(0)]
                                };
                                let mut jobs = Vec::with_capacity(failed.len());
                                for pj in failed {
                                    if !lost { active.engine.abort_pending(pj.slot); }
                                    jobs.push(BatchJob {
                                        model_id: target_model.clone(),
                                        greq: pj.greq,
                                        token_tx: pj.token_tx,
                                        lp_tx: pj.lp_tx,
                                        done_tx: pj.done_tx,
                                    });
                                }
                                if lost && live.is_empty() {
                                    let jobs = jobs.into_iter().map(|j| (j, true)).collect();
                                    self.recover(&st, &mut guard, &target_model, jobs, &msg, e.is_device_lost());
                                    continue 'serve;
                                }
                                for job in jobs {
                                    let _ = job.done_tx.send(Err(msg.clone()));
                                }
                            }
                        }
                    }
                }
                if live.is_empty() {
                    continue; // only prompts still being evaluated: no decode step this round
                }

                // Extract slots slice temporarily for step_slots
                let mut slots_tmp: Vec<ActiveSlot> = Vec::with_capacity(live.len());
                let mut metas: Vec<(
                    Option<mpsc::Sender<String>>,
                    oneshot::Sender<Result<GenResult, String>>,
                    Option<mpsc::UnboundedSender<TokenLogprob>>,
                    usize,
                    GenRequest,
                )> = Vec::with_capacity(live.len());
                for lj in live.drain(..) {
                    slots_tmp.push(lj.slot);
                    metas.push((lj.token_tx, lj.done_tx, lj.lp_tx, lj.lp_sent, lj.greq));
                }

                let step_res = active.engine.step_slots(&mut slots_tmp, |idx, _tok, piece| {
                    if self.closing() {
                        return false;
                    }
                    if piece.is_empty() {
                        return !metas[idx].1.is_closed();
                    }
                    if let Some(tx) = &metas[idx].0 {
                        match tx.try_send(piece.to_string()) {
                            Ok(()) => true,
                            Err(mpsc::error::TrySendError::Full(_)) => {
                                tracing::warn!(model = %target_model, slot = idx, "SSE client channel full; decoupling slow slot");
                                false
                            }
                            Err(mpsc::error::TrySendError::Closed(_)) => false,
                        }
                    } else {
                        !metas[idx].1.is_closed()
                    }
                });

                match step_res {
                    Ok(done_flags) => {
                        for ((slot, (token_tx, done_tx, lp_tx, mut lp_sent, greq)), is_done) in
                            slots_tmp.into_iter().zip(metas).zip(done_flags)
                        {
                            send_logprobs(&lp_tx, slot.logprobs(), &mut lp_sent);
                            if is_done {
                                let gr = active.engine.close_slot(slot);
                                st.tokens_generated_total
                                    .fetch_add(gr.timings.predicted_n as u64, Ordering::Relaxed);
                                st.kv_radix_hits_total.fetch_add(gr.timings.cache_n as u64, Ordering::Relaxed);
                                st.prompt_tokens_total
                                    .fetch_add((gr.timings.prompt_n + gr.timings.cache_n) as u64, Ordering::Relaxed);
                                let _ = done_tx.send(Ok(gr));
                            } else {
                                live.push(LiveJob {
                                    slot,
                                    greq,
                                    token_tx,
                                    lp_tx,
                                    lp_sent,
                                    done_tx,
                                });
                            }
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        let mut jobs = Vec::with_capacity(metas.len() + pending.len());
                        let mut add = |fresh, greq, token_tx, lp_tx, done_tx| {
                            let model_id = target_model.clone();
                            jobs.push((
                                BatchJob {
                                    model_id,
                                    greq,
                                    token_tx,
                                    lp_tx,
                                    done_tx,
                                },
                                fresh,
                            ));
                        };
                        for (slot, (tx, done_tx, lp_tx, _n, greq)) in slots_tmp.into_iter().zip(metas) {
                            if !e.needs_reload() { let _ = active.engine.close_slot(slot); }
                            // A streamed answer has most likely begun.
                            add(tx.is_none(), greq, tx, lp_tx, done_tx);
                        }
                        for pj in pending.drain(..) {
                            if !e.needs_reload() { active.engine.abort_pending(pj.slot); }
                            add(true, pj.greq, pj.token_tx, pj.lp_tx, pj.done_tx);
                        }
                        if e.needs_reload() {
                            self.recover(&st, &mut guard, &target_model, jobs, &msg, e.is_device_lost());
                            continue 'serve;
                        }
                        for (job, _) in jobs {
                            let _ = job.done_tx.send(Err(msg.clone()));
                        }
                        break;
                    }
                }
            }
            st.cache_engine_status(&active.id, &active.engine);
            st.governor.blocking_lock().touch(&target_model, Instant::now());
        }
    }
}

/// A live conversation, for as long as this lives.
pub(crate) struct Conversation(Arc<BatchCoordinator>);

impl Drop for Conversation {
    fn drop(&mut self) {
        self.0.conversations.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_timer_is_single_use() {
        let c = BatchCoordinator::new();
        let mut timer = c.arm_idle_timer();
        assert!(c.claim_idle_timer(&mut timer));
        assert!(!c.claim_idle_timer(&mut timer));
    }

    #[test]
    fn submit_cancels_an_expired_timer_before_engine_lock() {
        let c = BatchCoordinator::new();
        let mut timer = c.arm_idle_timer();
        c.cancel_idle_timer();
        assert!(!c.claim_idle_timer(&mut timer));
    }

    #[test]
    fn stale_timer_cannot_claim_a_later_idle_period() {
        let c = BatchCoordinator::new();
        let mut old = c.arm_idle_timer();
        let mut new = c.arm_idle_timer();
        assert!(!c.claim_idle_timer(&mut old));
        assert!(c.claim_idle_timer(&mut new));
    }

    #[test]
    fn requests_run_again_once_in_a_while() {
        let c = BatchCoordinator::new();
        assert!(c.claim_retry());
        assert!(!c.claim_retry(), "a second loss right after fails the request");
        let old = BatchCoordinator {
            epoch: Instant::now() - std::time::Duration::from_secs(300),
            ..BatchCoordinator::new()
        };
        old.last_retry_ms.store(1, Ordering::Relaxed);
        assert!(old.claim_retry());
    }

    #[test]
    fn overlap_window_is_sticky_but_expires() {
        let c = BatchCoordinator::new();
        assert!(!c.recent_overlap(), "no overlap seen yet: lone hybrid requests stay solo");
        c.mark_overlap();
        assert!(c.recent_overlap(), "right after an overlap, lone requests use slots");
        // Same coordinator, but its clock started 100 s ago and the overlap happened at its start.
        let old = BatchCoordinator {
            epoch: Instant::now() - std::time::Duration::from_secs(100),
            ..BatchCoordinator::new()
        };
        old.last_overlap_ms.store(1, Ordering::Relaxed);
        assert!(!old.recent_overlap(), "an overlap older than the window no longer counts");
    }
}
