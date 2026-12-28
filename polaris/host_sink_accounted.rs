// Local reconciliation of A05 and Polaris Monitor INT1 (Sonnet, 2026-12-28).
// Host adapter only. No transport receipt, durable-write or qualification claim.
use ocak_engine::engine::observe::{HostObserver, HostTerminal};
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::Duration;

#[derive(Default)]
struct Counters {
    received: AtomicU64,
    written: AtomicU64,
    rejected: AtomicU64,
    discarded: AtomicU64,
}

// Writer-side INT1 field names. Counts are lower bounds on abnormal exit.
#[derive(Debug, serde::Serialize)]
pub struct Closing {
    pub producer_dropped: u64,
    pub received: u64,
    pub written: u64,
    pub rejected: u64,
    pub discarded: u64,
    pub finished: bool,
    pub flushed: bool,
    pub error: Option<String>,
    pub complete: bool,
}

// A05 projection. Confirmed means all complete lines through a clean flush.
// unconfirmed includes absent terminals and is conservative on timeout.
#[derive(Debug, serde::Serialize)]
pub struct Accounting {
    pub attempted: u64,
    pub rejected_keys: u64,
    pub channel_drops: u64,
    pub received: u64,
    pub complete_lines: u64,
    pub confirmed: u64,
    pub unconfirmed: u64,
    pub failure: Option<String>,
}

#[derive(Debug, serde::Serialize)]
pub struct Receipt {
    pub producer: Accounting,
    pub writer: Closing,
    pub status: &'static str,
}

#[must_use = "retain through shutdown and persist the closing receipt"]
pub struct Attached {
    observer: HostObserver,
    done: Receiver<(bool, Option<String>)>,
    counters: Arc<Counters>,
}

impl Attached {
    pub fn observer(&mut self) -> &mut HostObserver { &mut self.observer }

    /// Compatibility with A05. Production owners should pass a budget and
    /// retain BOTH projections. Shutdown must run outside the inference lock.
    pub fn finish(self) -> Accounting {
        self.finish_within(Duration::from_secs(5)).producer
    }

    pub fn finish_within(self, deadline: Duration) -> Receipt {
        let attempted = self.observer.attempted();
        let rejected_keys = self.observer.rejected_keys();
        let channel_drops = self.observer.dropped();
        drop(self.observer);
        let (status, finished, flushed, error) = match self.done.recv_timeout(deadline) {
            Ok((ok, err)) => ("finished", true, ok, err),
            Err(RecvTimeoutError::Timeout) => ("timeout", false, false, None),
            Err(RecvTimeoutError::Disconnected) => ("disconnected", false, false, None),
        };
        // Child counts first: a concurrent writer can only increase received.
        let written = self.counters.written.load(SeqCst);
        let rejected = self.counters.rejected.load(SeqCst);
        let discarded = self.counters.discarded.load(SeqCst);
        let received = self.counters.received.load(SeqCst);
        let conserved = received.checked_add(channel_drops) == Some(attempted)
            && written.checked_add(rejected).and_then(|v| v.checked_add(discarded)) == Some(received);
        let confirmed = if finished && flushed && error.is_none() { written } else { 0 };
        let complete = conserved && attempted > 0 && confirmed == attempted
            && rejected_keys == 0 && channel_drops == 0 && rejected == 0 && discarded == 0;
        // Preserve the A05 distinction between writer failure and preflight
        // rejection: the latter alone blocks complete through rejected_keys.
        let failure = if conserved && finished && flushed && error.is_none()
            && rejected == 0 && discarded == 0 { None } else {
            Some(error.clone().unwrap_or_else(|| if !finished { status.into() }
                else { "missing, rejected or unconfirmed terminal".into() }))
        };
        Receipt {
            status,
            producer: Accounting { attempted, rejected_keys, channel_drops, received, complete_lines: written,
                confirmed, unconfirmed:attempted.saturating_sub(confirmed), failure },
            writer: Closing { producer_dropped:channel_drops, received, written, rejected, discarded,
                finished, flushed, error, complete },
        }
    }
}

fn encode(t: &HostTerminal) -> Option<Vec<u8>> {
    if let Some(t) = &t.timings {
        if [t.prompt_ms, t.predicted_ms, t.prompt_per_second, t.predicted_per_second]
            .iter().any(|x| !x.is_finite() || *x < 0.0) { return None; }
    }
    let mut row = serde_json::to_vec(t).ok()?;
    if row.len() > 524288 { return None; }
    row.push(b'\n');
    Some(row)
}

pub fn attach_accounted<W: Write + Send + 'static>(slots: usize, mut writer: W) -> io::Result<Attached> {
    if !(1..=4096).contains(&slots) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "bounded channel required"));
    }
    let (tx, rx) = sync_channel::<HostTerminal>(slots);
    let (notify, done) = sync_channel(1);
    let counters = Arc::new(Counters::default());
    let c = Arc::clone(&counters);
    std::thread::Builder::new().name("pmon-host".into()).spawn(move || {
        let mut error = None;
        for t in rx {
            c.received.fetch_add(1, SeqCst);
            if error.is_some() {
                c.discarded.fetch_add(1, SeqCst);
                continue;
            }
            let Some(row) = encode(&t) else {
                c.rejected.fetch_add(1, SeqCst);
                continue;
            };
            match writer.write_all(&row) {
                Ok(()) => { c.written.fetch_add(1, SeqCst); }
                Err(e) => {
                    // A partial line cannot be followed by another record.
                    error = Some(format!("write: {:?}", e.kind()));
                    c.discarded.fetch_add(1, SeqCst);
                }
            }
        }
        if let Err(e) = writer.flush() {
            error = Some(format!("flush: {:?}, previous {:?}", e.kind(), error));
        }
        // A panic or stall in Drop also prevents a positive receipt.
        drop(writer);
        let _ = notify.send((error.is_none(), error));
    })?;
    Ok(Attached { observer:HostObserver::new(tx), done, counters })
}
