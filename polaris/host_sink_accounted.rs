// Optional host adapter, outside the inference crate. Compatible with the integrated
// Monitor host_sink.rs wire record. This is a separate implementation proposal.
use ocak_engine::engine::observe::{HostObserver, HostTerminal};
use std::io::{self, Write};
use std::sync::mpsc::sync_channel;
use std::thread::{self, JoinHandle};

#[derive(Default, Debug)]
struct Worker {
    received: u64,
    lines: u64,
    flushed: bool,
    failed: Option<String>,
}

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

pub struct Attached {
    observer: HostObserver,
    worker: JoinHandle<Worker>,
}

impl Attached {
    pub fn observer(&mut self) -> &mut HostObserver { &mut self.observer }

    /// The sender is consumed first. Flush is a Write receipt only, not
    /// durable storage, external publication or acknowledgement by a client.
    pub fn finish(self) -> Accounting {
        let attempted = self.observer.attempted();
        let rejected_keys = self.observer.rejected_keys();
        let channel_drops = self.observer.dropped();
        drop(self.observer);
        let mut w = self.worker.join().unwrap_or_else(|_| Worker {
            failed: Some("writer panicked, all records uncertain".into()), ..Default::default()
        });
        let confirmed = if w.flushed { w.lines } else { 0 };
        if w.received.checked_add(channel_drops) != Some(attempted) || confirmed > w.received {
            w.failed.get_or_insert_with(|| "terminal delivery gap".into());
        }
        Accounting { attempted, rejected_keys, channel_drops, received:w.received, complete_lines:w.lines,
            confirmed, unconfirmed:attempted.saturating_sub(confirmed), failure:w.failed }
    }
}

fn line<W: Write>(w: &mut W, t: &HostTerminal) -> io::Result<()> {
    if let Some(t) = &t.timings {
        if [t.prompt_ms, t.predicted_ms, t.prompt_per_second, t.predicted_per_second]
            .iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid timing"));
        }
    }
    let mut row = serde_json::to_vec(t).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if row.len() > 524288 { return Err(io::Error::new(io::ErrorKind::InvalidData, "terminal too large")); }
    row.push(b'\n');
    w.write_all(&row)
}

pub fn attach_accounted<W: Write + Send + 'static>(slots: usize, mut writer: W) -> io::Result<Attached> {
    if !(1..=4096).contains(&slots) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "bounded channel required"));
    }
    let (tx, rx) = sync_channel::<HostTerminal>(slots);
    let worker = thread::Builder::new().name("pmon-host".into()).spawn(move || {
        let mut report = Worker::default();
        for t in rx {
            report.received += 1;
            // Do not append behind a partial JSON line. Continue counting
            // queued terminals so a broken writer never looks like a clean tail.
            if report.failed.is_some() { continue; }
            match line(&mut writer, &t) {
                Ok(()) => report.lines += 1,
                Err(err) => report.failed = Some(err.to_string()),
            }
        }
        match writer.flush() {
            Ok(()) => report.flushed = true,
            Err(err) => report.failed = Some(format!("flush failed ({err}), prior {:?}", report.failed)),
        }
        report
    })?;
    Ok(Attached { observer:HostObserver::new(tx), worker })
}
