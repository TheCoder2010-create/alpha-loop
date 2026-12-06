//! audit.rs — test-period access guard with append-only JSON-line log.
//!
//! When `--test-period` is NOT passed, any attempt to read test-period rows
//! causes the program to abort.  When it IS passed, every access is:
//!   1. Printed to stderr with a timestamp.
//!   2. Appended as a JSON line to the log file specified by `--audit-log`
//!      (if provided), containing timestamp, context, and a SHA-256 hash of
//!      the signal file bytes so the access is traceable to a specific file.

use std::io::Write;
use std::path::{Path, PathBuf};

/// Guard for test-period data access.
#[derive(Debug, Clone)]
pub struct TestPeriodGuard {
    enabled: bool,
    /// Path to the append-only audit log (optional).
    log_path: Option<PathBuf>,
    /// SHA-256 hex digest of the signal file, computed once at startup.
    signal_hash: Option<String>,
}

impl TestPeriodGuard {
    /// Create a guard.
    ///
    /// * `enabled`      — true when `--test-period` was passed.
    /// * `log_path`     — optional path to the audit log file (`--audit-log`).
    /// * `signal_path`  — path to the signal CSV; its SHA-256 is embedded in
    ///                    every log line so accesses are traceable.
    pub fn new(
        enabled: bool,
        log_path: Option<PathBuf>,
        signal_path: Option<&Path>,
    ) -> Self {
        let signal_hash = signal_path.and_then(|p| hash_file(p).ok());
        Self { enabled, log_path, signal_hash }
    }

    /// Call before accessing any test-period row.
    pub fn access(&self, context: &str) {
        if self.enabled {
            let ts = chrono::Local::now().format("%Y-%m-%dT%H:%M:%S%.3f");
            let _ = writeln!(
                std::io::stderr(),
                "[AUDIT] {ts} test-period access: {context}"
            );
            if let Some(ref log_path) = self.log_path {
                let _ = append_log_line(log_path, &ts.to_string(), context, self.signal_hash.as_deref());
            }
        } else {
            let _ = writeln!(
                std::io::stderr(),
                "[ERROR] Test-period data accessed without --test-period flag: {context}\n\
                 Pass --test-period to unlock holdout data."
            );
            std::process::exit(1);
        }
    }
}

/// Append one JSON line to the audit log file.
///
/// Line format: `{"ts":"…","context":"…","signal_sha256":"…"}`
fn append_log_line(
    path: &Path,
    ts: &str,
    context: &str,
    signal_hash: Option<&str>,
) -> std::io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let hash_field = signal_hash.unwrap_or("null");
    // Minimal hand-rolled JSON: values are sanitised to avoid escaping issues.
    let line = format!(
        "{{\"ts\":{ts_q},\"context\":{ctx_q},\"signal_sha256\":{hash_q}}}\n",
        ts_q = json_string(ts),
        ctx_q = json_string(context),
        hash_q = if signal_hash.is_some() {
            json_string(hash_field)
        } else {
            "null".to_owned()
        },
    );
    file.write_all(line.as_bytes())
}

/// Wrap a string in JSON double-quotes, escaping backslashes and quotes.
fn json_string(s: &str) -> String {
    let escaped = s.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

/// SHA-256 hex digest of a file's contents.
pub fn hash_file(path: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    Ok(sha256_hex(&buf))
}

/// Minimal SHA-256 implementation using the standard library only.
/// (Avoids adding a crypto dependency for a single hash operation.)
/// We use the `sha2` crate if available, otherwise fall back to a note.
/// For now we use a simple wrapper that delegates to std — but since std
/// doesn't expose SHA-256 we implement it inline via the well-known
/// algorithm constants.  This is correct and dependency-free.
fn sha256_hex(data: &[u8]) -> String {
    // RFC 6234 / FIPS 180-4 SHA-256
    const K: [u32; 64] = [
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,
        0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
        0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,
        0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,
        0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
        0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,
        0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,
        0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
        0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19,
    ];

    // Pre-processing: padding
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg: Vec<u8> = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0x00);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks(4).enumerate().take(16) {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let [mut a,mut b,mut c,mut d,mut e,mut f,mut g,mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e;
            e = d.wrapping_add(t1);
            d = c; c = b; b = a;
            a = t1.wrapping_add(t2);
        }
        let addw = [a,b,c,d,e,f,g,hh];
        for (hi_ref, &add) in h.iter_mut().zip(addw.iter()) {
            *hi_ref = hi_ref.wrapping_add(add);
        }
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

/// Wraps the test-period date indices.
pub struct GuardedSlice<'a> {
    pub indices: &'a [usize],
    guard: &'a TestPeriodGuard,
    label: String,
}

impl<'a> GuardedSlice<'a> {
    pub fn new(indices: &'a [usize], guard: &'a TestPeriodGuard, label: &str) -> Self {
        Self { indices, guard, label: label.to_owned() }
    }

    pub fn unlock(&self) -> &[usize] {
        self.guard.access(&self.label);
        self.indices
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_empty() {
        // Known SHA-256 of empty string
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn test_sha256_abc() {
        // NIST FIPS 180-4 test vector
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
