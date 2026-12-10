//! Stage 4b: feed-forward backends that capture real activations or delegate
//! layers to AARNN knowledge regions hosted anywhere on the estate.
//! Stage Q4-4 adds [`ExpertBankFfn`], which serves the experts of
//! mixture-of-experts layers from AARNN expert banks while the router stays
//! in the runtime.

use crate::import::FfnBlock;
use crate::runtime::{FfnBackend, Model};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Network work performed for one configured AARNN layer.
#[derive(Clone, Debug, Default)]
pub struct EndpointStats {
    /// FFN requests made by the runtime.
    pub calls: u64,
    /// Calls that failed after the single reconnect attempt.
    pub failures: u64,
    /// Additional connection/exchange attempts made after the first try.
    pub retries: u64,
    /// Wall time spent in all calls, including retries.
    pub total_ns: u128,
    /// Longest single FFN call, including retries.
    pub max_ns: u128,
}

/// Dense FFN that also records the normalised FFN input of one layer. The
/// recorded vectors are real mid-network activations, used to calibrate a
/// knowledge region.
pub struct CaptureFfn<'a> {
    pub model: &'a Model,
    pub layer: usize,
    pub captured: Mutex<Vec<Vec<f32>>>,
}

impl FfnBackend for CaptureFfn<'_> {
    fn ffn(&self, layer: usize, x: &[f32]) -> Vec<f32> {
        if layer == self.layer {
            self.captured
                .lock()
                .expect("capture lock poisoned")
                .push(x.to_vec());
        }
        self.model.dense_ffn(layer, x)
    }
}

/// One persistent connection to an `aarnn-knowledge-serve` endpoint.
struct Endpoint {
    addr: String,
    stream: Mutex<Option<TcpStream>>,
    timeout: Duration,
    stats: Mutex<EndpointStats>,
}

impl Endpoint {
    fn connect(&self) -> std::io::Result<TcpStream> {
        let addr = self
            .addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| std::io::Error::other("endpoint resolved to no addresses"))?;
        let s = TcpStream::connect_timeout(&addr, Duration::from_secs(5))?;
        s.set_nodelay(true)?;
        s.set_read_timeout(Some(self.timeout))?;
        s.set_write_timeout(Some(Duration::from_secs(30)))?;
        Ok(s)
    }

    fn exchange(s: &mut TcpStream, x: &[f32]) -> std::io::Result<Vec<f32>> {
        let width = u32::try_from(x.len())
            .map_err(|_| std::io::Error::other("input width exceeds protocol limit"))?;
        let mut buf = Vec::with_capacity(4 + x.len() * 4);
        buf.extend_from_slice(&width.to_le_bytes());
        for v in x {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        s.write_all(&buf)?;
        let mut h = [0u8; 8];
        s.read_exact(&mut h)?;
        let (status, m) = (
            u32::from_le_bytes([h[0], h[1], h[2], h[3]]),
            u32::from_le_bytes([h[4], h[5], h[6], h[7]]),
        );
        if status != 0 {
            return Err(std::io::Error::other(format!(
                "region returned status {status}"
            )));
        }
        if m != width {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("region returned width {m}; expected {width}"),
            ));
        }
        let byte_len = (m as usize)
            .checked_mul(4)
            .ok_or_else(|| std::io::Error::other("response width overflow"))?;
        let mut out = vec![0u8; byte_len];
        s.read_exact(&mut out)?;
        let values: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "region returned a non-finite value",
            ));
        }
        Ok(values)
    }

    /// Run one request, reconnecting once if the connection has dropped.
    fn call(&self, x: &[f32]) -> std::io::Result<Vec<f32>> {
        self.call_with(|s| Self::exchange(s, x))
    }

    /// Run one exchange on the endpoint's connection, reconnecting once if
    /// it has dropped, and record its latency.
    fn call_with<T>(
        &self,
        mut exchange: impl FnMut(&mut TcpStream) -> std::io::Result<T>,
    ) -> std::io::Result<T> {
        let started = Instant::now();
        let mut attempts = 0u64;
        let result = (|| {
            let mut guard = self
                .stream
                .lock()
                .map_err(|_| std::io::Error::other("endpoint stream lock poisoned"))?;
            let mut last_error = None;
            for _ in 0..2 {
                attempts += 1;
                if guard.is_none() {
                    match self.connect() {
                        Ok(s) => *guard = Some(s),
                        Err(e) => {
                            last_error = Some(e);
                            continue;
                        }
                    }
                }
                match exchange(guard.as_mut().expect("connected")) {
                    Ok(y) => return Ok(y),
                    Err(e) => {
                        *guard = None;
                        last_error = Some(e);
                    }
                }
            }
            Err(last_error.unwrap_or_else(|| std::io::Error::other("request failed")))
        })();

        let elapsed_ns = started.elapsed().as_nanos();
        if let Ok(mut stats) = self.stats.lock() {
            stats.calls += 1;
            stats.retries += attempts.saturating_sub(1);
            stats.total_ns += elapsed_ns;
            stats.max_ns = stats.max_ns.max(elapsed_ns);
            if result.is_err() {
                stats.failures += 1;
            }
        }
        result
    }
}

/// Serves selected layers from AARNN knowledge regions and the rest densely.
/// If a region fails after its retry, the layer falls back to the dense
/// weights for that token and the failure is counted, so generation degrades
/// rather than aborting.
pub struct RemoteAarnnFfn<'a> {
    model: ModelHandle<'a>,
    endpoints: BTreeMap<usize, Endpoint>,
    pub fallbacks: Mutex<u64>,
}

enum ModelHandle<'a> {
    Borrowed(&'a Model),
    Shared(Arc<Model>),
}

impl ModelHandle<'_> {
    fn get(&self) -> &Model {
        match self {
            Self::Borrowed(model) => model,
            Self::Shared(model) => model,
        }
    }
}

impl<'a> RemoteAarnnFfn<'a> {
    /// `layers` maps a layer index to a `host:port` region address.
    pub fn new(model: &'a Model, layers: BTreeMap<usize, String>, timeout: Duration) -> Self {
        let endpoints = layers
            .into_iter()
            .map(|(l, addr)| {
                (
                    l,
                    Endpoint {
                        addr,
                        stream: Mutex::new(None),
                        timeout,
                        stats: Mutex::new(EndpointStats::default()),
                    },
                )
            })
            .collect();
        Self {
            model: ModelHandle::Borrowed(model),
            endpoints,
            fallbacks: Mutex::new(0),
        }
    }

    /// Own a shared model reference so long-lived services can also keep the
    /// endpoint TCP connections alive between completions.
    pub fn new_shared(
        model: Arc<Model>,
        layers: BTreeMap<usize, String>,
        timeout: Duration,
    ) -> RemoteAarnnFfn<'static> {
        let endpoints = layers
            .into_iter()
            .map(|(layer, addr)| {
                (
                    layer,
                    Endpoint {
                        addr,
                        stream: Mutex::new(None),
                        timeout,
                        stats: Mutex::new(EndpointStats::default()),
                    },
                )
            })
            .collect();
        RemoteAarnnFfn {
            model: ModelHandle::Shared(model),
            endpoints,
            fallbacks: Mutex::new(0),
        }
    }

    /// Snapshot request latency and retry counts, keyed by model layer.
    pub fn endpoint_stats(&self) -> BTreeMap<usize, (String, EndpointStats)> {
        self.endpoints
            .iter()
            .map(|(layer, endpoint)| {
                let stats = endpoint.stats.lock().map(|s| s.clone()).unwrap_or_default();
                (*layer, (endpoint.addr.clone(), stats))
            })
            .collect()
    }
}

impl FfnBackend for RemoteAarnnFfn<'_> {
    fn ffn(&self, layer: usize, x: &[f32]) -> Vec<f32> {
        let model = self.model.get();
        match self.endpoints.get(&layer) {
            None => model.dense_ffn(layer, x),
            Some(ep) => match ep.call(x) {
                Ok(y) if y.len() == x.len() => y,
                Ok(y) => {
                    eprintln!(
                        "aarnn region {}: width {} != {}; dense fallback",
                        ep.addr,
                        y.len(),
                        x.len()
                    );
                    *self.fallbacks.lock().expect("lock") += 1;
                    model.dense_ffn(layer, x)
                }
                Err(e) => {
                    eprintln!("aarnn region {}: {e}; dense fallback", ep.addr);
                    *self.fallbacks.lock().expect("lock") += 1;
                    model.dense_ffn(layer, x)
                }
            },
        }
    }
}

/// The expert-bank wire protocol of `aarnn-knowledge-serve --bank`
/// (`aarnn_rust::knowledge_bank`), little-endian, repeated per request on
/// one connection:
/// - request: `u32` [`bank_wire::MAGIC`] (`AKB1`), `u32 count`, then `count`
///   keys (`u32` byte length, UTF-8 bytes), then `u32 n` and `n` f32 inputs;
/// - response: `u32 status` (0 = ok), `u32 count`, then per key `u32 m` and
///   `m` f32 outputs, in the order of the request.
///
/// Evelyn keeps its own copy (it holds no AARNN code); both sides are
/// tested against the same layout.
pub mod bank_wire {
    use std::io::{self, Read, Write};

    /// First word of a request: `AKB1` in little-endian byte order.
    pub const MAGIC: u32 = u32::from_le_bytes(*b"AKB1");
    /// Most keys or outputs in one message, and the widest vector.
    pub const MAX_KEYS: usize = 4096;
    pub const MAX_WIDTH: usize = 1 << 22;

    fn invalid(msg: impl Into<String>) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, msg.into())
    }

    fn read_u32(r: &mut impl Read) -> io::Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_f32s(r: &mut impl Read, n: usize) -> io::Result<Vec<f32>> {
        let mut bytes = vec![0u8; n * 4];
        r.read_exact(&mut bytes)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    fn put_f32s(buf: &mut Vec<u8>, values: &[f32]) {
        for v in values {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// Write one request as a single buffer.
    pub fn write_request<K: AsRef<str>>(
        w: &mut impl Write,
        keys: &[K],
        x: &[f32],
    ) -> io::Result<()> {
        if keys.is_empty() || keys.len() > MAX_KEYS || x.len() > MAX_WIDTH {
            return Err(invalid("request outside protocol limits"));
        }
        let mut buf = Vec::with_capacity(12 + keys.len() * 16 + x.len() * 4);
        buf.extend_from_slice(&MAGIC.to_le_bytes());
        buf.extend_from_slice(&(keys.len() as u32).to_le_bytes());
        for k in keys {
            let k = k.as_ref().as_bytes();
            buf.extend_from_slice(&(k.len() as u32).to_le_bytes());
            buf.extend_from_slice(k);
        }
        buf.extend_from_slice(&(x.len() as u32).to_le_bytes());
        put_f32s(&mut buf, x);
        w.write_all(&buf)
    }

    /// Read one response: the outputs, or an error naming a non-zero status.
    pub fn read_response(r: &mut impl Read) -> io::Result<Vec<Vec<f32>>> {
        let status = read_u32(r)?;
        let count = read_u32(r)? as usize;
        if status != 0 {
            return Err(io::Error::other(format!("bank returned status {status}")));
        }
        if count > MAX_KEYS {
            return Err(invalid(format!("{count} outputs")));
        }
        (0..count)
            .map(|_| {
                let m = read_u32(r)? as usize;
                if m > MAX_WIDTH {
                    return Err(invalid(format!("output width {m}")));
                }
                read_f32s(r, m)
            })
            .collect()
    }

    /// Read one request (the server side, for tests and stand-in banks).
    /// `Ok(None)` when the peer closed the connection between requests.
    pub fn read_request(r: &mut impl Read) -> io::Result<Option<(Vec<String>, Vec<f32>)>> {
        let magic = match read_u32(r) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        };
        if magic != MAGIC {
            return Err(invalid("not a bank request"));
        }
        let count = read_u32(r)? as usize;
        if count == 0 || count > MAX_KEYS {
            return Err(invalid(format!("{count} keys")));
        }
        let mut keys = Vec::with_capacity(count);
        for _ in 0..count {
            let len = read_u32(r)? as usize;
            if len == 0 || len > 256 {
                return Err(invalid(format!("key of {len} bytes")));
            }
            let mut b = vec![0u8; len];
            r.read_exact(&mut b)?;
            keys.push(String::from_utf8(b).map_err(|_| invalid("key is not UTF-8"))?);
        }
        let n = read_u32(r)? as usize;
        if n > MAX_WIDTH {
            return Err(invalid(format!("input width {n}")));
        }
        Ok(Some((keys, read_f32s(r, n)?)))
    }

    /// Write one response (the server side). Outputs are sent only with
    /// status 0.
    pub fn write_response(w: &mut impl Write, status: u32, outputs: &[Vec<f32>]) -> io::Result<()> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&status.to_le_bytes());
        if status != 0 {
            buf.extend_from_slice(&0u32.to_le_bytes());
        } else {
            buf.extend_from_slice(&(outputs.len() as u32).to_le_bytes());
            for y in outputs {
                buf.extend_from_slice(&(y.len() as u32).to_le_bytes());
                put_f32s(&mut buf, y);
            }
        }
        w.write_all(&buf)
    }
}

/// The key of a block in an expert bank: `N:E` for routed expert `E` of
/// layer `N`, `N:shared` for its shared expert, `N` for a dense layer (the
/// selectors of `evelyn-export-mesh`).
pub fn bank_key(layer: usize, block: FfnBlock) -> String {
    match block {
        FfnBlock::Dense => format!("{layer}"),
        FfnBlock::Expert(e) => format!("{layer}:{e}"),
        FfnBlock::Shared => format!("{layer}:shared"),
    }
}

/// Serves the experts of chosen mixture-of-experts layers from AARNN expert
/// banks (`aarnn-knowledge-serve --bank`). The runtime routes each token and
/// asks for its blocks (the routed experts and the shared expert); this
/// backend fetches all of them in one exchange with the layer's bank and
/// the runtime weights and sums them. Other layers run from the weights.
///
/// If a bank exchange fails after its retry, the layer's blocks for that
/// token are computed from the weights and counted in `fallbacks`, so
/// generation degrades rather than aborting.
pub struct ExpertBankFfn<'a> {
    model: ModelHandle<'a>,
    banks: BTreeMap<usize, Endpoint>,
    /// Blocks computed from the weights because their bank failed.
    pub fallbacks: Mutex<u64>,
}

impl<'a> ExpertBankFfn<'a> {
    /// `layers` maps a layer index to the `host:port` of the bank serving
    /// its blocks; one bank may serve several layers.
    pub fn new(model: &'a Model, layers: BTreeMap<usize, String>, timeout: Duration) -> Self {
        let banks = layers
            .into_iter()
            .map(|(l, addr)| {
                (
                    l,
                    Endpoint {
                        addr,
                        stream: Mutex::new(None),
                        timeout,
                        stats: Mutex::new(EndpointStats::default()),
                    },
                )
            })
            .collect();
        Self {
            model: ModelHandle::Borrowed(model),
            banks,
            fallbacks: Mutex::new(0),
        }
    }

    /// Layers served by a bank.
    pub fn layers(&self) -> Vec<usize> {
        self.banks.keys().copied().collect()
    }

    /// Request latency and retry counts, keyed by model layer.
    pub fn endpoint_stats(&self) -> BTreeMap<usize, (String, EndpointStats)> {
        self.banks
            .iter()
            .map(|(layer, endpoint)| {
                let stats = endpoint.stats.lock().map(|s| s.clone()).unwrap_or_default();
                (*layer, (endpoint.addr.clone(), stats))
            })
            .collect()
    }
}

impl FfnBackend for ExpertBankFfn<'_> {
    fn ffn(&self, layer: usize, x: &[f32]) -> Vec<f32> {
        self.model.get().dense_ffn(layer, x)
    }

    fn blocks(&self, layer: usize, blocks: &[FfnBlock], x: &[f32]) -> Vec<Option<Vec<f32>>> {
        let Some(bank) = self.banks.get(&layer) else {
            return vec![None; blocks.len()];
        };
        let keys: Vec<String> = blocks.iter().map(|&b| bank_key(layer, b)).collect();
        let result = bank.call_with(|s| {
            bank_wire::write_request(s, &keys, x)?;
            let ys = bank_wire::read_response(s)?;
            if ys.len() != keys.len() || ys.iter().any(|y| y.len() != x.len()) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "bank returned {} outputs for {} blocks of width {}",
                        ys.len(),
                        keys.len(),
                        x.len()
                    ),
                ));
            }
            if ys.iter().flatten().any(|v| !v.is_finite()) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "bank returned a non-finite value",
                ));
            }
            Ok(ys)
        });
        match result {
            Ok(ys) => ys.into_iter().map(Some).collect(),
            Err(e) => {
                eprintln!(
                    "aarnn bank {} (layer {layer}): {e}; {} blocks from the weights",
                    bank.addr,
                    blocks.len()
                );
                *self.fallbacks.lock().expect("lock") += blocks.len() as u64;
                vec![None; blocks.len()]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bank_requests_and_responses_round_trip() {
        let mut buf = Vec::new();
        bank_wire::write_request(&mut buf, &["0:17", "0:shared"], &[1.0, -2.5]).unwrap();
        let mut r = buf.as_slice();
        let (keys, x) = bank_wire::read_request(&mut r).unwrap().unwrap();
        assert_eq!(keys, ["0:17", "0:shared"]);
        assert_eq!(x, [1.0, -2.5]);
        assert!(bank_wire::read_request(&mut r).unwrap().is_none());
        // The exact bytes, as aarnn_rust::knowledge_bank reads them.
        assert_eq!(&buf[..8], b"AKB1\x02\0\0\0");
        assert_eq!(&buf[8..16], b"\x04\0\0\x000:17");

        let mut buf = Vec::new();
        let ys = vec![vec![0.5, 1.5], vec![-1.0, 2.0]];
        bank_wire::write_response(&mut buf, 0, &ys).unwrap();
        bank_wire::write_response(&mut buf, 3, &ys).unwrap();
        let mut r = buf.as_slice();
        assert_eq!(bank_wire::read_response(&mut r).unwrap(), ys);
        let e = bank_wire::read_response(&mut r).unwrap_err();
        assert!(e.to_string().contains("status 3"), "{e}");
    }

    #[test]
    fn bank_keys_follow_the_mesh_selectors() {
        assert_eq!(bank_key(0, FfnBlock::Expert(17)), "0:17");
        assert_eq!(bank_key(1, FfnBlock::Shared), "1:shared");
        assert_eq!(bank_key(5, FfnBlock::Dense), "5");
        for b in [FfnBlock::Expert(3), FfnBlock::Shared, FfnBlock::Dense] {
            assert_eq!(FfnBlock::parse_selector(&bank_key(2, b)), Ok((2, b)));
        }
    }
}
