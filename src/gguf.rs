//! Minimal GGUF (v2/v3) reader for the stage-2 importer, pure Rust.
//!
//! Reads the header, metadata and tensor table, then only the bytes of the
//! tensors that are asked for, so a 9 B checkpoint never has to fit in memory.
//! Dequantises F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_NL (the types in
//! llama.cpp Q4_K_M/Q5_K_M/Q6_K/Q8_0 exports; Qwen4 Q4_K_M stores its
//! per-layer-embedding table as IQ4_NL) to f32.
//!
//! Split checkpoints (`<name>-00001-of-0000N.gguf`, `split.count` > 1) are
//! opened from their first shard: the sibling shards are found next to it
//! and their tensor tables are merged, so callers see one model.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(v) => Some(*v),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            Self::U64(v) => Some(*v as f64),
            Self::I64(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: `dims[0]` is the innermost (contiguous) dimension.
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    /// Index of the shard file holding the data (0 unless the checkpoint is split).
    pub shard: usize,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

struct Shard {
    file: BufReader<File>,
    data_start: u64,
}

pub struct Gguf {
    shards: Vec<Shard>,
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

/// Header of one GGUF file: version, metadata, tensor table and the offset
/// where its tensor data starts.
struct Header {
    version: u32,
    metadata: BTreeMap<String, Value>,
    tensors: Vec<TensorInfo>,
    data_start: u64,
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Path of shard `no` (0-based) of `count`, given the first shard's path,
/// following llama.cpp's `<prefix>-%05d-of-%05d.gguf` naming.
pub fn split_path(first: &Path, no: usize, count: usize) -> io::Result<std::path::PathBuf> {
    let name = first
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| invalid("split GGUF path has no file name"))?;
    let suffix = format!("-{:05}-of-{count:05}.gguf", 1);
    let prefix = name.strip_suffix(&suffix).ok_or_else(|| {
        invalid(format!(
            "split GGUF {name}: open the first shard, named <prefix>{suffix}"
        ))
    })?;
    Ok(first.with_file_name(format!("{prefix}-{:05}-of-{count:05}.gguf", no + 1)))
}

fn rd<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn rd_u32(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(rd(r)?))
}
fn rd_u64(r: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(rd(r)?))
}
fn rd_str(r: &mut impl Read) -> io::Result<String> {
    let n = rd_u64(r)? as usize;
    if n > 1 << 24 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "string too long",
        ));
    }
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

fn rd_value(r: &mut impl Read, ty: u32) -> io::Result<Value> {
    Ok(match ty {
        0 => Value::U64(rd::<1>(r)?[0] as u64),
        1 => Value::I64(rd::<1>(r)?[0] as i8 as i64),
        2 => Value::U64(u16::from_le_bytes(rd(r)?) as u64),
        3 => Value::I64(i16::from_le_bytes(rd(r)?) as i64),
        4 => Value::U64(rd_u32(r)? as u64),
        5 => Value::I64(i32::from_le_bytes(rd(r)?) as i64),
        6 => Value::F64(f32::from_le_bytes(rd(r)?) as f64),
        7 => Value::Bool(rd::<1>(r)?[0] != 0),
        8 => Value::Str(rd_str(r)?),
        9 => {
            let et = rd_u32(r)?;
            let n = rd_u64(r)?;
            let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
            for _ in 0..n {
                v.push(rd_value(r, et)?);
            }
            Value::Array(v)
        }
        10 => Value::U64(rd_u64(r)?),
        11 => Value::I64(i64::from_le_bytes(rd(r)?)),
        12 => Value::F64(f64::from_le_bytes(rd(r)?)),
        t => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown GGUF value type {t}"),
            ));
        }
    })
}

fn read_header(r: &mut BufReader<File>) -> io::Result<Header> {
    if &rd::<4>(r)? != b"GGUF" {
        return Err(invalid("not a GGUF file"));
    }
    let version = rd_u32(r)?;
    if version < 2 {
        return Err(invalid("GGUF v1 unsupported"));
    }
    let n_tensors = rd_u64(r)?;
    let n_kv = rd_u64(r)?;
    let mut metadata = BTreeMap::new();
    for _ in 0..n_kv {
        let k = rd_str(r)?;
        let ty = rd_u32(r)?;
        metadata.insert(k, rd_value(r, ty)?);
    }
    let mut tensors = Vec::with_capacity(n_tensors.min(1 << 16) as usize);
    for _ in 0..n_tensors {
        let name = rd_str(r)?;
        let nd = rd_u32(r)? as usize;
        let dims = (0..nd).map(|_| rd_u64(r)).collect::<io::Result<Vec<_>>>()?;
        let ggml_type = rd_u32(r)?;
        let offset = rd_u64(r)?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
            shard: 0,
        });
    }
    let align = metadata
        .get("general.alignment")
        .and_then(Value::as_u64)
        .unwrap_or(32);
    let pos = r.stream_position()?;
    let data_start = pos.div_ceil(align) * align;
    Ok(Header {
        version,
        metadata,
        tensors,
        data_start,
    })
}

impl Gguf {
    /// Open a GGUF checkpoint. For a split checkpoint pass the first shard;
    /// the others are opened from the same directory and checked against
    /// `split.count` and `split.tensors.count`.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
        let first = read_header(&mut r)?;
        let count = first
            .metadata
            .get("split.count")
            .and_then(Value::as_u64)
            .unwrap_or(1) as usize;
        if first
            .metadata
            .get("split.no")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            != 0
        {
            return Err(invalid(format!(
                "{}: not the first shard of a split GGUF",
                path.display()
            )));
        }
        let version = first.version;
        let metadata = first.metadata;
        let mut tensors = BTreeMap::new();
        let mut shards = Vec::with_capacity(count);
        let mut add = |shard: usize, list: Vec<TensorInfo>| -> io::Result<()> {
            for mut t in list {
                t.shard = shard;
                if let Some(old) = tensors.insert(t.name.clone(), t) {
                    return Err(invalid(format!("tensor {} appears twice", old.name)));
                }
            }
            Ok(())
        };
        add(0, first.tensors)?;
        shards.push(Shard {
            file: r,
            data_start: first.data_start,
        });
        for no in 1..count {
            let p = split_path(path, no, count)?;
            let mut r = BufReader::with_capacity(
                1 << 20,
                File::open(&p)
                    .map_err(|e| io::Error::new(e.kind(), format!("shard {}: {e}", p.display())))?,
            );
            let h = read_header(&mut r)?;
            let no_meta = h.metadata.get("split.no").and_then(Value::as_u64);
            if no_meta != Some(no as u64) {
                return Err(invalid(format!(
                    "{}: split.no is {no_meta:?}, expected {no}",
                    p.display()
                )));
            }
            add(no, h.tensors)?;
            shards.push(Shard {
                file: r,
                data_start: h.data_start,
            });
        }
        if let Some(total) = metadata.get("split.tensors.count").and_then(Value::as_u64) {
            if total as usize != tensors.len() {
                return Err(invalid(format!(
                    "split GGUF lists {total} tensors but its {count} shards hold {}",
                    tensors.len()
                )));
            }
        }
        Ok(Self {
            shards,
            version,
            metadata,
            tensors,
        })
    }

    /// Number of files the checkpoint is stored in.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    fn info(&self, name: &str) -> io::Result<TensorInfo> {
        self.tensors.get(name).cloned().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("tensor {name} not found"))
        })
    }

    /// Read `len` bytes at `at` bytes into a tensor's data.
    fn read_at(&mut self, t: &TensorInfo, at: u64, len: usize) -> io::Result<Vec<u8>> {
        let s = &mut self.shards[t.shard];
        s.file.seek(SeekFrom::Start(s.data_start + t.offset + at))?;
        let mut raw = vec![0u8; len];
        s.file.read_exact(&mut raw)?;
        Ok(raw)
    }

    pub fn meta(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.meta("general.architecture").and_then(Value::as_str)
    }

    /// `<arch>.<key>` metadata, e.g. `arch_u64("feed_forward_length")`.
    pub fn arch_u64(&self, key: &str) -> Option<u64> {
        let a = self.architecture()?;
        self.meta(&format!("{a}.{key}")).and_then(Value::as_u64)
    }

    /// Read and dequantise one tensor to f32 (GGUF element order).
    pub fn tensor_f32(&mut self, name: &str) -> io::Result<Vec<f32>> {
        let t = self.info(name)?;
        let n = t.elements() as usize;
        let bytes = type_bytes(t.ggml_type, n)?;
        let raw = self.read_at(&t, 0, bytes)?;
        dequantize(t.ggml_type, &raw, n)
    }
}

impl Gguf {
    /// Read selected rows of a 2-D tensor (row = `dims[0]` contiguous values),
    /// e.g. a few token embeddings without loading the whole table.
    pub fn tensor_rows_f32(&mut self, name: &str, rows: &[u64]) -> io::Result<Vec<Vec<f32>>> {
        let t = self.info(name)?;
        let width = t.dims[0] as usize;
        let row_bytes = type_bytes(t.ggml_type, width)?;
        let total_rows = t.elements() / t.dims[0].max(1);
        let mut out = Vec::with_capacity(rows.len());
        for &r in rows {
            if r >= total_rows {
                return Err(invalid(format!("{name}: row {r} of {total_rows}")));
            }
            let raw = self.read_at(&t, r * row_bytes as u64, row_bytes)?;
            out.push(dequantize(t.ggml_type, &raw, width)?);
        }
        Ok(out)
    }

    /// Read `count` consecutive rows starting at `first` (row = `dims[0]`
    /// values, counted over all outer dimensions) as one flat f32 vector.
    /// A 3-D expert bank `[inner, rows_per_expert, experts]` stores expert
    /// `e` as rows `e * rows_per_expert ..`, so one call reads one expert.
    pub fn tensor_row_range_f32(
        &mut self,
        name: &str,
        first: u64,
        count: u64,
    ) -> io::Result<Vec<f32>> {
        let t = self.info(name)?;
        let width = t.dims[0] as usize;
        let row_bytes = type_bytes(t.ggml_type, width)? as u64;
        let total_rows = t.elements() / t.dims[0].max(1);
        if first + count > total_rows {
            return Err(invalid(format!(
                "{name}: rows {first}..{} of {total_rows}",
                first + count
            )));
        }
        let n = width * count as usize;
        let raw = self.read_at(&t, first * row_bytes, (row_bytes * count) as usize)?;
        dequantize(t.ggml_type, &raw, n)
    }

    /// Byte offset just past a tensor's data (to check a partial file).
    /// For a split checkpoint the offset is within the tensor's own shard.
    pub fn tensor_end(&self, name: &str) -> Option<u64> {
        let t = self.tensors.get(name)?;
        Some(
            self.shards[t.shard].data_start
                + t.offset
                + type_bytes(t.ggml_type, t.elements() as usize).ok()? as u64,
        )
    }
}

pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q4_K: u32 = 12;
pub const GGML_Q5_K: u32 = 13;
pub const GGML_Q6_K: u32 = 14;
pub const GGML_IQ4_NL: u32 = 20;
pub const GGML_BF16: u32 = 30;

/// Non-linear 4-bit codebook of IQ4_NL (`kvalues_iq4nl` in ggml).
const IQ4_NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub fn type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        29 => "IQ1_M",
        30 => "BF16",
        _ => "other",
    }
}

fn unsupported(t: u32) -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        format!("ggml type {t} ({}) not supported yet", type_name(t)),
    )
}

/// Encoded size in bytes of `n` values of ggml type `t`.
pub fn type_bytes(t: u32, n: usize) -> io::Result<usize> {
    Ok(match t {
        GGML_F32 => n * 4,
        GGML_F16 | GGML_BF16 => n * 2,
        GGML_Q8_0 => n / 32 * 34,
        GGML_Q4_K => n / 256 * 144,
        GGML_Q5_K => n / 256 * 176,
        GGML_Q6_K => n / 256 * 210,
        GGML_IQ4_NL => n / 32 * 18,
        _ => return Err(unsupported(t)),
    })
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = match (exp, frac) {
        (0, 0) => sign,
        (0, f) => {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut f = f;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((f & 0x3ff) << 13)
        }
        (0x1f, f) => sign | 0x7f80_0000 | (f << 13),
        (e, f) => sign | ((e + 127 - 15) << 23) | (f << 13),
    };
    f32::from_bits(bits)
}

fn h(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// K-quant 6-bit scale/min unpacking (`get_scale_min_k4` in ggml).
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
    } else {
        (
            ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4)) as f32,
            ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32,
        )
    }
}

pub fn dequantize(t: u32, raw: &[u8], n: usize) -> io::Result<Vec<f32>> {
    let mut y = Vec::with_capacity(n);
    match t {
        GGML_F32 => y.extend(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        ),
        GGML_F16 => y.extend(
            raw.chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))),
        ),
        GGML_BF16 => y.extend(
            raw.chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)),
        ),
        GGML_Q8_0 => {
            for b in raw.chunks_exact(34) {
                let d = h(b, 0);
                y.extend(b[2..34].iter().map(|q| d * (*q as i8) as f32));
            }
        }
        GGML_Q4_K => {
            for b in raw.chunks_exact(144) {
                let (d, dmin) = (h(b, 0), h(b, 2));
                let sc = &b[4..16];
                let qs = &b[16..144];
                for (blk, is) in (0..4).zip((0..8).step_by(2)) {
                    let q = &qs[blk * 32..blk * 32 + 32];
                    let (s1, m1) = scale_min_k4(is, sc);
                    let (s2, m2) = scale_min_k4(is + 1, sc);
                    y.extend(q.iter().map(|v| d * s1 * (v & 0xf) as f32 - dmin * m1));
                    y.extend(q.iter().map(|v| d * s2 * (v >> 4) as f32 - dmin * m2));
                }
            }
        }
        GGML_Q5_K => {
            for b in raw.chunks_exact(176) {
                let (d, dmin) = (h(b, 0), h(b, 2));
                let sc = &b[4..16];
                let qh = &b[16..48];
                let qs = &b[48..176];
                let (mut u1, mut u2) = (1u8, 2u8);
                for (blk, is) in (0..4).zip((0..8).step_by(2)) {
                    let q = &qs[blk * 32..blk * 32 + 32];
                    let (s1, m1) = scale_min_k4(is, sc);
                    let (s2, m2) = scale_min_k4(is + 1, sc);
                    y.extend((0..32).map(|l| {
                        d * s1 * ((q[l] & 0xf) + if qh[l] & u1 != 0 { 16 } else { 0 }) as f32
                            - dmin * m1
                    }));
                    y.extend((0..32).map(|l| {
                        d * s2 * ((q[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as f32
                            - dmin * m2
                    }));
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GGML_Q6_K => {
            for b in raw.chunks_exact(210) {
                let (ql_all, qh_all, sc_all) = (&b[0..128], &b[128..192], &b[192..208]);
                let d = h(b, 208);
                for half in 0..2 {
                    let ql = &ql_all[half * 64..];
                    let qh = &qh_all[half * 32..];
                    let sc = &sc_all[half * 8..];
                    let mut out = [0f32; 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        out[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        out[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        out[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        out[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                    y.extend_from_slice(&out);
                }
            }
        }
        GGML_IQ4_NL => {
            // Block of 32: f16 scale, then 16 bytes of codebook indices;
            // low nibbles are values 0..16, high nibbles values 16..32.
            for b in raw.chunks_exact(18) {
                let d = h(b, 0);
                let q = &b[2..18];
                y.extend(
                    q.iter()
                        .map(|v| d * IQ4_NL_VALUES[(v & 0xf) as usize] as f32),
                );
                y.extend(
                    q.iter()
                        .map(|v| d * IQ4_NL_VALUES[(v >> 4) as usize] as f32),
                );
            }
        }
        _ => return Err(unsupported(t)),
    }
    if y.len() != n {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("dequantised {} of {n} values", y.len()),
        ));
    }
    Ok(y)
}

impl Gguf {
    /// Memory-map every shard file (read-only), indexed like
    /// [`TensorInfo::shard`]. The maps stay valid while the files exist.
    pub fn mmap_shards(&self) -> io::Result<Vec<std::sync::Arc<memmap2::Mmap>>> {
        self.shards
            .iter()
            .map(|s| {
                // SAFETY: the checkpoint is opened read-only and is not
                // modified while Evelyn runs; a truncated file would fault
                // on access, as it would for llama.cpp's own mmap.
                unsafe { memmap2::Mmap::map(s.file.get_ref()) }.map(std::sync::Arc::new)
            })
            .collect()
    }

    /// A tensor's description and the absolute byte offset of its data in
    /// its shard file.
    pub fn tensor_span(&self, name: &str) -> io::Result<(TensorInfo, u64)> {
        let t = self.info(name)?;
        let start = self.shards[t.shard].data_start + t.offset;
        Ok((t, start))
    }

    /// A separate handle on a shard file, for positional reads that do not
    /// disturb this reader (lazily read tables).
    pub fn shard_file(&self, shard: usize) -> io::Result<File> {
        self.shards[shard].file.get_ref().try_clone()
    }

    /// Raw (still quantised) bytes of one tensor, plus its description. Used
    /// by the runtime to keep weights quantised in memory and dequantise
    /// row by row inside matrix-vector products.
    pub fn tensor_raw(&mut self, name: &str) -> io::Result<(TensorInfo, Vec<u8>)> {
        let t = self.info(name)?;
        let bytes = type_bytes(t.ggml_type, t.elements() as usize)?;
        let raw = self.read_at(&t, 0, bytes)?;
        Ok((t, raw))
    }
}
