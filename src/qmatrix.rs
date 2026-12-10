//! Weight matrices kept in their GGUF encoding.
//!
//! A [`QMatrix`] holds the quantised rows of one tensor and dequantises them
//! row by row inside its matrix-vector product, so a model needs about its
//! file size in memory rather than its size in f32. The bytes are either
//! owned (read from the file at load) or a window of a memory map of the
//! GGUF file, which leaves residency to the page cache: a mixture-of-experts
//! model touches only the experts its tokens route to.
//!
//! Rows are the tensor's outer dimensions flattened, so a 3-D expert bank
//! `[inputs, rows_per_expert, experts]` is one matrix of
//! `rows_per_expert * experts` rows; [`QMatrix::matvec_rows`] multiplies one
//! expert's block of rows.
//!
//! Products use the f32 input as given. [`QMatrix::with_ggml_numerics`]
//! instead rounds the input as ggml's CPU backend does before its dot
//! products ([`ggml_rounded_input`]), so the runtime reproduces llama.cpp's
//! arithmetic for parity checks.

use crate::dense::{MatVec, dot};
use crate::gguf::{
    GGML_BF16, GGML_F16, GGML_F32, GGML_IQ4_NL, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
    TensorInfo, dequantize, type_bytes,
};
use rayon::prelude::*;
use std::io;
use std::sync::Arc;

type Store = Arc<dyn AsRef<[u8]> + Send + Sync>;

/// A quantised weight matrix `[rows = outputs][cols = inputs]`.
#[derive(Clone)]
pub struct QMatrix {
    pub rows: usize,
    pub cols: usize,
    ggml_type: u32,
    row_bytes: usize,
    store: Store,
    /// Byte offset of row 0 in `store`.
    start: usize,
    /// Round the input as ggml does before multiplying.
    ggml_numerics: bool,
}

impl std::fmt::Debug for QMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "QMatrix {{ rows: {}, cols: {}, type: {} }}",
            self.rows,
            self.cols,
            crate::gguf::type_name(self.ggml_type)
        )
    }
}

fn shape(t: &TensorInfo) -> io::Result<(usize, usize)> {
    match t.dims.as_slice() {
        [c] => Ok((*c as usize, 1)),
        [c, outer @ ..] if outer.len() <= 2 => {
            Ok((*c as usize, outer.iter().product::<u64>() as usize))
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: unsupported rank {}", t.name, t.dims.len()),
        )),
    }
}

impl QMatrix {
    fn new(t: &TensorInfo, store: Store, start: usize) -> io::Result<Self> {
        let (cols, rows) = shape(t)?;
        let row_bytes = type_bytes(t.ggml_type, cols)?;
        let end = start + rows * row_bytes;
        if end > (*store).as_ref().len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("{}: tensor data runs past the end of the file", t.name),
            ));
        }
        Ok(Self {
            rows,
            cols,
            ggml_type: t.ggml_type,
            row_bytes,
            store,
            start,
            ggml_numerics: false,
        })
    }

    /// A matrix over bytes read from the file.
    pub fn from_raw(t: &TensorInfo, data: Vec<u8>) -> io::Result<Self> {
        Self::new(t, Arc::new(data), 0)
    }

    /// A matrix over a window of a memory-mapped GGUF file; `start` is the
    /// tensor's absolute byte offset in that file.
    pub fn mapped(t: &TensorInfo, map: Arc<memmap2::Mmap>, start: usize) -> io::Result<Self> {
        Self::new(t, map, start)
    }

    /// An f32 matrix from row-major weights (tests and synthetic models).
    pub fn from_f32(rows: usize, cols: usize, w: &[f32]) -> Self {
        assert_eq!(w.len(), rows * cols, "weights must be rows x cols");
        Self {
            rows,
            cols,
            ggml_type: GGML_F32,
            row_bytes: cols * 4,
            store: Arc::new(w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()),
            start: 0,
            ggml_numerics: false,
        }
    }

    pub fn ggml_type(&self) -> u32 {
        self.ggml_type
    }

    /// Round each product's input as ggml's CPU backend does for this
    /// weight type ([`ggml_rounded_input`]); slices and splits keep it.
    pub fn with_ggml_numerics(mut self, on: bool) -> Self {
        self.ggml_numerics = on;
        self
    }

    fn row_raw(&self, r: usize) -> &[u8] {
        let at = self.start + r * self.row_bytes;
        &(*self.store).as_ref()[at..at + self.row_bytes]
    }

    /// One dequantised row (embedding lookups).
    pub fn row(&self, r: usize) -> io::Result<Vec<f32>> {
        if r >= self.rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "embedding row {r} is outside matrix vocabulary {}",
                    self.rows
                ),
            ));
        }
        dequantize(self.ggml_type, self.row_raw(r), self.cols)
    }

    /// Rows `first .. first + count` as their own matrix (no copy).
    pub fn slice_rows(&self, first: usize, count: usize) -> Self {
        assert!(first + count <= self.rows, "row slice out of range");
        Self {
            rows: count,
            start: self.start + first * self.row_bytes,
            store: self.store.clone(),
            ..*self
        }
    }

    /// Split after row `at`: a fused `[a | b]` weight into `a` and `b`.
    pub fn split_rows(&self, at: usize) -> (Self, Self) {
        (self.slice_rows(0, at), self.slice_rows(at, self.rows - at))
    }

    /// `y = W x`, parallel over output rows.
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        self.matvec_rows(0, self.rows, x)
    }

    /// `y = W[first .. first + count] x`: one expert of a flattened bank.
    pub fn matvec_rows(&self, first: usize, count: usize, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols, "input width");
        assert!(first + count <= self.rows, "row range out of range");
        let rounded = if self.ggml_numerics {
            ggml_rounded_input(self.ggml_type, x)
        } else {
            None
        };
        let x = rounded.as_deref().unwrap_or(x);
        let mut y = vec![0.0f32; count];
        y.par_chunks_mut(64).enumerate().for_each(|(chunk, out)| {
            for (j, o) in out.iter_mut().enumerate() {
                let r = first + chunk * 64 + j;
                let row = dequantize(self.ggml_type, self.row_raw(r), self.cols)
                    .expect("row size validated at load");
                *o = dot(&row, x);
            }
        });
        y
    }
}

/// The input of a product with weights of `ggml_type`, rounded as ggml's
/// CPU backend rounds it (the weight type's `vec_dot_type`), or `None` when
/// ggml multiplies in f32. Q8_0, Q4_0, Q5_0 and IQ4_NL weights take Q8_0
/// blocks of 32 (scale `amax/127` stored as f16, values rounded to nearest
/// even, as the ARM NEON quantiser does); the K-quants take Q8_K blocks of
/// 256 (scale `-max/127` in f32); BF16 and F16 weights take BF16 or F16
/// inputs. The dot product of the rounded input with the dequantised row
/// equals ggml's integer dot product up to the order of the f32 sums.
pub fn ggml_rounded_input(ggml_type: u32, x: &[f32]) -> Option<Vec<f32>> {
    const Q4_0: u32 = 2;
    const Q4_1: u32 = 3;
    const Q5_0: u32 = 6;
    const Q5_1: u32 = 7;
    const Q2_K: u32 = 10;
    const Q3_K: u32 = 11;
    match ggml_type {
        GGML_F16 => Some(x.iter().map(|&v| f16_round(v)).collect()),
        GGML_BF16 => Some(x.iter().map(|&v| bf16_round(v)).collect()),
        GGML_Q8_0 | GGML_IQ4_NL | Q4_0 | Q4_1 | Q5_0 | Q5_1 => {
            Some(x.chunks(32).flat_map(q8_0_block).collect())
        }
        Q2_K | Q3_K | GGML_Q4_K | GGML_Q5_K | GGML_Q6_K => {
            Some(x.chunks(256).flat_map(q8_k_block).collect())
        }
        _ => None,
    }
}

/// The nearest f16 value (ties to even), as f32.
fn f16_round(x: f32) -> f32 {
    let a = x.abs();
    if a == 0.0 || !a.is_finite() {
        return x;
    }
    if a >= 65520.0 {
        return f32::INFINITY.copysign(x);
    }
    if a < 6.103_515_6e-5 {
        // f16 subnormals: a spacing of 2^-24
        let s = 5.960_464_5e-8;
        return ((a / s).round_ties_even() * s).copysign(x);
    }
    let b = a.to_bits();
    f32::from_bits((b + 0x0fff + ((b >> 13) & 1)) & !0x1fff).copysign(x)
}

/// The nearest bf16 value (ties to even), as f32 (`ggml_compute_fp32_to_bf16`).
fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        return x;
    }
    f32::from_bits((b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) << 16)
}

/// One Q8_0 block quantised (`quantize_row_q8_0`, ARM NEON) and dequantised.
fn q8_0_block(x: &[f32]) -> Vec<f32> {
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let dh = f16_round(d);
    x.iter().map(|v| (v * id).round_ties_even() * dh).collect()
}

/// One Q8_K block quantised (`quantize_row_q8_K_ref`) and dequantised.
fn q8_k_block(x: &[f32]) -> Vec<f32> {
    let (mut amax, mut max) = (0.0f32, 0.0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    if amax == 0.0 {
        return vec![0.0; x.len()];
    }
    let iscale = -127.0 / max;
    let d = 1.0 / iscale;
    x.iter()
        .map(|v| (iscale * v).round_ties_even().min(127.0) * d)
        .collect()
}

impl MatVec for QMatrix {
    fn rows(&self) -> usize {
        self.rows
    }
    fn cols(&self) -> usize {
        self.cols
    }
    fn matvec(&self, x: &[f32]) -> Vec<f32> {
        QMatrix::matvec(self, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_split_and_slice_without_copying() {
        let w: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let m = QMatrix::from_f32(4, 3, &w);
        let x = [1.0, 0.0, -1.0];
        assert_eq!(m.matvec(&x), vec![-2.0; 4]);
        let (a, b) = m.split_rows(1);
        assert_eq!((a.rows, b.rows), (1, 3));
        assert_eq!(b.row(0).unwrap(), vec![3.0, 4.0, 5.0]);
        assert_eq!(m.matvec_rows(2, 2, &[0.0, 1.0, 0.0]), vec![7.0, 10.0]);
        assert_eq!(m.row(4).unwrap_err().kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn ggml_rounding_follows_the_vec_dot_types() {
        // F32 weights multiply the input as it is.
        assert_eq!(ggml_rounded_input(GGML_F32, &[0.1]), None);
        // BF16 keeps 8 significant bits, ties to even.
        let b = ggml_rounded_input(GGML_BF16, &[1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0]).unwrap();
        assert_eq!(b, vec![1.0, 1.0 + 4.0 / 256.0]);
        // F16 keeps 11 significant bits.
        assert_eq!(f16_round(1.0 + 1.0 / 4096.0), 1.0);
        assert_eq!(f16_round(65519.0), 65504.0);
        assert_eq!(f16_round(1e-7), 5.960_464_5e-8 * 2.0);
        // Q8_0: 127 steps of amax/127 (the step stored as f16).
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) / 10.0).collect();
        let q = ggml_rounded_input(GGML_Q8_0, &x).unwrap();
        let step = f16_round(1.55 / 127.0);
        for (a, b) in x.iter().zip(&q) {
            assert!((a - b).abs() <= step * 0.5 + 1e-6, "{a} {b}");
            assert_eq!((b / step).round(), b / step);
        }
        assert_eq!(q[0], -127.0 * step);
        // Q8_K: the value of largest magnitude maps to -127 exactly.
        let x: Vec<f32> = (0..256)
            .map(|i| ((i * 37 % 256) as f32 - 100.0) / 64.0)
            .collect();
        let k = ggml_rounded_input(GGML_Q4_K, &x).unwrap();
        let max = x
            .iter()
            .copied()
            .fold(0.0f32, |m, v| if v.abs() > m.abs() { v } else { m });
        let at = x.iter().position(|&v| v == max).unwrap();
        assert!((k[at] - max).abs() <= max.abs() * 1e-6);
        assert!(
            x.iter()
                .zip(&k)
                .all(|(a, b)| (a - b).abs() <= max.abs() / 127.0 * 0.5 + 1e-6)
        );
        assert_eq!(
            ggml_rounded_input(GGML_Q4_K, &[0.0; 256]).unwrap(),
            vec![0.0; 256]
        );
    }
}
