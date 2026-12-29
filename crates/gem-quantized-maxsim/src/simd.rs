#![allow(unsafe_op_in_unsafe_fn)]
//! Runtime-dispatched x86-64 AVX2 SIMD + bit-exact portable `i64`-accumulated scalar kernels
//! for integer inner-product score tables across `Q0..Q3` and MARS 4-bit low plane.

use rayon::prelude::*;

use crate::carrier::{
    CarrierKind, QuantizedDoc, QuantizedQuery, QuantizedSpec, QueryPrecision, tq4_i10_lut,
    unpack_u4_row, unpack_u5_row,
};
use crate::error::{QuantError, QuantResult};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0x01);
    let sum32 = _mm_add_epi32(sum64, hi32);
    _mm_cvtsi128_si32(sum32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_i16_avx2(q0: &[i16], q1: &[i16], q2: &[i16], q3: &[i16], a: &[i16]) -> [i32; 4] {
    let d = a.len();
    debug_assert!(d.is_multiple_of(16));
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let mut j = 0;
    while j < d {
        let va = _mm256_loadu_si256(a.as_ptr().add(j) as *const __m256i);
        let vq0 = _mm256_loadu_si256(q0.as_ptr().add(j) as *const __m256i);
        let vq1 = _mm256_loadu_si256(q1.as_ptr().add(j) as *const __m256i);
        let vq2 = _mm256_loadu_si256(q2.as_ptr().add(j) as *const __m256i);
        let vq3 = _mm256_loadu_si256(q3.as_ptr().add(j) as *const __m256i);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(vq0, va));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(vq1, va));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(vq2, va));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(vq3, va));
        j += 16;
    }
    [
        hsum256_epi32(acc0),
        hsum256_epi32(acc1),
        hsum256_epi32(acc2),
        hsum256_epi32(acc3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_i8_i8_avx2(q0: &[i8], q1: &[i8], q2: &[i8], q3: &[i8], a: &[i8]) -> [i32; 4] {
    let d = a.len();
    debug_assert!(d.is_multiple_of(32));
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let mut j = 0;
    while j < d {
        let va = _mm256_loadu_si256(a.as_ptr().add(j) as *const __m256i);
        let abs_a = _mm256_abs_epi8(va);
        let vq0 = _mm256_loadu_si256(q0.as_ptr().add(j) as *const __m256i);
        let vq1 = _mm256_loadu_si256(q1.as_ptr().add(j) as *const __m256i);
        let vq2 = _mm256_loadu_si256(q2.as_ptr().add(j) as *const __m256i);
        let vq3 = _mm256_loadu_si256(q3.as_ptr().add(j) as *const __m256i);
        // 127 * 127 * 2 = 32258 <= 32767 -> strictly no i16 saturation!
        let p0 = _mm256_maddubs_epi16(abs_a, _mm256_sign_epi8(vq0, va));
        let p1 = _mm256_maddubs_epi16(abs_a, _mm256_sign_epi8(vq1, va));
        let p2 = _mm256_maddubs_epi16(abs_a, _mm256_sign_epi8(vq2, va));
        let p3 = _mm256_maddubs_epi16(abs_a, _mm256_sign_epi8(vq3, va));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p2, ones));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p3, ones));
        j += 32;
    }
    [
        hsum256_epi32(acc0),
        hsum256_epi32(acc1),
        hsum256_epi32(acc2),
        hsum256_epi32(acc3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_u5_i8_avx2(q0: &[i8], q1: &[i8], q2: &[i8], q3: &[i8], a: &[u8]) -> [i32; 4] {
    let d = a.len();
    debug_assert!(d.is_multiple_of(32));
    let ones = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let mut j = 0;
    while j < d {
        let va = _mm256_loadu_si256(a.as_ptr().add(j) as *const __m256i);
        let vq0 = _mm256_loadu_si256(q0.as_ptr().add(j) as *const __m256i);
        let vq1 = _mm256_loadu_si256(q1.as_ptr().add(j) as *const __m256i);
        let vq2 = _mm256_loadu_si256(q2.as_ptr().add(j) as *const __m256i);
        let vq3 = _mm256_loadu_si256(q3.as_ptr().add(j) as *const __m256i);
        let p0 = _mm256_maddubs_epi16(va, vq0);
        let p1 = _mm256_maddubs_epi16(va, vq1);
        let p2 = _mm256_maddubs_epi16(va, vq2);
        let p3 = _mm256_maddubs_epi16(va, vq3);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p2, ones));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p3, ones));
        j += 32;
    }
    [
        hsum256_epi32(acc0),
        hsum256_epi32(acc1),
        hsum256_epi32(acc2),
        hsum256_epi32(acc3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_i8_i16_avx2(q0: &[i16], q1: &[i16], q2: &[i16], q3: &[i16], a: &[i8]) -> [i32; 4] {
    let d = a.len();
    debug_assert!(d.is_multiple_of(16));
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let mut j = 0;
    while j < d {
        let a8 = _mm_loadu_si128(a.as_ptr().add(j) as *const __m128i);
        let va = _mm256_cvtepi8_epi16(a8);
        let vq0 = _mm256_loadu_si256(q0.as_ptr().add(j) as *const __m256i);
        let vq1 = _mm256_loadu_si256(q1.as_ptr().add(j) as *const __m256i);
        let vq2 = _mm256_loadu_si256(q2.as_ptr().add(j) as *const __m256i);
        let vq3 = _mm256_loadu_si256(q3.as_ptr().add(j) as *const __m256i);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(vq0, va));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(vq1, va));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(vq2, va));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(vq3, va));
        j += 16;
    }
    [
        hsum256_epi32(acc0),
        hsum256_epi32(acc1),
        hsum256_epi32(acc2),
        hsum256_epi32(acc3),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_u8_i16_avx2(q0: &[i16], q1: &[i16], q2: &[i16], q3: &[i16], a: &[u8]) -> [i32; 4] {
    let d = a.len();
    debug_assert!(d.is_multiple_of(16));
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();
    let mut j = 0;
    while j < d {
        let a8 = _mm_loadu_si128(a.as_ptr().add(j) as *const __m128i);
        let va = _mm256_cvtepu8_epi16(a8);
        let vq0 = _mm256_loadu_si256(q0.as_ptr().add(j) as *const __m256i);
        let vq1 = _mm256_loadu_si256(q1.as_ptr().add(j) as *const __m256i);
        let vq2 = _mm256_loadu_si256(q2.as_ptr().add(j) as *const __m256i);
        let vq3 = _mm256_loadu_si256(q3.as_ptr().add(j) as *const __m256i);
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(vq0, va));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(vq1, va));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(vq2, va));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(vq3, va));
        j += 16;
    }
    [
        hsum256_epi32(acc0),
        hsum256_epi32(acc1),
        hsum256_epi32(acc2),
        hsum256_epi32(acc3),
    ]
}

#[inline]
fn eval_dots_i16(q: &QuantizedQuery, row: &[i16], dots: &mut [i32]) {
    let m = q.m;
    let d = q.d;
    let mut qi = 0;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && d.is_multiple_of(16) {
        while qi + 4 <= m {
            let r = unsafe {
                dot4_i16_avx2(
                    &q.coords_i16[qi * d..(qi + 1) * d],
                    &q.coords_i16[(qi + 1) * d..(qi + 2) * d],
                    &q.coords_i16[(qi + 2) * d..(qi + 3) * d],
                    &q.coords_i16[(qi + 3) * d..(qi + 4) * d],
                    row,
                )
            };
            dots[qi..qi + 4].copy_from_slice(&r);
            qi += 4;
        }
    }
    while qi < m {
        let qrow = &q.coords_i16[qi * d..(qi + 1) * d];
        let s: i64 = qrow
            .iter()
            .zip(row)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum();
        dots[qi] = s as i32;
        qi += 1;
    }
}

#[inline]
fn eval_dots_i8_i8(q: &QuantizedQuery, row: &[i8], dots: &mut [i32]) {
    let m = q.m;
    let d = q.d;
    let mut qi = 0;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && d.is_multiple_of(32) {
        while qi + 4 <= m {
            let r = unsafe {
                dot4_i8_i8_avx2(
                    &q.coords_i8[qi * d..(qi + 1) * d],
                    &q.coords_i8[(qi + 1) * d..(qi + 2) * d],
                    &q.coords_i8[(qi + 2) * d..(qi + 3) * d],
                    &q.coords_i8[(qi + 3) * d..(qi + 4) * d],
                    row,
                )
            };
            dots[qi..qi + 4].copy_from_slice(&r);
            qi += 4;
        }
    }
    while qi < m {
        let qrow = &q.coords_i8[qi * d..(qi + 1) * d];
        let s: i64 = qrow
            .iter()
            .zip(row)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum();
        dots[qi] = s as i32;
        qi += 1;
    }
}

#[inline]
fn eval_dots_u5_i8(q: &QuantizedQuery, row: &[u8], dots: &mut [i32]) {
    let m = q.m;
    let d = q.d;
    let mut qi = 0;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && d.is_multiple_of(32) {
        while qi + 4 <= m {
            let r = unsafe {
                dot4_u5_i8_avx2(
                    &q.coords_i8[qi * d..(qi + 1) * d],
                    &q.coords_i8[(qi + 1) * d..(qi + 2) * d],
                    &q.coords_i8[(qi + 2) * d..(qi + 3) * d],
                    &q.coords_i8[(qi + 3) * d..(qi + 4) * d],
                    row,
                )
            };
            dots[qi..qi + 4].copy_from_slice(&r);
            qi += 4;
        }
    }
    while qi < m {
        let qrow = &q.coords_i8[qi * d..(qi + 1) * d];
        let s: i64 = qrow
            .iter()
            .zip(row)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum();
        dots[qi] = s as i32;
        qi += 1;
    }
}

#[inline]
fn eval_dots_i8_i16(q: &QuantizedQuery, row: &[i8], dots: &mut [i32]) {
    let m = q.m;
    let d = q.d;
    let mut qi = 0;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && d.is_multiple_of(16) {
        while qi + 4 <= m {
            let r = unsafe {
                dot4_i8_i16_avx2(
                    &q.coords_i16[qi * d..(qi + 1) * d],
                    &q.coords_i16[(qi + 1) * d..(qi + 2) * d],
                    &q.coords_i16[(qi + 2) * d..(qi + 3) * d],
                    &q.coords_i16[(qi + 3) * d..(qi + 4) * d],
                    row,
                )
            };
            dots[qi..qi + 4].copy_from_slice(&r);
            qi += 4;
        }
    }
    while qi < m {
        let qrow = &q.coords_i16[qi * d..(qi + 1) * d];
        let s: i64 = qrow
            .iter()
            .zip(row)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum();
        dots[qi] = s as i32;
        qi += 1;
    }
}

#[inline]
fn eval_dots_u8_i16(q: &QuantizedQuery, row: &[u8], dots: &mut [i32]) {
    let m = q.m;
    let d = q.d;
    let mut qi = 0;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && d.is_multiple_of(16) {
        while qi + 4 <= m {
            let r = unsafe {
                dot4_u8_i16_avx2(
                    &q.coords_i16[qi * d..(qi + 1) * d],
                    &q.coords_i16[(qi + 1) * d..(qi + 2) * d],
                    &q.coords_i16[(qi + 2) * d..(qi + 3) * d],
                    &q.coords_i16[(qi + 3) * d..(qi + 4) * d],
                    row,
                )
            };
            dots[qi..qi + 4].copy_from_slice(&r);
            qi += 4;
        }
    }
    while qi < m {
        let qrow = &q.coords_i16[qi * d..(qi + 1) * d];
        let s: i64 = qrow
            .iter()
            .zip(row)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum();
        dots[qi] = s as i32;
        qi += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_token_dots_from_raw(
    q: &QuantizedQuery,
    carrier: CarrierKind,
    mars_high_only: bool,
    lut_tq4: &[i16; 16],
    payload: &[u8],
    doc_len: usize,
    t: usize,
    scratch_u8: &mut [u8],
    scratch_u8_b: &mut [u8],
    scratch_i16: &mut [i16],
    dots: &mut [i32],
) {
    let m = q.m;
    let d = q.d;
    let use_q8 = q.precision == QueryPrecision::I8Uniform;
    match carrier {
        CarrierKind::Q0Fp16 => {
            let bytes = &payload[t * d * 2..(t + 1) * d * 2];
            for (dst, b) in scratch_i16.iter_mut().zip(bytes.chunks_exact(2)) {
                *dst = i16::from_le_bytes([b[0], b[1]]);
            }
            eval_dots_i16(q, scratch_i16, dots);
        }
        CarrierKind::Q1Rsq8Sym => {
            let row_u8 = &payload[t * d..(t + 1) * d];
            let row_i8 = unsafe { std::slice::from_raw_parts(row_u8.as_ptr() as *const i8, d) };
            if use_q8 {
                eval_dots_i8_i8(q, row_i8, dots);
            } else {
                eval_dots_i8_i16(q, row_i8, dots);
            }
        }
        CarrierKind::Q1Rsq8Asym => {
            let row_u8 = &payload[t * d..(t + 1) * d];
            eval_dots_u8_i16(q, row_u8, dots);
        }
        CarrierKind::Q2aRaBitQ5Packed => {
            let bpt = d * 5 / 8;
            unpack_u5_row(&payload[t * bpt..(t + 1) * bpt], scratch_u8);
            if use_q8 {
                eval_dots_u5_i8(q, scratch_u8, dots);
            } else {
                eval_dots_u8_i16(q, scratch_u8, dots);
            }
        }
        CarrierKind::Q2aRaBitQ5Aligned => {
            let row_u8 = &payload[t * d..(t + 1) * d];
            if use_q8 {
                eval_dots_u5_i8(q, row_u8, dots);
            } else {
                eval_dots_u8_i16(q, row_u8, dots);
            }
        }
        CarrierKind::Q2bRaBitQ9Packed => {
            let bpt5 = d * 5 / 8;
            unpack_u5_row(&payload[t * bpt5..(t + 1) * bpt5], scratch_u8);
            if mars_high_only {
                if use_q8 {
                    eval_dots_u5_i8(q, scratch_u8, dots);
                } else {
                    eval_dots_u8_i16(q, scratch_u8, dots);
                }
            } else {
                let bpt4 = d / 2;
                let l4_start = doc_len * bpt5 + t * bpt4;
                unpack_u4_row(&payload[l4_start..l4_start + bpt4], scratch_u8_b);
                if use_q8 {
                    let mut d_low = vec![0i32; m];
                    eval_dots_u5_i8(q, scratch_u8, dots);
                    eval_dots_u5_i8(q, scratch_u8_b, &mut d_low);
                    for qi in 0..m {
                        dots[qi] = 16 * dots[qi] + d_low[qi];
                    }
                } else {
                    for j in 0..d {
                        scratch_i16[j] =
                            (i16::from(scratch_u8[j]) << 4) | i16::from(scratch_u8_b[j]);
                    }
                    eval_dots_i16(q, scratch_i16, dots);
                }
            }
        }
        CarrierKind::Q3Tq4LutI10 => {
            let bpt = d / 2;
            unpack_u4_row(&payload[t * bpt..(t + 1) * bpt], scratch_u8);
            for j in 0..d {
                scratch_i16[j] = lut_tq4[scratch_u8[j] as usize];
            }
            eval_dots_i16(q, scratch_i16, dots);
        }
    }
}

/// Compute query-major integer score table `Y` (`m * total_tokens`) for a slice of `QuantizedDoc`s.
pub fn compute_table_for_docs_simd(
    q: &QuantizedQuery,
    spec: &QuantizedSpec,
    docs: &[&QuantizedDoc],
) -> QuantResult<Vec<i32>> {
    let m = q.m;
    let d = q.d;
    let lut_tq4 = tq4_i10_lut();
    let mut offsets = Vec::with_capacity(docs.len() + 1);
    offsets.push(0usize);
    for doc in docs {
        offsets.push(offsets.last().unwrap() + usize::from(doc.token_count));
    }
    let total_tokens = *offsets.last().unwrap();
    if total_tokens == 0 {
        return Ok(Vec::new());
    }

    // The integrated Q0 profile rejects out-of-range inner products rather than
    // silently truncating them in an i32 SIMD lane.
    if spec.carrier == CarrierKind::Q0Fp16 && q.request_digest.is_some() {
        let mut out = vec![0i32; m * total_tokens];
        out.par_chunks_mut(total_tokens).enumerate().try_for_each(
            |(i, dst)| -> QuantResult<()> {
                let query = &q.coords_i16[i * d..(i + 1) * d];
                let mut pos = 0;
                for doc in docs {
                    let crate::DocWitness::I16(values) = &doc.witness else {
                        return Err(QuantError::MalformedVo("expected Q0 witness".into()));
                    };
                    if values.len() != usize::from(doc.token_count) * d {
                        return Err(QuantError::MalformedVo("wrong Q0 witness length".into()));
                    }
                    for row in values.chunks_exact(d) {
                        dst[pos] = gem_core::compact_dot_v1(query, row).map_err(|_| {
                            QuantError::InvalidMetadata("Q0 dot exceeds i32".into())
                        })?;
                        pos += 1;
                    }
                }
                Ok(())
            },
        )?;
        return Ok(out);
    }
    let doc_tables: Vec<Vec<i32>> = docs
        .par_iter()
        .map(|doc| {
            let len = usize::from(doc.token_count);
            let mut local = vec![0i32; m * len];
            let mut scratch_u8 = vec![0u8; d];
            let mut scratch_u8_b = vec![0u8; d];
            let mut scratch_i16 = vec![0i16; d];
            let mut dots = vec![0i32; m];
            for t in 0..len {
                compute_token_dots_from_raw(
                    q,
                    spec.carrier,
                    spec.mars_enabled,
                    &lut_tq4,
                    &doc.raw_payload,
                    len,
                    t,
                    &mut scratch_u8,
                    &mut scratch_u8_b,
                    &mut scratch_i16,
                    &mut dots,
                );
                for qi in 0..m {
                    local[qi * len + t] = dots[qi];
                }
            }
            local
        })
        .collect();

    let mut out = vec![0i32; m * total_tokens];
    out.par_chunks_mut(total_tokens)
        .enumerate()
        .for_each(|(qi, dst_row)| {
            for (di, dt) in doc_tables.iter().enumerate() {
                let len = usize::from(docs[di].token_count);
                let off = offsets[di];
                dst_row[off..off + len].copy_from_slice(&dt[qi * len..(qi + 1) * len]);
            }
        });
    Ok(out)
}

/// Compute query-major integer score table `Y_low` (`m * refined_tokens`) for MARS 4-bit low plane.
pub fn compute_low_plane_table_simd(
    q: &QuantizedQuery,
    l4_packed_docs: &[&[u8]],
    doc_lens: &[usize],
) -> Vec<i32> {
    let m = q.m;
    let d = q.d;
    let use_q8 = q.precision == QueryPrecision::I8Uniform;
    let total_toks: usize = doc_lens.iter().sum();
    if total_toks == 0 {
        return Vec::new();
    }
    let doc_tables: Vec<Vec<i32>> = (0..doc_lens.len())
        .into_par_iter()
        .map(|di| {
            let len = doc_lens[di];
            let packed = l4_packed_docs[di];
            let bpt = d / 2;
            let mut local = vec![0i32; m * len];
            let mut scratch = vec![0u8; d];
            let mut dots = vec![0i32; m];
            for t in 0..len {
                unpack_u4_row(&packed[t * bpt..(t + 1) * bpt], &mut scratch);
                if use_q8 {
                    eval_dots_u5_i8(q, &scratch, &mut dots);
                } else {
                    eval_dots_u8_i16(q, &scratch, &mut dots);
                }
                for qi in 0..m {
                    local[qi * len + t] = dots[qi];
                }
            }
            local
        })
        .collect();
    let mut offsets = Vec::with_capacity(doc_lens.len() + 1);
    offsets.push(0);
    for &l in doc_lens {
        offsets.push(offsets.last().unwrap() + l);
    }
    let mut out = vec![0i32; m * total_toks];
    out.par_chunks_mut(total_toks)
        .enumerate()
        .for_each(|(qi, dst)| {
            for (di, dt) in doc_tables.iter().enumerate() {
                let len = doc_lens[di];
                let off = offsets[di];
                dst[off..off + len].copy_from_slice(&dt[qi * len..(qi + 1) * len]);
            }
        });
    out
}

/// Raw client local SIMD MaxSim scoring directly from raw payloads (no full `m * total_tokens` table!).
/// Also validates raw payload lengths and per-token scale/zero-point finiteness & sign.
pub fn raw_client_maxsim_simd(
    q: &QuantizedQuery,
    spec: &QuantizedSpec,
    new_doc_ids: &[u32],
    orig_doc_ids: &[u32],
    doc_lens: &[usize],
    raw_doc_payloads: &[&[u8]],
) -> QuantResult<Vec<(u32, u32, f64)>> {
    let m = q.m;
    let d = q.d;
    let lut_tq4 = tq4_i10_lut();
    let q_scale = q.scale * spec.carrier.global_lut_scale(d);
    let code_bpt = spec.carrier.raw_code_bytes_per_tok(d);
    let meta_bpt = spec.carrier.meta_bytes_per_tok(spec.mars_enabled);
    let (hm, oc) = spec.carrier.rabitq_constants();

    let mut scores: Vec<(u32, u32, f64)> = (0..new_doc_ids.len())
        .into_par_iter()
        .map(|di| -> QuantResult<(u32, u32, f64)> {
            let doc_len = doc_lens[di];
            if doc_len == 0 {
                return Err(QuantError::MalformedVo("empty document in raw rerank".into()));
            }
            let payload = raw_doc_payloads[di];
            let code_bytes = doc_len * code_bpt;
            let expected_len = code_bytes + doc_len * meta_bpt;
            if payload.len() != expected_len {
                return Err(QuantError::MalformedVo(format!(
                    "raw doc payload len {} != expected {}",
                    payload.len(),
                    expected_len
                )));
            }
            let meta_bytes = &payload[code_bytes..];

            let mut alpha_buf = Vec::new();
            let mut zero_buf = Vec::new();
            match spec.carrier {
                CarrierKind::Q0Fp16 => {}
                CarrierKind::Q1Rsq8Asym => {
                    alpha_buf.reserve(doc_len);
                    zero_buf.reserve(doc_len);
                    for c in meta_bytes.chunks_exact(8) {
                        let a = f32::from_bits(u32::from_le_bytes(c[0..4].try_into().unwrap()));
                        let z = f32::from_bits(u32::from_le_bytes(c[4..8].try_into().unwrap()));
                        if !a.is_finite() || a < 0.0 || !z.is_finite() {
                            return Err(QuantError::InvalidMetadata(
                                "invalid raw Q1Rsq8Asym metadata".into(),
                            ));
                        }
                        alpha_buf.push(f64::from(a));
                        zero_buf.push(f64::from(z));
                    }
                }
                _ => {
                    alpha_buf.reserve(doc_len);
                    for c in meta_bytes[..doc_len * 4].chunks_exact(4) {
                        let a = f32::from_bits(u32::from_le_bytes(c.try_into().unwrap()));
                        if !a.is_finite() || a < 0.0 {
                            return Err(QuantError::InvalidMetadata(
                                "invalid raw scale metadata".into(),
                            ));
                        }
                        alpha_buf.push(f64::from(a));
                    }
                    if spec.mars_enabled {
                        for c in meta_bytes[doc_len * 4..doc_len * 8].chunks_exact(4) {
                            let e = f32::from_bits(u32::from_le_bytes(c.try_into().unwrap()));
                            if !e.is_finite() || e < 0.0 {
                                return Err(QuantError::InvalidMetadata(
                                    "invalid raw MARS err5 metadata".into(),
                                ));
                            }
                        }
                    }
                }
            }

            let mut max_per_q = vec![f64::NEG_INFINITY; m];
            let mut exact = if spec.carrier == CarrierKind::Q0Fp16 {
                vec![i32::MIN; m]
            } else {
                Vec::new()
            };
            let mut scratch_u8 = vec![0u8; d];
            let mut scratch_u8_b = vec![0u8; d];
            let mut scratch_i16 = vec![0i16; d];
            let mut dots = vec![0i32; m];

            for t in 0..doc_len {
                compute_token_dots_from_raw(
                    q,
                    spec.carrier,
                    false,
                    &lut_tq4,
                    payload,
                    doc_len,
                    t,
                    &mut scratch_u8,
                    &mut scratch_u8_b,
                    &mut scratch_i16,
                    &mut dots,
                );
                match spec.carrier {
                    CarrierKind::Q0Fp16 => {
                        for qi in 0..m {
                            exact[qi] = exact[qi].max(dots[qi]);
                        }
                    }
                    CarrierKind::Q1Rsq8Sym | CarrierKind::Q3Tq4LutI10 => {
                        let alpha = alpha_buf[t];
                        for qi in 0..m {
                            let s = (dots[qi] as f64) * alpha * q_scale;
                            if s > max_per_q[qi] {
                                max_per_q[qi] = s;
                            }
                        }
                    }
                    CarrierKind::Q1Rsq8Asym => {
                        let alpha = alpha_buf[t];
                        let zp = zero_buf[t];
                        for qi in 0..m {
                            let s =
                                ((dots[qi] as f64) * alpha + zp * (q.row_sums[qi] as f64)) * q_scale;
                            if s > max_per_q[qi] {
                                max_per_q[qi] = s;
                            }
                        }
                    }
                    CarrierKind::Q2aRaBitQ5Packed
                    | CarrierKind::Q2aRaBitQ5Aligned
                    | CarrierKind::Q2bRaBitQ9Packed => {
                        let ft = alpha_buf[t];
                        for qi in 0..m {
                            let s =
                                ft * (hm * (dots[qi] as f64) + oc * (q.row_sums[qi] as f64)) * q_scale;
                            if s > max_per_q[qi] {
                                max_per_q[qi] = s;
                            }
                        }
                    }
                }
            }
            let sum: f64 = if spec.carrier == CarrierKind::Q0Fp16 {
                exact.into_iter().map(i64::from).sum::<i64>() as f64 * q_scale
            } else {
                max_per_q.iter().sum()
            };
            Ok((new_doc_ids[di], orig_doc_ids[di], sum))
        })
        .collect::<QuantResult<Vec<_>>>()?;

    scores.sort_unstable_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(scores)
}

/// Cross-check all 5 AVX2 SIMD kernels (when supported by host CPU) against exact `i64` scalar
/// reference on adversarial extremes (`±32767`, `±127`, `u5 ∈ [0,31]`, `u8 ∈ [0,255]`).
pub fn verify_avx2_vs_scalar_exact() -> QuantResult<()> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        let d = 128usize;
        let q_i16: Vec<i16> = (0..4 * d)
            .map(|i| match i % 5 {
                0 => 32767,
                1 => -32767,
                2 => ((i * 97) % 500) as i16 - 250,
                3 => 0,
                _ => -12345,
            })
            .collect();
        let a_i16: Vec<i16> = (0..d).map(|i| ((i * 53) % 200) as i16 - 100).collect();
        let r_i16 = unsafe {
            dot4_i16_avx2(
                &q_i16[0..d],
                &q_i16[d..2 * d],
                &q_i16[2 * d..3 * d],
                &q_i16[3 * d..4 * d],
                &a_i16,
            )
        };
        for k in 0..4 {
            let exp: i64 = q_i16[k * d..(k + 1) * d]
                .iter()
                .zip(&a_i16)
                .map(|(&x, &y)| i64::from(x) * i64::from(y))
                .sum();
            if i64::from(r_i16[k]) != exp {
                return Err(QuantError::VerificationFailed("dot4_i16_avx2 mismatch".into()));
            }
        }

        let q_i8: Vec<i8> = (0..4 * d)
            .map(|i| match i % 4 {
                0 => 127,
                1 => -127,
                2 => ((i * 37) % 255) as i8,
                _ => 0,
            })
            .map(|x| if x == -128 { -127 } else { x })
            .collect();
        let a_i8: Vec<i8> = (0..d)
            .map(|i| match i % 3 {
                0 => 127,
                1 => -127,
                _ => ((i * 19) % 127) as i8,
            })
            .collect();
        let r_i8 = unsafe {
            dot4_i8_i8_avx2(
                &q_i8[0..d],
                &q_i8[d..2 * d],
                &q_i8[2 * d..3 * d],
                &q_i8[3 * d..4 * d],
                &a_i8,
            )
        };
        for k in 0..4 {
            let exp: i64 = q_i8[k * d..(k + 1) * d]
                .iter()
                .zip(&a_i8)
                .map(|(&x, &y)| i64::from(x) * i64::from(y))
                .sum();
            if i64::from(r_i8[k]) != exp {
                return Err(QuantError::VerificationFailed("dot4_i8_i8_avx2 mismatch".into()));
            }
        }

        let a_u5: Vec<u8> = (0..d).map(|i| ((i * 7) % 32) as u8).collect();
        let r_u5 = unsafe {
            dot4_u5_i8_avx2(
                &q_i8[0..d],
                &q_i8[d..2 * d],
                &q_i8[2 * d..3 * d],
                &q_i8[3 * d..4 * d],
                &a_u5,
            )
        };
        for k in 0..4 {
            let exp: i64 = q_i8[k * d..(k + 1) * d]
                .iter()
                .zip(&a_u5)
                .map(|(&x, &y)| i64::from(x) * i64::from(y))
                .sum();
            if i64::from(r_u5[k]) != exp {
                return Err(QuantError::VerificationFailed("dot4_u5_i8_avx2 mismatch".into()));
            }
        }

        let a_u8: Vec<u8> = (0..d).map(|i| ((i * 13) % 256) as u8).collect();
        let r_u8 = unsafe {
            dot4_u8_i16_avx2(
                &q_i16[0..d],
                &q_i16[d..2 * d],
                &q_i16[2 * d..3 * d],
                &q_i16[3 * d..4 * d],
                &a_u8,
            )
        };
        for k in 0..4 {
            let exp: i64 = q_i16[k * d..(k + 1) * d]
                .iter()
                .zip(&a_u8)
                .map(|(&x, &y)| i64::from(x) * i64::from(y))
                .sum();
            if i64::from(r_u8[k]) != exp {
                return Err(QuantError::VerificationFailed("dot4_u8_i16_avx2 mismatch".into()));
            }
        }

        let r_i8_16 = unsafe {
            dot4_i8_i16_avx2(
                &q_i16[0..d],
                &q_i16[d..2 * d],
                &q_i16[2 * d..3 * d],
                &q_i16[3 * d..4 * d],
                &a_i8,
            )
        };
        for k in 0..4 {
            let exp: i64 = q_i16[k * d..(k + 1) * d]
                .iter()
                .zip(&a_i8)
                .map(|(&x, &y)| i64::from(x) * i64::from(y))
                .sum();
            if i64::from(r_i8_16[k]) != exp {
                return Err(QuantError::VerificationFailed(
                    "dot4_i8_i16_avx2 mismatch".into(),
                ));
            }
        }
    }
    Ok(())
}
