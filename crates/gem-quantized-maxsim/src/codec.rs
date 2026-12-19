//! Pure-Rust lossless integer score-table codecs (`RawI32`, `PackedI16OrI32`, `ZigzagVarint`,
//! `PredictedVarint` using nearest-prior query token L2 parents).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{QuantError, QuantResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TableCodec {
    RawI32,
    PackedI16OrI32,
    ZigzagVarint,
    PredictedVarint,
}

impl Default for TableCodec {
    fn default() -> Self {
        Self::PredictedVarint
    }
}

/// Nearest-prior-query-token L2 predictor for score-table row decorrelation.
pub fn token_parents(q_coords: &[i32], m: usize, d: usize) -> Vec<Option<usize>> {
    let mut parents = vec![None; m];
    for i in 0..m {
        let row = &q_coords[i * d..(i + 1) * d];
        let mut best: i64 = row.iter().map(|&v| i64::from(v) * i64::from(v)).sum();
        for j in 0..i {
            let prev = &q_coords[j * d..(j + 1) * d];
            let dist: i64 = row
                .iter()
                .zip(prev)
                .map(|(&a, &b)| {
                    let diff = i64::from(a) - i64::from(b);
                    diff * diff
                })
                .sum();
            if dist < best {
                parents[i] = Some(j);
                best = dist;
            }
        }
    }
    parents
}

fn encode_varint_slice(vals: &[i32], prev: Option<&[i32]>) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for (j, &v) in vals.iter().enumerate() {
        let x = v.wrapping_sub(prev.map_or(0, |p| p[j]));
        let mut z = ((x as u32) << 1) ^ ((x >> 31) as u32);
        while z >= 0x80 {
            out.push(((z as u8) & 0x7f) | 0x80);
            z >>= 7;
        }
        out.push(z as u8);
    }
    out
}

fn decode_varint_into(mut src: &[u8], out: &mut [i32]) -> QuantResult<()> {
    for dst in out.iter_mut() {
        let mut z = 0u32;
        let mut shift = 0u32;
        loop {
            if src.is_empty() || shift >= 35 {
                return Err(QuantError::MalformedVo("truncated or overflow varint".into()));
            }
            let b = src[0];
            src = &src[1..];
            if (shift == 28 && b > 15) || (shift > 0 && b == 0) {
                return Err(QuantError::MalformedVo("noncanonical varint in score table".into()));
            }
            z |= u32::from(b & 0x7f) << shift;
            if b < 0x80 {
                break;
            }
            shift += 7;
        }
        *dst = ((z >> 1) as i32) ^ -((z & 1) as i32);
    }
    if !src.is_empty() {
        return Err(QuantError::MalformedVo("trailing varint bytes in score table".into()));
    }
    Ok(())
}

pub fn encode_score_table(
    table: &[i32],
    m: usize,
    parents: &[Option<usize>],
    codec: TableCodec,
) -> QuantResult<Vec<u8>> {
    if m == 0 || !table.len().is_multiple_of(m) || parents.len() != m {
        return Err(QuantError::MalformedVo(
            "invalid score table dimensions".into(),
        ));
    }
    let width = table.len() / m;
    match codec {
        TableCodec::RawI32 => {
            let mut out = Vec::with_capacity(table.len() * 4);
            for &v in table {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        TableCodec::PackedI16OrI32 => {
            let fits_i16 = table
                .par_iter()
                .all(|&v| v >= i32::from(i16::MIN) && v <= i32::from(i16::MAX));
            if fits_i16 {
                let mut out = Vec::with_capacity(1 + table.len() * 2);
                out.push(2u8);
                for &v in table {
                    out.extend_from_slice(&(v as i16).to_le_bytes());
                }
                Ok(out)
            } else {
                let mut out = Vec::with_capacity(1 + table.len() * 4);
                out.push(4u8);
                for &v in table {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
        }
        TableCodec::ZigzagVarint => {
            let row_bytes: Vec<Vec<u8>> = (0..m)
                .into_par_iter()
                .map(|i| encode_varint_slice(&table[i * width..(i + 1) * width], None))
                .collect();
            let total = m * 4 + row_bytes.iter().map(Vec::len).sum::<usize>();
            let mut out = Vec::with_capacity(total);
            for rb in row_bytes {
                out.extend_from_slice(&(rb.len() as u32).to_le_bytes());
                out.extend_from_slice(&rb);
            }
            Ok(out)
        }
        TableCodec::PredictedVarint => {
            let row_bytes: Vec<Vec<u8>> = (0..m)
                .into_par_iter()
                .map(|i| {
                    let prev = parents[i].map(|j| &table[j * width..(j + 1) * width]);
                    encode_varint_slice(&table[i * width..(i + 1) * width], prev)
                })
                .collect();
            let total = m * 4 + row_bytes.iter().map(Vec::len).sum::<usize>();
            let mut out = Vec::with_capacity(total);
            for rb in row_bytes {
                out.extend_from_slice(&(rb.len() as u32).to_le_bytes());
                out.extend_from_slice(&rb);
            }
            Ok(out)
        }
    }
}

pub fn decode_score_table(
    bytes: &[u8],
    m: usize,
    width: usize,
    parents: &[Option<usize>],
    codec: TableCodec,
) -> QuantResult<Vec<i32>> {
    if m == 0 || parents.len() != m {
        return Err(QuantError::MalformedVo("invalid decode table params".into()));
    }
    let total = m
        .checked_mul(width)
        .ok_or_else(|| QuantError::MalformedVo("table size overflow".into()))?;
    if width == 0 {
        if !bytes.is_empty() && !matches!(codec, TableCodec::PackedI16OrI32 | TableCodec::ZigzagVarint | TableCodec::PredictedVarint) {
            return Err(QuantError::MalformedVo("non-empty bytes for empty table".into()));
        }
    }
    match codec {
        TableCodec::RawI32 => {
            if bytes.len() != total * 4 {
                return Err(QuantError::MalformedVo("RawI32 length mismatch".into()));
            }
            let mut out = vec![0i32; total];
            if width > 0 {
                out.par_chunks_mut(width).enumerate().for_each(|(i, row)| {
                    let src = &bytes[i * width * 4..(i + 1) * width * 4];
                    for (d, b) in row.iter_mut().zip(src.chunks_exact(4)) {
                        *d = i32::from_le_bytes(b.try_into().unwrap());
                    }
                });
            }
            Ok(out)
        }
        TableCodec::PackedI16OrI32 => {
            if bytes.is_empty() {
                return Err(QuantError::MalformedVo("empty PackedI16OrI32 buffer".into()));
            }
            let mut out = vec![0i32; total];
            match bytes[0] {
                2 => {
                    if bytes.len() != 1 + total * 2 {
                        return Err(QuantError::MalformedVo("PackedI16 length mismatch".into()));
                    }
                    let data = &bytes[1..];
                    if width > 0 {
                        out.par_chunks_mut(width).enumerate().for_each(|(i, row)| {
                            let src = &data[i * width * 2..(i + 1) * width * 2];
                            for (d, b) in row.iter_mut().zip(src.chunks_exact(2)) {
                                *d = i32::from(i16::from_le_bytes(b.try_into().unwrap()));
                            }
                        });
                    }
                }
                4 => {
                    if bytes.len() != 1 + total * 4 {
                        return Err(QuantError::MalformedVo("PackedI32 length mismatch".into()));
                    }
                    let data = &bytes[1..];
                    if width > 0 {
                        out.par_chunks_mut(width).enumerate().for_each(|(i, row)| {
                            let src = &data[i * width * 4..(i + 1) * width * 4];
                            for (d, b) in row.iter_mut().zip(src.chunks_exact(4)) {
                                *d = i32::from_le_bytes(b.try_into().unwrap());
                            }
                        });
                    }
                }
                tag => {
                    return Err(QuantError::MalformedVo(format!(
                        "invalid PackedI16OrI32 tag {}",
                        tag
                    )));
                }
            }
            Ok(out)
        }
        TableCodec::ZigzagVarint | TableCodec::PredictedVarint => {
            let mut slices = Vec::with_capacity(m);
            let mut rest = bytes;
            for _ in 0..m {
                if rest.len() < 4 {
                    return Err(QuantError::MalformedVo("truncated row header".into()));
                }
                let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
                rest = &rest[4..];
                if rest.len() < len {
                    return Err(QuantError::MalformedVo("truncated varint row".into()));
                }
                slices.push(&rest[..len]);
                rest = &rest[len..];
            }
            if !rest.is_empty() {
                return Err(QuantError::MalformedVo(
                    "trailing bytes after varint rows".into(),
                ));
            }
            let mut out = vec![0i32; total];
            if width > 0 {
                out.par_chunks_mut(width)
                    .zip(slices)
                    .try_for_each(|(row, sl)| decode_varint_into(sl, row))?;
            } else {
                for sl in slices {
                    if !sl.is_empty() {
                        return Err(QuantError::MalformedVo("non-empty row for width 0".into()));
                    }
                }
            }
            if codec == TableCodec::PredictedVarint && width > 0 {
                for (i, &p) in parents.iter().enumerate() {
                    if let Some(j) = p {
                        let (prefix, rest_rows) = out.split_at_mut(i * width);
                        let parent_row = &prefix[j * width..(j + 1) * width];
                        for (x, &pv) in rest_rows[..width].iter_mut().zip(parent_row) {
                            *x = x.wrapping_add(pv);
                        }
                    }
                }
            }
            Ok(out)
        }
    }
}
