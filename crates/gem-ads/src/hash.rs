//! Domain-separated SHA-256 primitives, canonical varint/ZigZag codecs, and strict bitstreams.

use sha2::{Digest, Sha256};

use crate::error::{AdsError, AdsResult};

pub type Hash = [u8; 32];
pub const NIL: Hash = [0u8; 32];

// Domain separation tags (explicitly disjoint across tree types and node roles).
pub const TAG_SELF_TAIL: u32 = 0x1000_0001;
pub const TAG_PROJ_TAIL: u32 = 0x1000_0002;
pub const TAG_PROJ_LEAF: u32 = 0x1000_0003;
pub const TAG_SPLIT_JOIN: u32 = 0x1000_0004;
pub const TAG_CLUSTER_ROOT: u32 = 0x1000_0005;
pub const TAG_DUAL_TAIL: u32 = 0x1000_0006;
pub const TAG_DUAL_LEAF: u32 = 0x1000_0007;
pub const TAG_GLOBAL_ROOT: u32 = 0x1000_0008;
pub const TAG_GLOBAL_SPLIT_JOIN: u32 = 0x1000_0009;
pub const TAG_MEST_NODE: u32 = 0x4D45_5354;
pub const TAG_MEST_FLAT_JOIN: u32 = 0x4D45_5355;
pub const TAG_MEST_FLAT_TAIL: u32 = 0x4D45_5356;
pub const TAG_MEST_LEAF: u32 = 0x4D45_5357;
pub const TAG_CAM_MEST_ROOT: u32 = 0x4D45_5358;

#[inline(always)]
pub fn sha256_bytes(data: &[u8]) -> Hash {
    Sha256::digest(data).into()
}

#[inline(always)]
pub fn hash_node(tag: u32, left: &Hash, right: &Hash) -> Hash {
    let mut buf = [0u8; 80];
    buf[0..12].copy_from_slice(b"gem.v2.node!");
    buf[12..16].copy_from_slice(&tag.to_le_bytes());
    buf[16..48].copy_from_slice(left);
    buf[48..80].copy_from_slice(right);
    sha256_bytes(&buf)
}

/// R4 tree domains are independent of leaf tags and heap positions.
#[inline]
pub(crate) fn hash_tree_node(top: bool, position: u32, left: &Hash, right: &Hash) -> Hash {
    let mut h = Sha256::new();
    h.update(if top {
        b"gem.r4.top!!"
    } else {
        b"gem.r4.local"
    });
    h.update(position.to_le_bytes());
    h.update(left);
    h.update(right);
    h.finalize().into()
}

/// Eq. (15). A real empty cluster has a header. Padding has no header.
pub fn hash_cluster_header(cid: u32, entry: Option<u32>, post: &Hash, root: &Hash) -> Hash {
    let mut h = Sha256::new();
    h.update(b"gem.r4.cluster");
    h.update(cid.to_le_bytes());
    h.update([u8::from(entry.is_some())]);
    h.update(entry.unwrap_or(u32::MAX).to_le_bytes());
    h.update(post);
    h.update(root);
    h.finalize().into()
}

#[inline(always)]
pub fn hash_posting(cid: u32, docs: &[u32], scratch: &mut Vec<u8>) -> Hash {
    scratch.clear();
    scratch.extend_from_slice(b"gem.v2.post.v1");
    scratch.extend_from_slice(&cid.to_le_bytes());
    scratch.extend_from_slice(&(docs.len() as u32).to_le_bytes());
    for &u in docs {
        scratch.extend_from_slice(&u.to_le_bytes());
    }
    sha256_bytes(scratch)
}

#[inline(always)]
pub fn hash_score(doc_id: u32, unique_codes: &[u32], scratch: &mut Vec<u8>) -> Hash {
    scratch.clear();
    scratch.extend_from_slice(b"gem.v2.score.v1");
    scratch.extend_from_slice(&doc_id.to_le_bytes());
    scratch.extend_from_slice(&(unique_codes.len() as u32).to_le_bytes());
    for &c in unique_codes {
        scratch.extend_from_slice(&c.to_le_bytes());
    }
    sha256_bytes(scratch)
}

#[inline(always)]
pub fn hash_adj(doc_id: u32, adj: &[u32], scratch: &mut Vec<u8>) -> Hash {
    scratch.clear();
    scratch.extend_from_slice(b"gem.v2.adj.v1");
    scratch.extend_from_slice(&doc_id.to_le_bytes());
    scratch.extend_from_slice(&(adj.len() as u32).to_le_bytes());
    for &v in adj {
        scratch.extend_from_slice(&v.to_le_bytes());
    }
    sha256_bytes(scratch)
}

#[inline(always)]
pub fn hash_dual_nleaf(nbr_id: u32, s_nbr: &Hash) -> Hash {
    let mut buf = [0u8; 48];
    buf[0..12].copy_from_slice(b"gem.v2.nlf1!");
    buf[12..16].copy_from_slice(&nbr_id.to_le_bytes());
    buf[16..48].copy_from_slice(s_nbr);
    sha256_bytes(&buf)
}

#[inline(always)]
pub fn hash_flat_nbrs(doc_id: u32, uniq_nbrs: &[(u32, Hash)], scratch: &mut Vec<u8>) -> Hash {
    scratch.clear();
    scratch.extend_from_slice(b"gem.v2.flat.v1");
    scratch.extend_from_slice(&doc_id.to_le_bytes());
    scratch.extend_from_slice(&(uniq_nbrs.len() as u32).to_le_bytes());
    for &(v, ref sv) in uniq_nbrs {
        scratch.extend_from_slice(&v.to_le_bytes());
        scratch.extend_from_slice(sv);
    }
    sha256_bytes(scratch)
}

#[inline(always)]
pub fn leaf_mest_flat(s_u: &Hash, a_u: &Hash, r_u: &Hash, h_flat: &Hash) -> Hash {
    hash_node(
        TAG_MEST_LEAF,
        s_u,
        &hash_node(
            TAG_MEST_FLAT_JOIN,
            a_u,
            &hash_node(TAG_MEST_FLAT_TAIL, r_u, h_flat),
        ),
    )
}

#[inline(always)]
pub fn hash_proj_b(
    cid: u32,
    u: u32,
    adj: &[u32],
    cl_tag: &[u32],
    cl_ep: u32,
    s_h: &[Hash],
    scratch: &mut Vec<u8>,
    qbuf: &mut Vec<u32>,
) -> Hash {
    qbuf.clear();
    for &v in adj {
        if cl_tag[v as usize] == cl_ep {
            qbuf.push(v);
        }
    }
    scratch.clear();
    scratch.extend_from_slice(b"gem.r4.group");
    scratch.extend_from_slice(&cid.to_le_bytes());
    scratch.extend_from_slice(&u.to_le_bytes());
    scratch.extend_from_slice(&(qbuf.len() as u32).to_le_bytes());
    for &v in qbuf.iter() {
        scratch.extend_from_slice(&v.to_le_bytes());
        scratch.extend_from_slice(&s_h[v as usize]);
    }
    sha256_bytes(scratch)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn hash_proj_direct_tail(
    cid: u32,
    u: u32,
    a_u: &Hash,
    r_u: &Hash,
    adj: &[u32],
    cl_tag: &[u32],
    cl_ep: u32,
    s_h: &[Hash],
    scratch: &mut Vec<u8>,
    qbuf: &mut Vec<u32>,
) -> Hash {
    qbuf.clear();
    for &v in adj {
        if cl_tag[v as usize] == cl_ep {
            qbuf.push(v);
        }
    }
    scratch.clear();
    scratch.extend_from_slice(b"gem.v2.projd.v1");
    scratch.extend_from_slice(&cid.to_le_bytes());
    scratch.extend_from_slice(&u.to_le_bytes());
    scratch.extend_from_slice(a_u);
    scratch.extend_from_slice(r_u);
    scratch.extend_from_slice(&(qbuf.len() as u32).to_le_bytes());
    for &v in qbuf.iter() {
        scratch.extend_from_slice(&s_h[v as usize]);
    }
    sha256_bytes(scratch)
}

/// Deterministic placeholder rerank commitment for standalone ADS benchmarks / unit tests
/// when no quantized vector payload is attached.
pub fn synthetic_rerank_digest(orig_doc_id: u32, token_count: u16) -> Hash {
    let mut buf = [0u8; 24];
    buf[0..18].copy_from_slice(b"gem.v2.rerank.syn!");
    buf[18..22].copy_from_slice(&orig_doc_id.to_le_bytes());
    buf[22..24].copy_from_slice(&token_count.to_le_bytes());
    sha256_bytes(&buf)
}

// =========================================================================
// Canonical Varint, Source-Relative ZigZag, and Hash I/O
// =========================================================================

#[inline(always)]
pub fn put_varint(buf: &mut Vec<u8>, mut x: u32) {
    while x >= 128 {
        buf.push(((x as u8) & 0x7f) | 0x80);
        x >>= 7;
    }
    buf.push(x as u8);
}

#[inline(always)]
pub fn get_varint(buf: &[u8], pos: &mut usize) -> AdsResult<u32> {
    let mut x = 0u32;
    let mut sh = 0u32;
    loop {
        if *pos >= buf.len() || sh >= 35 {
            return Err(AdsError::MalformedProof("varint eof or overflow".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        if (sh == 28 && b > 15) || (sh > 0 && b == 0) {
            return Err(AdsError::MalformedProof("noncanonical varint".into()));
        }
        x |= ((b & 0x7f) as u32) << sh;
        if (b & 0x80) == 0 {
            return Ok(x);
        }
        sh += 7;
    }
}

#[inline(always)]
pub fn put_varint64(buf: &mut Vec<u8>, mut x: u64) {
    while x >= 128 {
        buf.push(((x as u8) & 0x7f) | 0x80);
        x >>= 7;
    }
    buf.push(x as u8);
}

#[inline(always)]
pub fn get_varint64(buf: &[u8], pos: &mut usize) -> AdsResult<u64> {
    let mut x = 0u64;
    let mut sh = 0u32;
    loop {
        if *pos >= buf.len() || sh >= 70 {
            return Err(AdsError::MalformedProof("varint64 eof or overflow".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        if (sh == 63 && b > 1) || (sh > 0 && b == 0) {
            return Err(AdsError::MalformedProof("noncanonical varint64".into()));
        }
        x |= ((b & 0x7f) as u64) << sh;
        if (b & 0x80) == 0 {
            return Ok(x);
        }
        sh += 7;
    }
}

#[inline(always)]
pub fn put_zigzag(buf: &mut Vec<u8>, diff: i64) {
    let u = ((diff << 1) ^ (diff >> 63)) as u64;
    put_varint64(buf, u);
}

#[inline(always)]
pub fn get_zigzag(buf: &[u8], pos: &mut usize) -> AdsResult<i64> {
    let u = get_varint64(buf, pos)?;
    Ok(((u >> 1) as i64) ^ (-((u & 1) as i64)))
}

#[inline(always)]
pub fn put_hash(buf: &mut Vec<u8>, h: &Hash) {
    buf.extend_from_slice(h);
}

#[inline(always)]
pub fn get_hash(buf: &[u8], pos: &mut usize) -> AdsResult<Hash> {
    if *pos + 32 > buf.len() {
        return Err(AdsError::MalformedProof("unexpected eof reading hash".into()));
    }
    let mut h = [0u8; 32];
    h.copy_from_slice(&buf[*pos..*pos + 32]);
    *pos += 32;
    Ok(h)
}

// =========================================================================
// LSB-First Bitstream Writer / Reader (Strict Zero Trailing Bits)
// =========================================================================

#[derive(Default)]
pub struct BitWriter {
    pub bytes: Vec<u8>,
    pub nbits: usize,
}

impl BitWriter {
    pub fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(1024),
            nbits: 0,
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.nbits = 0;
    }

    #[inline(always)]
    pub fn push(&mut self, bit: bool) {
        let bi = self.nbits & 7;
        if bi == 0 {
            self.bytes.push(0);
        }
        if bit {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1u8 << bi;
        }
        self.nbits += 1;
    }

    #[inline(always)]
    pub fn flush_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.bytes);
    }
}

pub struct BitReader<'a> {
    buf: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(buf: &'a [u8], pos: &mut usize, total_bits: usize) -> AdsResult<Self> {
        let nbytes = total_bits.div_ceil(8);
        if *pos + nbytes > buf.len() {
            return Err(AdsError::MalformedProof("meta bitmap eof".into()));
        }
        let slice = &buf[*pos..*pos + nbytes];
        let rem = total_bits & 7;
        if rem != 0 {
            let mask = !((1u8 << rem) - 1);
            if (slice[nbytes - 1] & mask) != 0 {
                return Err(AdsError::MalformedProof(
                    "nonzero trailing bitmap bits".into(),
                ));
            }
        }
        *pos += nbytes;
        Ok(Self {
            buf: slice,
            bit_pos: 0,
            total_bits,
        })
    }

    #[inline(always)]
    pub fn next_bit(&mut self) -> AdsResult<bool> {
        if self.bit_pos >= self.total_bits {
            return Err(AdsError::MalformedProof("bitmap overrun".into()));
        }
        let b = (self.buf[self.bit_pos >> 3] >> (self.bit_pos & 7)) & 1;
        self.bit_pos += 1;
        Ok(b != 0)
    }

    #[inline(always)]
    pub fn finish(&self) -> AdsResult<()> {
        if self.bit_pos != self.total_bits {
            return Err(AdsError::MalformedProof("bitmap unconsumed".into()));
        }
        Ok(())
    }
}
