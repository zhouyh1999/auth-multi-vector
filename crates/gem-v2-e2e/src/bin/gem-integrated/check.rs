use anyhow::{Context, Result, ensure};
use gem_core::{CompactQueryV3, QueryV3, compact_coordinates_v1, compact_fp16_v1};
use gem_search::{
    FixedSearchTraceV3,
    compact::{FixedMetricTablesV3, fixed_similarity_table_serial_v3, replay_fixed_search_v3},
};
use gem_v2_e2e::{V2QueryReceipt, publication::Publication};

/// Native search on the original index, serial inner products, and original FP16
/// rows. Neither the VO, slot permutation, nor committed witnesses supply scores.
pub struct Native {
    pub trace: FixedSearchTraceV3,
    pub ranked: Vec<(u32, i64)>,
}
impl Native {
    pub fn run(p: &Publication, q: &QueryV3) -> Result<Self> {
        let ix = &p.index;
        q.validate(ix.dimension)?;
        let qc = CompactQueryV3::new(q.clone())?;
        let coarse =
            fixed_similarity_table_serial_v3(&qc, &compact_coordinates_v1(&ix.coarse_centroids)?)?;
        let fine =
            fixed_similarity_table_serial_v3(&qc, &compact_coordinates_v1(&ix.fine_centroids)?)?;
        let nf = ix.fine_centroids.len() / ix.dimension as usize;
        let tables =
            FixedMetricTablesV3::from_complete_tables(&coarse, fine, nf, &qc, &ix.cluster_entries)?;
        let trace = replay_fixed_search_v3(ix, &ix.cluster_entries, &qc, &tables)?.trace;
        let mut ranked = vec![];
        for c in &trace.candidates {
            let raw = p.raw(c.doc_id)?;
            let matrix =
                fixed_similarity_table_serial_v3(&qc, &compact_fp16_v1(&raw.coordinate_bits)?)?;
            let score = matrix
                .chunks_exact(raw.token_count as usize)
                .map(|row| i64::from(*row.iter().max().unwrap()))
                .sum::<i64>();
            ranked.push((raw.doc_id, score));
        }
        ranked.sort_unstable_by_key(|&(id, s)| (std::cmp::Reverse(s), id));
        Ok(Self { trace, ranked })
    }
    pub fn check(&self, p: &Publication, r: &V2QueryReceipt, q: &QueryV3) -> Result<()> {
        let map = |u: &mut u32| -> Result<()> {
            *u = *p
                .owner
                .relabeled
                .new_to_orig
                .get(*u as usize)
                .context("invalid reachable ID")?;
            Ok(())
        };
        let mut t = r.trace.clone();
        for (_, u) in &mut t.queue_entries {
            map(u)?;
        }
        for node in t
            .compared
            .iter_mut()
            .chain(&mut t.candidates)
            .chain(&mut t.retained)
        {
            map(&mut node.doc_id)?;
        }
        for u in t
            .expanded
            .iter_mut()
            .chain(&mut t.membership_examined)
            .chain(&mut t.cluster_pruned)
        {
            map(u)?;
        }
        for s in &mut t.early_stops {
            map(&mut s.entry_doc_id)?;
            map(&mut s.doc_id)?;
        }
        ensure!(
            t == self.trace,
            "original and authenticated search traces differ"
        );
        ensure!(self.ranked.len() == r.ranked.len(), "ranked count mismatch");
        for (&(u, score), &(logical, id, s)) in self.ranked.iter().zip(&r.ranked) {
            let mut orig = logical;
            map(&mut orig)?;
            ensure!(
                u == id
                    && u == orig
                    && s.to_bits() == (score as f64 * ((1. / 32767.) * (1. / 32767.))).to_bits(),
                "original rank or score mismatch at {u}"
            );
        }
        ensure!(
            r.top_k == r.ranked[..r.ranked.len().min(q.params.k as usize)],
            "top-k mismatch"
        );
        Ok(())
    }
}
