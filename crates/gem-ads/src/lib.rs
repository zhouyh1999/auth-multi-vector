#![forbid(unsafe_code)]

//! Unified Reachable-Only Graph Authenticated Data Structures (`gem-ads`) for GEM v2.
//!
//! `layout` computes independent cluster slots with stationary EP-biased
//! real-edge flux. The integrated path keeps search IDs in original order.
//! Legacy baselines also support global relabeling.
//!
//! Enforces the Reachable-Only ADS Rule (`AGENTS.md` §1), implements exact `W09_Fine_IDF_Jac`
//! undirected edge weighting + pluggable offline recursive bisection + physical relabeling
//! (0 B client global map, original directed adjacency preserved), and provides 8 unified ADS
//! schemes (`ProjFold`, `ProjDirectFold`, `CamSplit`, `CamDual`, `GlobalSplit`, `VirtualEpMest`,
//! `SingleRootMest`, `CamMest`) producing a `VerifiedGraphView` implementing `gem_search::SearchAccessV3`.

pub mod error;
pub mod fold;
pub mod hash;
pub mod layout;
pub use layout::{
    ClusterLayout, ClusterModel, CutPolicy, build_layout, build_layout_with_policy,
    inspect_cluster, inspect_cluster_with_policy,
};
pub mod mest;
pub mod mht;
pub mod partition;
pub mod payload;
pub mod reachable;
pub mod schemes;

pub use error::{AdsError, AdsResult};
pub use hash::{Hash, NIL, sha256_bytes, synthetic_rerank_digest};
pub use mest::{PtrTree, VirtualEpStats};
pub use mht::CompactMht;
pub use partition::{
    ExternalPartitionerKind, PartitionMode, UndirGraph, builtin_weighted_recursive_bisection,
    compute_order, compute_w09_weights, load_u32_order_file, midpoint_cut_weight,
    write_metis_graph, write_u32_order_file,
};
pub use payload::{AdsBill, ParsedAdsPayload, VerifiedGraphView, parse_ads_payload};
pub use reachable::{ReachableGraph, ReachableInput, RelabeledGraph};
pub use schemes::{AdsBuildStats, AdsIndex, AdsScheme, verify_ads_proof, verify_ads_vo};

#[cfg(test)]
mod tests;
