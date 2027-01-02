// SPDX-License-Identifier: MIT
//! Anamnesis v2 Pointer Architecture — Safe Rust prototype built directly on standalone `fovea-kv`.

pub mod autobrane_tap;
pub mod bank;
pub mod bank_v2;
pub mod bm25;
pub mod coherency;
mod dense;
pub mod engine;
pub mod error;
pub mod gc;
pub mod hash;
pub mod index;
pub mod jepa;
pub mod jepa_v5;
pub mod packs;
pub mod paginate;
pub mod pointer;
pub mod posix_io;
pub mod query;
mod research;
pub use research::*;
pub mod rosetta;
mod saturation;
pub mod semantic;
pub mod sqlite_store;
pub mod telemetry;
mod temporal;
pub mod tiers;
pub mod viewport;

pub use fovea_kv;

pub use autobrane_tap::DEFAULT_TAP_DGRAM_SOCKET;
pub use bank::{
    default_bank_path, default_sessions_dir, find_relocated_file_in_scope,
    find_relocated_file_in_scope_counted, format_session_jsonl_turn,
    format_session_jsonl_turn_strict, validate_bank_id, Bank, BankEdge, BankKind, BankNode,
    BankPointer, EdgeMode, LeafPlacementScore, PlacementFit,
    PlacementReport, PlacementVerdict, ResolvedBankView, SyncReport, BANK_APP_ID,
    BANK_DEFAULT_FILENAME, BANK_MAX_FILE_CAP, BANK_RELOCATE_MAX_ENTRIES, BANK_USER_VERSION,
    BANK_USER_VERSION_V1,
};
pub use bank_v2::{
    build_basins_online, build_verified_bridges, calibrate_cone, compass_hub_bias_4kib,
    compute_csls_hub_bias, compute_delta_w, decode_u16_f16_bytes_strict, in_degree_gini,
    key_a2_jaccard, score_wide_net_additive, sub_anchor_maxsim, BankBasin, BankBridge,
    BankDocInput, BankRuntimeIndex, BankV2Stats, BasinStatus, BridgeGate, BridgeSrcType,
    ConeStats, PointerBasinEdge, WideNetCandidate, WideNetHit, BANK_V2_WPK_DIM,
    BANK_V2_WPK_F16_BYTES,
};
pub use jepa_v5::{
    default_models_dir, discover_jepa_v5, discover_jepa_v5_or_bundled, load_bundled_jepa_v5,
    provision_bundled_jepa_v5, to_wpk256_unit, JepaV5Precision, JepaV5Projector,
    BUNDLED_JEPA_V5_F32_BYTES, JEPA_V5_F16_BYTES, JEPA_V5_F32_BYTES, JEPA_V5_MAGIC,
    SEALED_JEPA_V5_F16_SHA256, SEALED_JEPA_V5_F32_SHA256,
};
pub use rosetta::{
    cholesky_factor, cholesky_solve, cholesky_solve_from_factor, decode_hub_anchors_f16_bytes,
    discover_passport, discover_passport_any, fit_rosetta_v2, jacobi_symmetric_eigen,
    load_hub_anchors_f16, load_public_anchors, model_fingerprint_hex, orthogonal_polar_factor,
    output_span_energy, passport_filename, pivoted_cholesky_rank_and_span,
    polar_semi_orthogonalize, public_anchors_sha256, receipt_passes_gate, save_passport_f16,
    save_passport_v2_f16, solve_dual_ridge, solve_procrustes, solve_ridge,
    CoralTransform, HUB_ANCHORS_DIM, HUB_ANCHORS_F16_BYTES, ROSETTA_GATE_FULL_FIT_MIN,
    ROSETTA_GATE_MIN_MARGIN, ROSETTA_GATE_MIN_RANK, ROSETTA_GATE_MIN_SPAN_ENERGY,
    ROSETTA_GATE_MIN_TOP1, ROSETTA_LAMBDA_GRID,
};
pub use telemetry::{default_state_telemetry_path, StateReadRecord, StateTelemetryLog};
pub use bm25::{Bm25Config, Bm25Index, Bm25Sidecar, RrfConfig};
pub use coherency::{check_coherency, summarize_latencies_us, CoherencyStatus, LatencySummary};
pub use dense::{
    maxsim_scores, LiveAnchorBank, RealizedAlias, RealizedConceptSidecar, SubAnchorSidecar,
    MAX_LIVE_SUB_ANCHORS,
};
pub use engine::{
    AnamnesisV2Engine, EngineConfig, GazeReinforcement, RecallOutcome, RefreshResult, WakeupTier,
};
pub type AnamnesisEngine<B = LlamaFoveaBackend> = AnamnesisV2Engine<B>;

pub mod backend;
pub use backend::{FoveaBackend, BackendCapabilities, OpticalFocus, CBackendAdapter, LlamaFoveaBackend};
pub use error::{Error, Result};
pub use gc::{
    gc_sweep, promote_to_pinned_clipping, prune_unreferenced_clippings, tombstone_pointer,
    EphemeralPolicy, GcStats, TombstoneEffect,
};
pub use hash::{
    crc32_ieee, crc32_ieee_parts, f16_to_f32, f32_to_f16, hex_decode_32, hex_encode, sha256_bytes,
    sha256_parts,
};
pub use index::{PointerIndex, SearchHit, ANMP_HEADER_BYTES, ANMP_MAGIC, ANMP_VERSION};
pub use jepa::{
    lex_gated_hybrid_scores, JepaProjector, ANMJ_DTYPE_BF16, ANMJ_DTYPE_F32, ANMJ_HEADER_BYTES,
    ANMJ_MAGIC, ANMJ_VERSION, DETERMINISTIC_PROJECTOR_FP, LEX_GATED_ALPHA, LEX_GATED_TAU,
};
pub use packs::{
    MountedPack, MultiPackIndex, PackCard, PackCatalog, PackHit, PackPointerId, PackSpec,
    RealizedAliasSidecar,
};
pub use paginate::{
    compute_line_span, compute_z_scores, format_framed_viewport,
    format_framed_viewport_with_lines, format_viewport_header, format_viewport_header_with_lines,
    is_abstention_response, is_refusal_answer, run_direct_paging, select_direct_candidates,
    snap_span_to_utf8_boundaries, ChunkPosition, ClosenessTier, DirectPagingCandidate,
    DirectPagingConfig, DirectPagingHop, DirectPagingOutcome, LineSpan, PagedSearchResult,
    PaginateDecision, PaginatePolicy, PaginateStepKind, PaginateStepOutcome, Paginator,
    SelectedDirectCandidate, StopReason, TabCursor, ViewportHeaderStyle, ViewportTabSet,
    DEFAULT_COLD_GAZE_THRESHOLD, DEFAULT_DIRECT_MAX_HOPS, DEFAULT_DIRECT_MIN_Z,
    DEFAULT_MAX_PAGINATE_HOPS, DEFAULT_MAX_TAB_HISTORY, DEFAULT_MAX_VIEWPORT_TABS,
    HARD_MAX_PAGINATE_HOPS, MAX_SEARCH_PAGE_SIZE,
};
pub use pointer::{
    encode_pinned_clipping_blob, format_memory_page, parse_pinned_clipping, resolve_source_live,
    ArtifactLifecycle, BirthRole, MountMode, ParsedClippingBlob, PointerId, PointerRecord,
    PointerState, ResolvedSource, SourceRef, CLIPPING_MAGIC,
};
pub use posix_io::{
    count_open_nvidia_fds, normalize_rel_path, path_to_strict_utf8, validate_bare_filename,
    validate_rel_path, RootPolicy, StatHint, ROOT_CLIPPINGS, ROOT_EPHEMERAL, ROOT_INDEX, ROOT_REPO,
    ROOT_STATE_DB, ROOT_WARM_CACHE, ROOT_WORKSPACE,
};
pub use query::split_compound_query;
pub use saturation::{
    DenseHit, GateOptions, GateRegime, GateTrace, ResearchGateOptions, RetrievalRegime,
    SaturatedHit, SaturationGateConfig, TracedSaturatedHit,
};
pub use semantic::{
    extract_key_a2, hash_term_64, jepa512_cosine, key_a2_similarity, project_wsig_to_jepa512,
    text_to_jepa512_sketch, JepaSourceTag, JEPA_DIM, KEY_A2_MAX_TERMS,
};
pub use sqlite_store::{format_turn_window, SessionTurn, StateDb};
pub use temporal::{Revision, SupersessionPlan, TemporalLineage};
pub use tiers::{TierAccounting, TierPolicy, WarmCacheManager, WarmEntryInfo, MAX_CKVP_READ_BYTES};

pub use viewport::{
    AnchorLocator, MaterializedViewport, ViewportAction, ViewportConfig, ViewportFlank,
    ViewportState, MAX_VIEWPORT_BYTES,
};

mod void;
pub mod wpk;
pub use packs::{PackSearchOptions, WpkPackCard};
pub use void::{EpistemicVoidSignal, VoidGatePolicy, DEFAULT_HEURISTIC_VOID_THRESHOLD};
pub use wpk::{
    cosine_f16, cosine_i8, ProcrustesMap, RosettaGateReceipt, RosettaMapV2, RosettaPassport,
    WeightFormat, WpkBasis, WpkCentroid, WpkQuantI8, ANMX_V2_MAGIC,
};

pub mod mount_policy;
pub mod optical_diff;
pub use mount_policy::*;
pub use optical_diff::{optical_diff, DiffConfig, OpticalDiff};
