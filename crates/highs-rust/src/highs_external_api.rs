//! Port of `highs/HighsExternalApi.h`, `HighsExternalApi.cpp` and
//! `HighsExternalDeps.h`/`.cpp`, as far as the ported code asks them:
//! `HighsExternalApi::isAvailable<Features...>()`.
//!
//! The original reports a feature as available when the record of its
//! family says it is enabled. The `highs` family (pdqsort, zstr, zlib, CUDA)
//! is compiled into the library; the `extras` family (AMD, BLAS, METIS,
//! RCM, QDLDL: together `hipo`) lives in the optional extras library, which
//! `tryLoad` looks for at the first call. The reference library is built
//! without HiPO (`HIPO` undefined, `HIGHS_SHARED_EXTRAS_LIBRARY` defined):
//! whether or not its extras library is found, every extras feature is
//! unavailable, and the Phase 8 gate checks this through the shim. The
//! port has no extras library.
//!
//! The load status (`getLoadStatus`) and the notices depend on the
//! installation (H20) and are not ported.

/// A feature of `HighsExtras` (`HighsExternalDeps.h`,
/// `HighsExtrasExternalDeps.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighsExtrasFeature {
    // highs_family
    Pdqsort,
    Zstr,
    Zlib,
    Cuda,
    // extras_family
    Amd,
    Blas,
    Metis,
    Rcm,
    Qdldl,
}

/// `HighsExtras::hipo = require<amd, blas, metis, rcm, qdldl>`.
pub const HIPO: [HighsExtrasFeature; 5] =
    [HighsExtrasFeature::Amd, HighsExtrasFeature::Blas, HighsExtrasFeature::Metis, HighsExtrasFeature::Rcm, HighsExtrasFeature::Qdldl];

/// `HighsExternalApi`.
pub struct HighsExternalApi;

impl HighsExternalApi {
    /// `feature_ops<Feature>::is_available()`: the feature's record says it
    /// is enabled (`highs_family_info_`; for the extras family, the extras
    /// library's records, absent or disabled in the reference build).
    pub fn feature_is_available(feature: HighsExtrasFeature) -> bool {
        match feature {
            HighsExtrasFeature::Pdqsort => true,
            // __zlib_enabled
            HighsExtrasFeature::Zstr | HighsExtrasFeature::Zlib => cfg!(feature = "zlib"),
            // __cuda_enabled
            HighsExtrasFeature::Cuda => false,
            // __hipo_enabled in the extras library
            HighsExtrasFeature::Amd
            | HighsExtrasFeature::Blas
            | HighsExtrasFeature::Metis
            | HighsExtrasFeature::Rcm
            | HighsExtrasFeature::Qdldl => false,
        }
    }

    /// `isAvailable<Features...>()`: all of them are available.
    pub fn is_available(features: &[HighsExtrasFeature]) -> bool {
        features.iter().all(|&f| Self::feature_is_available(f))
    }

    /// `isAvailable<HighsExtras::hipo>()`.
    pub fn is_available_hipo() -> bool {
        Self::is_available(&HIPO)
    }
}
