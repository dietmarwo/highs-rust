//! Compiles the oracle shims against the pinned upstream HiGHS sources with
//! the compiler flags of the reference build.
//!
//! The generated `HConfig.h` comes from `reference/build-<variant>`, written
//! by `tools/build_reference.sh <variant> configure-only`. The variant is
//! `int64` with the `highsint64` feature, else `int32`.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.join("../..").canonicalize().unwrap();
    let width = if std::env::var("CARGO_FEATURE_HIGHSINT64").is_ok() { "int64" } else { "int32" };
    // The `zlib` feature selects the reference built with ZLIB=ON.
    let variant_owned =
        if std::env::var("CARGO_FEATURE_ZLIB").is_ok() { format!("{width}-zlib") } else { width.to_string() };
    let variant = variant_owned.as_str();
    let upstream = root.join("upstream/HiGHS");
    let highs_src = upstream.join("highs");
    let hconfig_dir = root.join(format!("reference/build-{variant}"));
    let hconfig = hconfig_dir.join("HConfig.h");
    if !hconfig.exists() {
        panic!(
            "{} not found: run `tools/build_reference.sh {variant} configure-only` first",
            hconfig.display()
        );
    }

    // The oracle must be the pinned commit: compare with upstream.lock.
    let lock = std::fs::read_to_string(root.join("upstream.lock")).expect("upstream.lock");
    let pinned = lock
        .lines()
        .find_map(|l| l.strip_prefix("commit = "))
        .map(|s| s.trim_matches('"').to_string())
        .expect("commit in upstream.lock");
    let head = Command::new("git")
        .args(["-C", upstream.to_str().unwrap(), "rev-parse", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if head != pinned {
        panic!("upstream/HiGHS is at {head}, but upstream.lock pins {pinned}");
    }
    let hconfig_text = std::fs::read_to_string(&hconfig).unwrap();
    if !hconfig_text.contains(&format!("HIGHS_GITHASH \"{}\"", &pinned[..10])) {
        panic!("{} was generated for a different commit", hconfig.display());
    }
    println!("cargo:rustc-env=HIGHS_ORACLE_COMMIT={pinned}");
    println!("cargo:rustc-env=HIGHS_ORACLE_VARIANT={variant}");

    // Flags of the reference build (reference/build-*/highs/CMakeFiles/
    // highs.dir/flags.make): -std=c++11 -O3 -DNDEBUG -ffp-contract=off
    // -mpopcnt. LTO and -fPIC do not change arithmetic.
    let mut b = cc::Build::new();
    b.cpp(true)
        .compiler("g++")
        .std("c++11")
        .opt_level(3)
        .define("NDEBUG", None)
        .flag("-ffp-contract=off")
        .flag("-mpopcnt")
        .flag("-fno-fast-math")
        .warnings(false)
        .include(&hconfig_dir)
        .include(&highs_src)
        .include(upstream.join("extern"))
        .file(manifest.join("shim/phase1.cpp"))
        .file(manifest.join("shim/phase2.cpp"))
        .file(manifest.join("shim/phase2_whitebox.cpp"))
        // upstream sources of the ported layers (unchanged)
        .file(highs_src.join("util/HighsHash.cpp"))
        .file(highs_src.join("util/HighsSort.cpp"))
        .file(highs_src.join("util/HSet.cpp"))
        .file(highs_src.join("util/stringutil.cpp"))
        .file(highs_src.join("util/HighsLinearSumBounds.cpp"));
    b.compile("highs_oracle_shim");

    // Phase 3 onwards: shims that call into the reference library itself.
    let lib_dir = root.join(format!("reference/install-{variant}/lib"));
    if !lib_dir.join("libhighs.so").exists() {
        panic!("{} not found: run `tools/build_reference.sh {variant}`", lib_dir.display());
    }
    let mut b3 = cc::Build::new();
    b3.cpp(true)
        .compiler("g++")
        .std("c++11")
        .opt_level(2)
        .define("NDEBUG", None)
        .flag("-ffp-contract=off")
        .warnings(false)
        .include(&hconfig_dir)
        .include(&highs_src)
        .include(upstream.join("extern"))
        .file(manifest.join("shim/phase3.cpp"))
        .file(manifest.join("shim/phase4.cpp"))
        .file(manifest.join("shim/phase5.cpp"))
        .file(manifest.join("shim/phase6.cpp"))
        .file(manifest.join("shim/phase7.cpp"))
        .file(manifest.join("shim/phase7f.cpp"))
        .file(manifest.join("shim/phase8.cpp"))
        .file(manifest.join("shim/phase9a.cpp"))
        .file(manifest.join("shim/phase9b.cpp"))
        .file(manifest.join("shim/phase11a.cpp"))
        .file(manifest.join("shim/phase10a.cpp"))
        .file(manifest.join("shim/phase10b.cpp"))
        .file(manifest.join("shim/phase11b.cpp"));
    if std::env::var("CARGO_FEATURE_ZLIB").is_ok() {
        b3.define("ORACLE_ZLIB", None);
    }
    b3.compile("highs_oracle_lib_shim");
    if std::env::var("CARGO_FEATURE_ZLIB").is_ok() {
        println!("cargo:rustc-link-lib=dylib=z");
    }
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=highs");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());

    println!("cargo:rerun-if-changed=shim");
    println!("cargo:rerun-if-changed={}", hconfig.display());
    println!("cargo:rerun-if-changed={}", root.join("upstream.lock").display());
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_HIGHSINT64");
}
