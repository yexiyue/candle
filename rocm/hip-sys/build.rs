// Version parsing adapted from Qntology 70bb874. See rocm/NOTICE.
use std::{
    env,
    path::{Path, PathBuf},
};
fn hip_version(root: &Path) -> Option<(u32, u32)> {
    let text =
        std::fs::read_to_string(root.join("include").join("hip").join("hip_version.h")).ok()?;
    let (mut major, mut minor) = (None, None);
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if it.next() != Some("#define") {
            continue;
        }
        match (it.next(), it.next()) {
            (Some("HIP_VERSION_MAJOR"), Some(v)) => major = v.parse().ok(),
            (Some("HIP_VERSION_MINOR"), Some(v)) => minor = v.parse().ok(),
            _ => {}
        }
    }
    Some((major?, minor.unwrap_or(0)))
}
fn main() {
    for var in ["ROCM_PATH", "HIP_PATH", "CANDLE_ROCM_CHECK_ONLY"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    if env::var("CANDLE_ROCM_CHECK_ONLY").as_deref() == Ok("1") {
        println!("cargo:metadata_only=1");
        return;
    }
    // Keep ordinary Windows paths for clang. Verbatim paths returned by
    // canonicalize break its HIP include discovery.
    let root =
        PathBuf::from(env::var_os("ROCM_PATH").expect("ROCM_PATH must point to one HIP SDK"));
    assert!(root.is_absolute(), "ROCM_PATH must be absolute");
    if let Some(other) = env::var_os("HIP_PATH") {
        assert_eq!(
            root.canonicalize().expect("invalid ROCM_PATH"),
            PathBuf::from(other).canonicalize().unwrap(),
            "mixed HIP SDK roots"
        );
    }
    let (major, minor) = hip_version(&root).expect("missing hip_version.h");
    let lib = root.join("lib");
    let import = if env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows" {
        "amdhip64.lib"
    } else {
        "libamdhip64.so"
    };
    assert!(
        lib.join(import).is_file(),
        "missing HIP import library in {}",
        lib.display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        root.join("include/hip/hip_version.h").display()
    );
    println!("cargo:root={}", root.display());
    println!("cargo:version={major}.{minor}");
    println!(
        "cargo:track={}",
        if (major, minor) >= (7, 10) {
            "core"
        } else {
            "legacy"
        }
    );
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}
