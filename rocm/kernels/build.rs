use std::{env, fs, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=../../candle-kernels/src/tts.cuh");
    println!("cargo:rerun-if-env-changed=CANDLE_ROCM_ARCHS");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let check = env::var_os("DEP_AMDHIP64_METADATA_ONLY").is_some();
    let targets = if check {
        "none".into()
    } else {
        env::var("CANDLE_ROCM_ARCHS")
            .expect("set explicit comma-separated gfx targets, e.g. gfx1100,gfx1201")
    };
    println!("cargo:rustc-env=CANDLE_ROCM_ARCHS={targets}");
    for (name, key) in [("TRACK", "TRACK"), ("BUILD_HIP_VERSION", "VERSION")] {
        println!(
            "cargo:rustc-env=CANDLE_ROCM_{name}={}",
            env::var(format!("DEP_AMDHIP64_{key}")).unwrap_or_else(|_| "none".into())
        );
    }
    for file in fs::read_dir("src").unwrap() {
        let file = file.unwrap().path();
        if file.extension().and_then(|s| s.to_str()) != Some("hip") {
            continue;
        }
        let dest = out.join(file.with_extension("co").file_name().unwrap());
        if check {
            fs::write(dest, []).unwrap();
            continue;
        }
        let root = PathBuf::from(env::var_os("DEP_AMDHIP64_ROOT").unwrap());
        let compiler = ["bin/clang++", "llvm/bin/clang++", "lib/llvm/bin/clang++"]
            .iter()
            .map(|p| root.join(format!("{p}{}", env::consts::EXE_SUFFIX)))
            .find(|p| p.is_file())
            .expect("HIP clang++ not found under ROCM_PATH");
        let mut cmd = Command::new(compiler);
        cmd.env("HIP_PATH", &root)
            .args(["-x", "hip", "--cuda-device-only", "-O3", "-std=c++17"])
            .arg(format!("--rocm-path={}", root.display()));
        // Core SDK keeps the bitcode under LLVM, outside clang's default
        // search relative to --rocm-path. Leave legacy SDK discovery intact.
        let bitcode = root.join("lib/llvm/amdgcn/bitcode");
        if bitcode.join("ocml.bc").is_file() {
            cmd.arg(format!("--rocm-device-lib-path={}", bitcode.display()));
        }
        for arch in targets.split(',') {
            assert!(
                arch.starts_with("gfx")
                    && arch.len() > 3
                    && arch[3..].bytes().all(|b| b.is_ascii_hexdigit()),
                "invalid gfx target"
            );
            cmd.arg(format!("--offload-arch={arch}"));
        }
        // Newer HIP drivers can produce a host object for multi-arch builds.
        // Accept only images that hipModuleLoadData can consume.
        let valid = || {
            let Ok(bytes) = fs::read(&dest) else {
                return false;
            };
            bytes.starts_with(b"__CLANG_OFFLOAD_BUNDLE__")
                || bytes.starts_with(b"CCOB")
                || bytes.starts_with(b"\x7fELF")
        };
        let status = cmd
            .arg(file)
            .arg("-o")
            .arg(&dest)
            .status()
            .expect("HIP compiler failed to start");
        if !status.success() || !valid() {
            let status = cmd
                .arg("--no-offload-new-driver")
                .status()
                .expect("HIP compiler retry failed");
            assert!(
                status.success() && valid(),
                "HIP compiler did not emit a loadable code object for {}",
                dest.display()
            );
        }
    }
}
