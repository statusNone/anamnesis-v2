// SPDX-License-Identifier: MIT
use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = match env::var("CARGO_MANIFEST_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => return,
    };
    let lib_dir = match env::var("FOVEA_KV_LIB_DIR") {
        Ok(d) if !d.trim().is_empty() => PathBuf::from(d),
        _ => manifest_dir.join("build"),
    };
    println!("cargo:rerun-if-env-changed=FOVEA_KV_LIB_DIR");
    println!("cargo:rerun-if-changed={}", lib_dir.join("libfovea_kv.so").display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=sqlite3");
}
