fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    // ONNX Runtime is a C++ library. Rust 1.90+ links x86_64 Linux with lld,
    // which does not search GCC's private directory, so `-lstdc++` fails even
    // when g++ is installed. Add that directory to the link search path.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }

    let Ok(output) = std::process::Command::new("g++")
        .arg("-print-file-name=libstdc++.so")
        .output()
    else {
        return;
    };
    if !output.status.success() {
        return;
    }

    let path = String::from_utf8_lossy(&output.stdout);
    let path = path.trim();
    // g++ prints the argument back unchanged when it cannot find the library.
    if path.is_empty() || path == "libstdc++.so" {
        return;
    }

    if let Some(dir) = std::path::Path::new(path).parent() {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
}
