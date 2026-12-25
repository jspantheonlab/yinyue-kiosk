// Link against the OpenVINO GenAI release archive (also holds the matching OpenVINO runtime):
// Linux: third_party/ov (RPATH to it; $ORIGIN/lib for the app bundle);
// Windows: OPENVINO_INSTALL_DIR = the Windows archive (import libs in runtime/lib/intel64/Release; the DLLs go next to the exe);
// macOS: the macOS arm64 archive in third_party/ov (dylibs in runtime/lib/arm64/Release; @executable_path/lib for the bundle).
fn main() {
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "ios" {
        // Standalone iOS builds run 100% pure-Rust Candle Metal (zero OpenVINO native libs).
        return;
    }
    let root = std::env::var("OPENVINO_INSTALL_DIR").unwrap_or_else(|_| format!("{}/third_party/ov", env!("CARGO_MANIFEST_DIR")));
    let check_lib = |lib: &str, fetch_os: &str| {
        if !std::path::Path::new(lib).is_dir() {
            println!("cargo:warning=OpenVINO SDK not found at {lib}. Run `./deploy/fetch.sh {fetch_os} --ov-only` (or set OPENVINO_INSTALL_DIR).");
        }
    };
    if os == "macos" {
        let lib = std::env::var("OPENVINO_LIB_DIR").unwrap_or_else(|_| format!("{root}/runtime/lib/arm64/Release"));
        check_lib(&lib, "macos");
        println!("cargo:rustc-link-search=native={lib}");
        let rpath = if std::env::var_os("KIOSK_BUNDLE").is_some() { "@executable_path/lib".to_string() } else { lib.clone() };
        println!("cargo:rustc-link-arg=-Wl,-rpath,{rpath}");
        if std::env::var_os("KIOSK_BUNDLE").is_none() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}/../../../3rdparty/tbb/lib");
        }
    } else if os == "windows" {
        let lib = std::env::var("OPENVINO_LIB_DIR").unwrap_or_else(|_| format!("{root}/runtime/lib/intel64/Release"));
        check_lib(&lib, "windows");
        println!("cargo:rustc-link-search=native={lib}");
        // openvino-sys skips linking when cross-compiling (OPENVINO_SKIP_LINKING): list the C API last, after the crates using it
        println!("cargo:rustc-link-arg=-lopenvino_c");
    } else {
        let lib = std::env::var("OPENVINO_LIB_DIR").unwrap_or_else(|_| format!("{root}/runtime/lib/intel64"));
        check_lib(&lib, "linux");
        println!("cargo:rustc-link-search=native={lib}");
        // RPATH (not RUNPATH) so transitive OpenVINO libs resolve too; the app bundle (KIOSK_BUNDLE=1, deploy/package.sh)
        // keeps them in lib/ next to the binary and must not find this build machine's copy first
        if std::env::var_os("KIOSK_BUNDLE").is_some() {
            println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,$ORIGIN/lib");
        } else {
            println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,{lib},-rpath,{lib}/../../3rdparty/tbb/lib");
        }
    }
    println!("cargo:rerun-if-env-changed=OPENVINO_LIB_DIR");
    println!("cargo:rerun-if-env-changed=OPENVINO_INSTALL_DIR");
    println!("cargo:rerun-if-env-changed=KIOSK_BUNDLE");
}
