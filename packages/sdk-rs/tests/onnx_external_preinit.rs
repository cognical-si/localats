//! Verifies `init_onnx_runtime` header pre-validation, state non-poisoning on invalid non-library
//! files, and rejection of externally pre-initialized ORT environments.

#![cfg(feature = "onnx")]

use std::fs;
use std::path::PathBuf;

use localats::{init_onnx_runtime, LocalAtsError};

#[test]
fn rejects_non_library_without_poisoning_and_rejects_external_env_commit() {
    let dir = std::env::temp_dir().join(format!("localats_ext_preinit_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let fake_lib: PathBuf = dir.join("not_a_dylib.bin");
    fs::write(&fake_lib, b"plain-text-not-a-shared-library").unwrap();

    // Invalid non-library file must fail at header pre-check (Backend error), NOT State error.
    let err1 = init_onnx_runtime(&fake_lib).unwrap_err();
    assert!(
        matches!(err1, LocalAtsError::Backend(_)),
        "Expected Backend error for invalid non-library file, got {err1:?}"
    );
    // Calling a second time must STILL return Backend (proving ORT_INIT_STATE was NOT poisoned).
    let err2 = init_onnx_runtime(&fake_lib).unwrap_err();
    assert!(
        matches!(err2, LocalAtsError::Backend(_)),
        "Invalid non-library pre-check must not poison init state, got {err2:?}"
    );

    // Commit an external ORT environment before LocalATS initializes.
    assert!(ort::init().commit());

    // If a real ONNX Runtime library path is provided in ORT_DYLIB_PATH, verify that committing
    // the external environment causes `init_onnx_runtime` to fail specifically with `State`.
    if let Ok(real_ort) = std::env::var("ORT_DYLIB_PATH") {
        let err = init_onnx_runtime(&real_ort).unwrap_err();
        match err {
            LocalAtsError::State(msg) => {
                assert!(
                    msg.contains("externally"),
                    "Expected external-init State message, got: {msg}"
                );
            }
            other => panic!("Expected LocalAtsError::State for external pre-init, got {other:?}"),
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
