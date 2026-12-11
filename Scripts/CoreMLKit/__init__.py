"""Shared BuilderHelmAudio Core ML conversion, quantization, compilation, and provenance kit."""

from .pipeline import (
    CONVERSION_REPOSITORY,
    COREML_AUTHOR,
    collect_artifacts,
    compile_mlpackage,
    ensure_xcode_developer_dir,
    environment_info,
    git_revision,
    predict_mlpackage_isolated,
    print_swift_manifest,
    quantize_w8a8,
    quantize_w8a8_mlpackage_isolated,
    save_mlpackage,
    sha256_file,
    verify_sha256,
    write_provenance,
)

__all__ = [
    "CONVERSION_REPOSITORY",
    "COREML_AUTHOR",
    "collect_artifacts",
    "compile_mlpackage",
    "ensure_xcode_developer_dir",
    "environment_info",
    "git_revision",
    "predict_mlpackage_isolated",
    "print_swift_manifest",
    "quantize_w8a8",
    "quantize_w8a8_mlpackage_isolated",
    "save_mlpackage",
    "sha256_file",
    "verify_sha256",
    "write_provenance",
]
