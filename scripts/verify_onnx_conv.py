#!/usr/bin/env python3
"""Verify onnx.Conv numerics: ORT CPU EP vs hipDNN ONNX graph EP.

Requires:
    - Python >= 3.11
    - onnxruntime == 1.24.3  (must match ORT version the EP was built against)
    - onnx, numpy
    - TheRock bin/ on PATH   (for libhipblaslt.dll, amdhip64_7.dll)

Usage:
    python scripts/verify_onnx_conv.py --ep-lib <path/to/hipdnn_ep.dll>
    python scripts/verify_onnx_conv.py --ep-lib <path> --generate
    python scripts/verify_onnx_conv.py --ep-lib <path> --dump-ir
    python scripts/verify_onnx_conv.py --ep-lib <path> --dump-ir-file pipeline.mlir
"""

import argparse
import sys
from pathlib import Path
from packaging.version import Version

import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    sys.exit("Missing dependency: pip install onnxruntime==1.24.3")

MIN_ORT_VERSION = "1.24.0"


def run_ort_cpu(model_path, input_data):
    """Run inference with ORT CPU EP."""
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return session.run(None, {"X": input_data})[0]


def run_ort_hipdnn(model_path, input_data, dump_ir=False, dump_ir_file=""):
    """Run inference with hipDNN EP (ONNX graph path) via EP v2 API."""
    devices = ort.get_ep_devices()
    hipdnn_devices = [d for d in devices if d.ep_name == "HipDNN"]
    if not hipdnn_devices:
        sys.exit("No HipDNN devices found. Is the GPU available?")

    opts = ort.SessionOptions()
    opts.add_session_config_entry("hipdnn.use_onnx_graph", "1")
    if dump_ir or dump_ir_file:
        opts.add_session_config_entry("hipdnn.dump_input_module", "1")
        opts.add_session_config_entry("hipdnn.dump_lowered_module", "1")
    if dump_ir:
        opts.add_session_config_entry("hipdnn.dump_ir_after_all", "1")
    if dump_ir_file:
        opts.add_session_config_entry("hipdnn.dump_ir_file", dump_ir_file)
    # EP only supports one device at a time.
    opts.add_provider_for_devices([hipdnn_devices[0]], {})

    session = ort.InferenceSession(str(model_path), sess_options=opts)
    return session.run(None, {"X": input_data})[0]


def compare(reference, actual, atol=1e-4):
    """Element-wise comparison with summary."""
    if reference.shape != actual.shape:
        print(f"  FAIL: shape mismatch {reference.shape} vs {actual.shape}")
        return False

    diff = np.abs(reference - actual)
    max_diff = diff.max()
    mean_diff = diff.mean()
    mismatches = int(np.sum(diff > atol))

    status = "PASS" if mismatches == 0 else "FAIL"
    print(f"  {status}: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}, "
          f"mismatches(>{atol})={mismatches}/{diff.size}")
    return mismatches == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None,
                        help="Path to ONNX conv model (default: auto-detect in build dir)")
    parser.add_argument("--generate", action="store_true",
                        help="Generate a fresh model before verifying")
    parser.add_argument("--ep-lib", required=True,
                        help="Path to hipDNN EP shared library (hipdnn_ep.dll)")
    parser.add_argument("--atol", type=float, default=1e-4,
                        help="Absolute tolerance for comparison (default: 1e-4)")
    parser.add_argument("--dump-ir", action="store_true",
                        help="Print MLIR IR after every pass to stderr (proves MLIR path is active)")
    parser.add_argument("--dump-ir-file", default="",
                        help="Write all per-pass MLIR IR to this file (e.g. pipeline.mlir)")
    args = parser.parse_args()

    if Version(ort.__version__) < Version(MIN_ORT_VERSION):
        sys.exit(f"onnxruntime {ort.__version__} is too old. "
                 f"The EP was built against ORT 1.24.3 (API version 24). "
                 f"Install: pip install onnxruntime==1.24.3")

    ep_lib = Path(args.ep_lib).resolve()
    if not ep_lib.exists():
        sys.exit(f"EP library not found: {ep_lib}")

    repo_root = Path(__file__).resolve().parent.parent

    if args.generate:
        sys.path.insert(0, str(repo_root / "test" / "hipdnn"))
        from gen_conv_model import create_conv_model
        model_path = repo_root / "conv_verify_test.onnx"
        create_conv_model(output_file=str(model_path))
    elif args.model:
        model_path = Path(args.model)
    else:
        candidates = [
            repo_root / "build" / "hipDNNEP" / "Win-RelWithDebInfo-OnnxGraph" / "test" / "conv_test.onnx",
            repo_root / "build" / "hipDNNEP" / "Win-RelWithDebInfo-OnnxGraph" / "conv_test.onnx",
        ]
        model_path = next((c for c in candidates if c.exists()), None)
        if model_path is None:
            sys.exit(f"No model found. Try: --generate or --model <path>\n"
                     f"Searched: {[str(c) for c in candidates]}")

    if not model_path.exists():
        sys.exit(f"Model not found: {model_path}")

    print(f"Model:   {model_path}")
    print(f"EP lib:  {ep_lib}")
    print(f"ORT:     {ort.__version__}")

    # Register the EP library (once per process).
    print(f"\nRegistering EP library...")
    ort.register_execution_provider_library("HipDNN", str(ep_lib))

    devices = ort.get_ep_devices()
    hipdnn_devices = [d for d in devices if d.ep_name == "HipDNN"]
    print(f"Found {len(hipdnn_devices)} HipDNN device(s)")
    for d in hipdnn_devices:
        print(f"  - {d.ep_name} ({d.ep_vendor})")

    if not hipdnn_devices:
        sys.exit("No HipDNN devices found. Is the GPU available?")

    session_cpu = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_meta = session_cpu.get_inputs()[0]
    input_shape = input_meta.shape
    print(f"\nInput:   {input_meta.name} {input_shape}")

    input_size = int(np.prod(input_shape))
    input_data = np.array([float(i % 10) / 10.0 for i in range(input_size)],
                          dtype=np.float32).reshape(input_shape)

    print("\n--- ORT CPU EP ---")
    cpu_out = run_ort_cpu(model_path, input_data)
    print(f"  Output shape: {cpu_out.shape}, range: [{cpu_out.min():.4f}, {cpu_out.max():.4f}]")

    print("\n--- hipDNN EP (ONNX graph path) ---")
    if args.dump_ir:
        print("  [IR dumps will appear on stderr]")
    if args.dump_ir_file:
        print(f"  [IR dumps will be written to {args.dump_ir_file}]")
    gpu_out = run_ort_hipdnn(model_path, input_data,
                             dump_ir=args.dump_ir,
                             dump_ir_file=args.dump_ir_file)
    print(f"  Output shape: {gpu_out.shape}, range: [{gpu_out.min():.4f}, {gpu_out.max():.4f}]")
    if args.dump_ir_file:
        ir_path = Path(args.dump_ir_file)
        if ir_path.exists() and ir_path.stat().st_size > 0:
            print(f"  IR file written: {ir_path.resolve()} ({ir_path.stat().st_size} bytes)")
        else:
            print(f"  WARNING: IR file not created -- MLIR path may not have been used")

    print("\n--- CPU vs hipDNN ---")
    passed = compare(cpu_out, gpu_out, args.atol)

    print()
    if passed:
        print("PASSED")
    else:
        print("FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
