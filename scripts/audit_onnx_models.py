#!/usr/bin/env python3
"""Inspect ONNX graph I/O metadata one model at a time.

This deliberately does not execute inference or infer a model's supported video
duration from a file name. It reports the real graph contract exposed by ONNX
Runtime, which is the contract the Android app must satisfy.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import onnxruntime as ort

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def describe_nodes(nodes):
    return [{"name": n.name, "type": n.type, "shape": list(n.shape) if n.shape is not None else None} for n in nodes]

def inspect(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    try:
        return {"file": path.name, "size_bytes": path.stat().st_size, "sha256": sha256(path),
                "inputs": describe_nodes(session.get_inputs()), "outputs": describe_nodes(session.get_outputs()),
                "providers": session.get_providers()}
    finally:
        del session

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("onnx-audit.json"))
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    required_names = ("vae_encoder.onnx", "mobilei2v_unet.onnx", "turbo_vaed.onnx")
    optional_names = ("qwen2_encoder.onnx",)
    names = required_names + optional_names
    report = {"format_version": 1,
              "warning": "Graph I/O metadata does not prove temporal generalization, visual quality, Android operator support, or device performance.",
              "models": [], "missing": [], "missing_optional": [],
              "required_models": list(required_names),
              "optional_models": list(optional_names)}
    failures = []
    for name in names:
        path = args.models_dir / name
        if not path.is_file():
            if name in required_names:
                report["missing"].append(name)
            else:
                report["missing_optional"].append(name)
            continue
        try:
            model = inspect(path)
            report["models"].append(model)
            print(json.dumps(model, ensure_ascii=False, indent=2))
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    unet = next((m for m in report["models"] if m["file"] == "mobilei2v_unet.onnx"), None)
    if unet:
        input_names = {item["name"] for item in unet["inputs"]}
        report["checks"] = {
            "denoiser_has_caption_like_input": any(
                token in name.lower() for name in input_names
                for token in ("caption", "text", "prompt", "embedding", "encoder_hidden")),
            "denoiser_input_names": sorted(input_names)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nAudit report written: {args.output}")
    if failures:
        print("\nInspection failures:", file=sys.stderr)
        for failure in failures: print(f" - {failure}", file=sys.stderr)
        return 2
    if report["missing_optional"]:
        print("Optional model files not present: " + ", ".join(report["missing_optional"]))
    if report["missing"] and not args.allow_missing:
        print("Missing required model files: " + ", ".join(report["missing"]), file=sys.stderr)
        return 3
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
