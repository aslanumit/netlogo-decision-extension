"""Turn a trained model into the GGUF file that the extension's llama-server loads (plan Task 7).

Merges a run's LoRA adapters into the base model's weights and converts the result with
llama.cpp's converter (16-bit weights, no quantization). The vision tower is not trained, so the
base model's projector file stays valid for every run. The paths are in the config's `export`.

Usage: <training python> -m tools.microsims.export_gguf --run data/micro-sims/models/sheep-decay

Writes <models_dir>/Qwen3.5-0.8B-MicroSims-<run>-BF16.gguf, refuses to replace an existing file, and
records the file and its source in the run folder's export.json. The merged weights are an
intermediate step in <data_dir>/merged/<run>/ and are deleted after the conversion.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from tools.microsims import pipeline, runs

ADAPTED = "language_model.model."


def base_key(module):
    """The base model's tensor for an adapted module (mlx-vlm's name -> Hugging Face's)."""
    if not module.startswith(ADAPTED):
        raise ValueError(f"adapter outside the language model: {module}")
    return f"model.language_model.{module[len(ADAPTED) :]}.weight"


def merge(base, run, out):
    """Writes the base model with the run's adapters merged in. Returns the number of layers.

    W' = W + scale * (lora_a @ lora_b).T, computed in float32 and cast back to W's type.
    """
    import mlx.core as mx

    settings = json.loads((run / "adapter_config.json").read_text())
    if settings.get("fine_tune_type") != "lora":
        raise ValueError(f"not a LoRA adapter: {settings.get('fine_tune_type')}")
    scale = float(settings["lora_parameters"]["scale"])
    lora = mx.load(str(run / "weights.safetensors"))
    extra = [k for k in lora if not k.endswith((".lora_a", ".lora_b"))]
    if extra:
        raise ValueError(f"tensors that are not LoRA factors: {extra[:5]}")
    (weight_file,) = base.glob("*.safetensors")
    weights = mx.load(str(weight_file))
    modules = sorted({k.rsplit(".", 1)[0] for k in lora})
    for module in modules:
        key = base_key(module)
        w = weights[key]
        a, b = lora[f"{module}.lora_a"], lora[f"{module}.lora_b"]
        delta = (a.astype(mx.float32) @ b.astype(mx.float32)).T * scale
        if delta.shape != w.shape:
            raise ValueError(f"{key}: {delta.shape} does not fit {w.shape}")
        weights[key] = (w.astype(mx.float32) + delta).astype(w.dtype)
    out.mkdir(parents=True)
    for file in base.iterdir():
        if file.suffix != ".safetensors":
            shutil.copyfile(file, out / file.name)
    mx.save_safetensors(str(out / weight_file.name), weights, metadata={"format": "pt"})
    return len(modules)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--run", required=True, type=Path)
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    settings, data = config["export"], pipeline.ROOT / config["data_dir"]
    run = args.run.resolve()
    name = f"Qwen3.5-0.8B-MicroSims-{run.name}"
    gguf = Path(settings["models_dir"]).expanduser() / f"{name}-BF16.gguf"
    if gguf.exists():
        raise SystemExit(f"{gguf} exists; it is not replaced")
    merged = data / "merged" / run.name
    if merged.exists():
        raise SystemExit(f"{merged} exists, left by a conversion that failed")
    layers = merge(data / "base-plain", run, merged)
    print(f"merged the adapters of {layers} layers")
    subprocess.run(
        [
            settings["python"],
            str(pipeline.ROOT / settings["converter"]),
            str(merged),
            "--outtype",
            "bf16",
            "--model-name",
            name,
            "--outfile",
            str(gguf),
        ],
        check=True,
    )
    shutil.rmtree(merged)
    record = {
        "gguf": str(gguf),
        "gguf_sha256": runs.file_record(gguf)["sha256"],
        "weights_sha256": runs.file_record(run / "weights.safetensors")["sha256"],
        "layers": layers,
    }
    (run / "export.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {gguf} ({gguf.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
