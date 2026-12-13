"""Build the local Klein INT8 checkpoint on the CPU."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .model_paths import DEFAULT_CHECKPOINT, FLUX_REPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Directory for the prepared checkpoint.")
    checkpoint = parser.parse_args().checkpoint
    if (checkpoint / "config.json").is_file():
        print(f"Klein checkpoint already exists at {checkpoint}", flush=True)
        return
    try:
        import torch
        from diffusers import Flux2Transformer2DModel, TorchAoConfig
        from torchao.quantization import FqnToConfig, Int8DynamicActivationInt8WeightConfig
    except ImportError as exc:
        parser.exit(1, f"Install Magentaviz with the video extra before preparing FLUX ({exc}).\n")

    torch.set_num_threads(4)
    quantization = TorchAoConfig(FqnToConfig({
        r"re:(?:transformer_blocks|single_transformer_blocks)\..*":
            Int8DynamicActivationInt8WeightConfig(),
    }))
    print("Preparing Klein transformer weights on CPU…", flush=True)
    model = Flux2Transformer2DModel.from_pretrained(
        FLUX_REPO,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization,
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent, prefix=".klein-int8-") as staging:
        output = Path(staging) / "transformer"
        model.save_pretrained(output, safe_serialization=True)
        try:
            output.rename(checkpoint)
        except OSError:
            if not (checkpoint / "config.json").is_file():
                raise
    print(f"Saved Klein INT8 checkpoint to {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
