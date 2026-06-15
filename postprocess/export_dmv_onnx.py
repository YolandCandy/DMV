import torch
import torch.nn as nn
import yaml
import os
from models import get_model
import argparse


class DualMobileViTWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        branch_a_out, branch_b_out = self.model(x, branch=None)
        return branch_a_out, branch_b_out


def main(args):
    device = torch.device(args.device)

    os.makedirs(args.output_dir, exist_ok=True)
    onnx_path = os.path.join(args.output_dir, args.filename)

    cfg = yaml.safe_load(open(args.config, "r"))
    model_cfg = cfg["model"]

    model = get_model(model_cfg["model_name"], model_cfg)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])

    model.eval().to(device)

    wrapped_model = DualMobileViTWrapper(model).eval().to(device)

    dummy = torch.randn(1, 3, 224, 224).to(device)

    torch.onnx.export(
        wrapped_model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["branch_a_out", "branch_b_out"],
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
        dynamic_axes={
            "input": {0: "batch"},
            "branch_a_out": {0: "batch"},
            "branch_b_out": {0: "batch"},
        },
)

    print(f"Saved ONNX to {onnx_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export ONNX")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML config",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/",
        help="Directory for output",
    )
    parser.add_argument(
        "--filename",
        default="dmv.onnx",
        help="ONNX filename",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to use",
    )
    args = parser.parse_args()

    main(args)