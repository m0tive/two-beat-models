#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert the published sanoASR 2M checkpoint to three int8 ONNX files (see README.md)."""
import argparse, contextlib, hashlib, pathlib, sys, tempfile, types

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

CHECKPOINT_SHA256 = "cd584b5b34a85fc467eb8387bf289a1617fd89279ccf157a8125af9046cd3db7"

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--icefall", required=True, type=pathlib.Path, help="icefall checkout at f3353b77")
ap.add_argument("--checkpoint", required=True, type=pathlib.Path, help="pretrained-epoch-30-avg-10.pt")
ap.add_argument("--out", required=True, type=pathlib.Path)
args = ap.parse_args()

got = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
if got != CHECKPOINT_SHA256:
    sys.exit(f"not the expected checkpoint: {got}")


# icefall's model code imports k2 and icefall.utils for a few small things; these stand in for them.
def _swoosh(x, shift, offset):
    return torch.logaddexp(torch.zeros((), dtype=x.dtype), x - shift) - 0.08 * x - offset


@contextlib.contextmanager
def _autocast(device_type="cpu", **_):
    yield


k2 = types.ModuleType("k2")
k2.swoosh_l = k2.swoosh_l_forward = lambda x: _swoosh(x, 4.0, 0.035)
k2.swoosh_r = k2.swoosh_r_forward = lambda x: _swoosh(x, 1.0, 0.313261687)
k2.swoosh_l_forward_and_deriv = k2.swoosh_r_forward_and_deriv = None
utils = types.ModuleType("icefall.utils")
utils.torch_autocast = _autocast
sys.modules.update({"k2": k2, "icefall": types.ModuleType("icefall"), "icefall.utils": utils})
sys.path.append(str(args.icefall / "egs/librispeech/ASR/zipformer"))

from decoder import Decoder
from joiner import Joiner
from scaling_converter import NonStreamingChunkCausalDepthwiseConv1d, convert_scaled_to_non_scaled
from subsampling import Conv2dSubsampling
from zipformer import SimpleDownsample, Zipformer2

DIMS = (80, 96, 96, 96, 96, 80)
N = len(DIMS)


class Model(torch.nn.Module):
    """The sizes are those in the publisher's args.txt."""

    def __init__(self):
        super().__init__()
        self.encoder_embed = Conv2dSubsampling(80, DIMS[0], dropout=0.0)
        self.encoder = Zipformer2(
            output_downsampling_factor=2, downsampling_factor=(1, 2, 4, 8, 4, 2),
            num_encoder_layers=(1,) * N, encoder_dim=DIMS, encoder_unmasked_dim=(64,) * N,
            query_head_dim=(24,) * N, pos_head_dim=(4,) * N, value_head_dim=(12,) * N, pos_dim=48,
            num_heads=(4,) * N, feedforward_dim=(160, 192, 256, 256, 192, 160),
            cnn_module_kernel=(31, 31, 15, 15, 15, 31), dropout=0.0, warmup_batches=4000.0,
            causal=True, chunk_size=(16,), left_context_frames=(128,),
        )
        self.decoder = Decoder(500, 160, 0, 2)
        self.joiner = Joiner(96, 160, 160, 500)


torch.manual_seed(0)
model = Model()
state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
result = model.load_state_dict(state, strict=False)
unexpected = [k for k in result.unexpected_keys if not k.startswith(("simple_am", "simple_lm"))]
if result.missing_keys or unexpected:
    sys.exit(f"weights do not fit: missing {result.missing_keys}, unexpected {unexpected}")
model.eval()
torch.jit.script = lambda f: f  # not needed for tracing, and gone from recent torch
convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)
model.encoder.chunk_size = (-1,)  # the whole utterance at once
model.encoder.left_context_frames = (-1,)


# Two layers branch on the length while tracing; these do the same maths for any length.
def _downsample(self, src):
    length, ds = src.shape[0], self.downsample
    n = (length + ds - 1) // ds
    pad = src[length - 1 :].expand(n * ds - length, src.shape[1], src.shape[2])
    src = torch.cat((src, pad), dim=0).reshape(n, ds, src.shape[1], src.shape[2])
    return (src * self.bias.softmax(dim=0).unsqueeze(-1).unsqueeze(-1)).sum(dim=1)


def _conv(self, x, chunk_size=-1):
    n, k = x.shape[2], self.kernel_size // 2
    x = torch.nn.functional.pad(x, (k, 0))
    a, b = self.causal_conv(x[..., : k + n]), self.chunkwise_conv(x[..., k:])
    left = torch.nn.functional.pad(self.chunkwise_conv_scale[0], (0, n))[:, :n]
    right = torch.nn.functional.pad(self.chunkwise_conv_scale[1], (n, 0))[:, -n:]
    return b * (1.0 + left + right) + a


SimpleDownsample.forward = _downsample
NonStreamingChunkCausalDepthwiseConv1d.forward = _conv


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = model

    def forward(self, x, x_lens):
        e, lens = self.m.encoder_embed(x, x_lens)
        mask = torch.arange(e.shape[1])[None] >= lens[:, None]
        out, out_lens = self.m.encoder(e.permute(1, 0, 2), lens, mask)
        return self.m.joiner.encoder_proj(out.permute(1, 0, 2)), out_lens


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = model

    def forward(self, y):
        return self.m.joiner.decoder_proj(self.m.decoder(y, need_pad=False)[:, 0])


class Join(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = model

    def forward(self, e, d):
        return self.m.joiner.output_linear(torch.tanh(e + d))


args.out.mkdir(parents=True, exist_ok=True)
batch = {0: "N"}
parts = {
    "encoder": (Encoder(), (torch.randn(1, 200, 80), torch.tensor([200])), ["x", "x_lens"],
                ["enc", "enc_lens"], {"x": {1: "T"}, "enc": {1: "U"}}),
    "decoder": (Predictor(), (torch.zeros(3, 2, dtype=torch.int64),), ["y"], ["d"],
                {"y": batch, "d": batch}),
    "joiner": (Join(), (torch.randn(3, 160), torch.randn(3, 160)), ["e", "d"], ["logit"],
               {"e": batch, "d": batch, "logit": batch}),
}
with tempfile.TemporaryDirectory() as tmp:
    for name, (module, example, inputs, outputs, axes) in parts.items():
        full = f"{tmp}/{name}.onnx"
        torch.onnx.export(module, example, full, input_names=inputs, output_names=outputs,
                          dynamic_axes=axes, opset_version=17, dynamo=False)
        out = args.out / f"{name}.int8.onnx"
        quantize_dynamic(full, out, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
        print(hashlib.sha256(out.read_bytes()).hexdigest(), out.name)
