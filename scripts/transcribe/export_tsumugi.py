# Exports a V1 checkpoint of the instrument model tsumugi (https://github.com/anime-song/tsumugi, MIT) to the two ONNX files of
# lyricsync's transcribe module. The bass model is best_model_bass_v2.pth of https://huggingface.co/anime-song/instrument_agnostic_amt.
#   score.onnx       waveform [2, 176400] (8 s of 22.05 kHz stereo) -> score [88, T, T] (pitch, begin frame, end frame), features [88, T, D]
#   attributes.onnx  begin [N, D], end [N, D] (the features of the two end frames of a note) -> bounds [N, 4] logits
# The instrument classes are left out: the stem says what plays. The interval decoding is TypeScript: packages/lyricsync/src/transcribe/.
# Checks both files against PyTorch on noise. Needs torch, onnx, onnxruntime, numpy, scipy and einops.
# usage: python scripts/transcribe/export_tsumugi.py <tsumugi checkout> <checkpoint.pth> <out dir>
import contextlib
import math
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

src, checkpoint_file, out_dir = sys.argv[1:4]
sys.path.insert(0, src)
from instrument_agnostic_amt.amt.modeling.backbone import AudioFeatureExtractor  # noqa: E402
from instrument_agnostic_amt.amt.modeling.blocks import transformer  # noqa: E402
from instrument_agnostic_amt.amt.modeling.checkpoints import coerce_model_config, extract_model_config, load_checkpoint, load_compatible_weights  # noqa: E402
from instrument_agnostic_amt.amt.modeling.model import AudioSemiCRFTransformer  # noqa: E402

torch.set_grad_enabled(False)
WINDOW_SECONDS = 8
checkpoint = load_checkpoint(checkpoint_file)
config = coerce_model_config(extract_model_config(checkpoint), for_inference=True)
assert config.semi_crf_version == 'v1' and config.num_pitch_slots == 1 and config.semi_crf_length_scaling == 'none' and config.semi_crf_length_penalty == 0
model = AudioSemiCRFTransformer(config).eval()
report = load_compatible_weights(model, checkpoint)
assert not report.missing_keys and not report.shape_mismatches, report

SAMPLES = WINDOW_SECONDS * config.sample_rate
rng = torch.Generator().manual_seed(0)
wave = torch.randn(2, SAMPLES, generator=rng) * 0.1
want = model(wave.unsqueeze(0), include_aux_outputs=False)  # the unmodified model, before the ONNX-friendly rewrites below


class ConvCQT(nn.Module):
    """RecursiveCQT with the STFT and the kernel product of each stage folded into one strided convolution (both are linear in the frame)."""

    def __init__(self, cqt):
        super().__init__()
        self.hop = cqt.hop_length
        self.resamplers = cqt.resamplers
        self.sizes = cqt.fft_sizes
        self.kernels = nn.ParameterList()
        for i, n in enumerate(self.sizes):
            kernel = getattr(cqt, f'cqt_kernel_{i}').to(torch.complex128)
            basis = torch.exp(-2j * math.pi * torch.outer(torch.arange(n // 2 + 1).double(), torch.arange(n).double()) / n)
            time_kernel = kernel @ basis * getattr(cqt, f'window_{i}').double()
            self.kernels.append(nn.Parameter(torch.cat([time_kernel.real, time_kernel.imag]).float().unsqueeze(1)))

    def forward(self, x):
        frames = math.ceil(x.shape[-1] / self.hop)
        x = x.unsqueeze(1)
        octaves = []
        for i, n in enumerate(self.sizes):
            y = F.conv1d(F.pad(x, (n // 2, n // 2), mode='reflect'), self.kernels[i], stride=self.hop // 2**i)[..., :frames]
            re, im = y.chunk(2, 1)
            octaves.insert(0, (re * re + im * im).sqrt())
            if i < len(self.resamplers):
                x = self.resamplers[i](x)
        return torch.cat(octaves, 1)


def rotary(self, x, cos, sin):  # the original writes into an empty tensor, which ONNX has no operator for
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, odd * cos + even * sin], -1).flatten(-2)


def harmonics(self, spec):  # the original works in place
    shape = self.harmonic_lower_indices.shape
    lower = spec[:, self.harmonic_lower_indices.flatten()].unflatten(1, shape)
    upper = spec[:, self.harmonic_upper_indices.flatten()].unflatten(1, shape)
    value = lower + self.harmonic_interpolation_alpha[None, ..., None] * (upper - lower)
    return torch.log(value + 1e-8) if self.cqt_log_scale else value


transformer.RoPE._apply_rotary_emb = rotary
transformer.sdpa_kernel = lambda *_: contextlib.nullcontext()
AudioFeatureExtractor._interpolate_harmonic_specs = harmonics
model.backbone.feature_extractor.cqt = ConvCQT(model.backbone.feature_extractor.cqt)


class Score(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = model.backbone
        self.adapter = model.head.interval_adapter
        self.scorer = model.head.interval_scorer
        self.register_buffer('eye', torch.eye(math.ceil(SAMPLES / config.hop_length)))

    def forward(self, waveform):
        features = self.adapter(self.backbone(waveform.unsqueeze(0), include_aux_outputs=False).pitch_query_features)[0].transpose(0, 1)
        query, key, diag = self.scorer(features)
        return query @ key.transpose(1, 2) + diag.unsqueeze(-1) * self.eye, features


class Attributes(nn.Module):
    def __init__(self):
        super().__init__()
        self.bounds = model.head.interval_boundary_predictor

    def forward(self, begin, end):
        return self.bounds(torch.cat([begin, end, begin * end], -1))


os.makedirs(out_dir, exist_ok=True)
score_file = os.path.join(out_dir, 'score.onnx')
torch.onnx.export(Score().eval(), (wave,), score_file, input_names=['waveform'], output_names=['score', 'features'], dynamo=False, opset_version=17)
size = want['interval_features'].shape[-1]
pair = (torch.randn(5, size, generator=rng), torch.randn(5, size, generator=rng))
attr_file = os.path.join(out_dir, 'attributes.onnx')
torch.onnx.export(Attributes().eval(), pair, attr_file, input_names=['begin', 'end'], output_names=['bounds'],
                  dynamic_axes={k: {0: 'notes'} for k in ('begin', 'end', 'bounds')}, dynamo=False, opset_version=17)

run = lambda file, inputs: ort.InferenceSession(file, providers=['CPUExecutionProvider']).run(None, {k: v.numpy() for k, v in inputs.items()})
score = np.einsum('tpd,spd->pts', want['interval_query'][0].numpy(), want['interval_key'][0].numpy())
steps = np.arange(score.shape[1])
score[:, steps, steps] += want['interval_diag'][0].numpy().T
got = run(score_file, {'waveform': wave})
checks = [('score', got[0], score), ('features', got[1], want['interval_features'][0].numpy().transpose(1, 0, 2)),
          ('bounds', run(attr_file, {'begin': pair[0], 'end': pair[1]})[0], Attributes().eval()(*pair).numpy())]
for name, a, b in checks:
    print(f'{name}: {a.shape}, largest difference {np.abs(a - b).max():.2e} on values up to {np.abs(b).max():.1f}')
for file in (score_file, attr_file):
    onnx.checker.check_model(file)
    print(f'wrote {file} ({os.path.getsize(file) / 1e6:.1f} MB)')
