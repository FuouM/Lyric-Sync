# Exports the piano model Transkun (https://github.com/Yujia-Yan/Transkun, MIT) to the two ONNX files of lyricsync's transcribe module.
#   score.onnx       waveform [2, 705600] (16 s of 44.1 kHz stereo) -> score [90, T, T] (track, begin frame, end frame), features [90, T, D]
#   attributes.onnx  begin [N, D], end [N, D] (the features of the two end frames of a note) -> velocity [N, 128] logits, bounds [N, 4] logits
# The interval decoding (semi-CRF Viterbi, window stitching) is TypeScript: packages/lyricsync/src/transcribe/.
# Checks both files against PyTorch on noise. Needs torch, torchaudio, onnx, onnxscript, onnxruntime, numpy and the Transkun imports (ncls, mir_eval, pretty_midi).
# usage: python scripts/transcribe/export_transkun.py <Transkun checkout> <out dir>
import json
import math
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

src, out_dir = sys.argv[1:3]
sys.path.insert(0, src)
from transkun.LayersTransformer import MultiHeadAttentionKernel  # noqa: E402
from transkun.ModelTransformer import ModelConfig, TransKun  # noqa: E402
from transkun.Util import makeFrame  # noqa: E402

from for_directml import for_directml  # noqa: E402

torch.set_grad_enabled(False)
pretrained = os.path.join(src, 'transkun', 'pretrained')
conf = ModelConfig()
with open(os.path.join(pretrained, '2.0.conf')) as f:
    conf.__dict__.update(json.load(f)['Model']['config'])
checkpoint = torch.load(os.path.join(pretrained, '2.0.pt'), map_location='cpu', weights_only=False)
model = TransKun(conf)
missing = model.load_state_dict(checkpoint.get('best_state_dict', checkpoint.get('state_dict')), strict=False).missing_keys
assert not missing, missing
model.eval()


def attention(self, query, key=None, value=None):  # the original's attention with an extra batch dimension, which the exporter does not take
    key = query if key is None else key
    value = key if value is None else value
    q, k, v = (x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-2, -3) for x in (query @ self.q_proj_weight, key @ self.k_proj_weight, value @ self.v_proj_weight))
    fetched = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.head_dim), -1) @ v
    return self.out_proj(fetched.transpose(-2, -3).flatten(-2, -1))


model.backbone.useGradientCheckpoint = False

SAMPLES = math.ceil(conf.segmentSizeInSecond * conf.fs)
FRAMES = math.ceil(SAMPLES / conf.hopSize) + 1


class Score(nn.Module):
    """TransKun.processFramesBatch with the framing in front and the score matrix as [track, begin, end]."""

    def __init__(self):
        super().__init__()
        self.model = model
        mel = model.framewiseFeatureExtractor
        spectrum = mel.spectrogramExtractor
        self.register_buffer('windows', torch.cat([spectrum.win.unsqueeze(0), spectrum.winGen.get().t()], 0))
        self.register_buffer('mel', mel.freq2mels)
        steps = torch.arange(FRAMES)
        self.register_buffer('length', (steps.unsqueeze(1) - steps.unsqueeze(0)).abs().float())
        self.register_buffer('eye', torch.eye(FRAMES))
        self.right = (FRAMES - 1) * conf.hopSize + conf.windowSize // 2 - SAMPLES
        self.eps = mel.eps

    def forward(self, waveform):
        x = F.pad(waveform, (conf.windowSize // 2, self.right))
        hops = x.reshape(2, -1, conf.hopSize)  # a frame is `overlap` hops side by side
        overlap = conf.windowSize // conf.hopSize
        x = torch.cat([hops[:, i:i + FRAMES] for i in range(overlap)], -1)  # [channel, frame, sample]
        mean = x.mean()
        std = ((x - mean).pow(2).sum() / (x.numel() - 1)).sqrt()
        x = (x - mean) / (std + 1e-8)
        # One FFT per channel, frame and window (the Hann window and the learned ones); the power is averaged over the channels.
        s = torch.view_as_real(torch.fft.rfft(x.unsqueeze(2) * self.windows)) / math.sqrt(conf.windowSize)
        power = s.pow(2).sum(-1).mean(0)
        mel = power @ self.mel
        mel = ((mel + self.eps).log() - math.log(self.eps)) / -math.log(self.eps)
        ctx = self.model.backbone(mel.permute(0, 2, 1).unsqueeze(0), outputIndices=torch.tensor(self.model.targetMIDIPitch))[0]
        scorer = self.model.scorer
        size = scorer.size * scorer.expansionFactor
        q, k, diag = scorer.map(ctx).split([size, size, 1], -1)
        score = k @ (q / math.sqrt(size)).transpose(1, 2) * self.length + diag * self.eye
        return score, ctx


class Attributes(nn.Module):
    def __init__(self):
        super().__init__()
        self.velocity = model.velocityPredictor
        self.bounds = model.refinedOFPredictor

    def forward(self, begin, end):
        x = torch.cat([begin, end, begin * end], -1)
        return self.velocity(x), self.bounds(x)


os.makedirs(out_dir, exist_ok=True)
rng = torch.Generator().manual_seed(0)
wave = torch.randn(2, SAMPLES, generator=rng) * 0.1
crf, ctx = model.processFramesBatch(makeFrame(wave, conf.hopSize, conf.windowSize).unsqueeze(0))  # the unmodified model
MultiHeadAttentionKernel.forward = attention
net = Score().eval()
score_file = os.path.join(out_dir, 'score.onnx')
torch.onnx.export(net, (wave,), score_file, input_names=['waveform'], output_names=['score', 'features'], dynamo=True, opset_version=20, external_data=False)
exported = onnx.load(score_file)
print('rewritten for DirectML:', for_directml(exported))
onnx.save(exported, score_file)
size = conf.baseSize * conf.scoringExpansionFactor
pair = (torch.randn(5, size, generator=rng), torch.randn(5, size, generator=rng))
attr_file = os.path.join(out_dir, 'attributes.onnx')
torch.onnx.export(Attributes().eval(), pair, attr_file, input_names=['begin', 'end'], output_names=['velocity', 'bounds'],
                  dynamic_axes={k: {0: 'notes'} for k in ('begin', 'end', 'velocity', 'bounds')}, dynamo=False, opset_version=17)

for file, inputs, want in ((score_file, {'waveform': wave}, None), (attr_file, {'begin': pair[0], 'end': pair[1]}, Attributes().eval()(*pair))):
    onnx.checker.check_model(file)
    got = ort.InferenceSession(file, providers=['CPUExecutionProvider']).run(None, {k: v.numpy() for k, v in inputs.items()})
    if want is None:
        lower = np.tril(np.ones((FRAMES, FRAMES), bool))
        want = (crf.score.permute(2, 0, 1).numpy()[:, lower], ctx[0])
        got = (got[0].transpose(0, 2, 1)[:, lower], got[1])
    for name, a, b in zip(('first output', 'second output'), got, want):
        b = np.asarray(b)
        print(f'{os.path.basename(file)} {name}: {a.shape}, largest difference {np.abs(a - b).max():.2e} on values up to {np.abs(b).max():.1f}')
    print(f'wrote {file} ({os.path.getsize(file) / 1e6:.1f} MB)')
