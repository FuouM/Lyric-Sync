# Exports the drum model ADT_STR (https://github.com/pier-maker92/ADT_STR) to the two ONNX files of lyricsync's transcribe module.
#   encoder.onnx  mel [N, S, 128] (a frame every 10 ms) -> cross_k, cross_v [L, N, H, S, D], the decoder's view of the audio
#   decoder.onnx  one step: token [N, 1], position [1], cross_k, cross_v, past_k, past_v [L, N, H, T, D] (T = 0 at first)
#                 -> next [N] (the likeliest token), present_k, present_v (T + 1)
# The spectrogram, the loop and the reading of the tokens are TypeScript: packages/lyricsync/src/transcribe/adt-str.ts.
# Checks the files against the model's own `sample` on noise. Needs torch, torchaudio, transformers, omegaconf, safetensors, onnx,
# onnxruntime and numpy.
# usage: python scripts/transcribe/export_adt_str.py <ADT_STR checkout> <variant folder> <out dir>
#   <variant folder>: setting-tau-0.4, -0.6 or -0.8 of https://huggingface.co/Pierfrancesco/adt-str (model.safetensors, adt_config.yaml)
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

src, variant, out_dir = sys.argv[1:4]
sys.path.insert(0, src)
from model import ADTModel  # noqa: E402

torch.set_grad_enabled(False)
torch.backends.mha.set_fastpath_enabled(False)  # the fused encoder layer has no ONNX form
model = ADTModel.from_pretrained(variant).eval()
c = model.config
# What adt-str.ts is written for.
expected = dict(input_sec=2.56, time_res=0.01, win_length=2048, sample_rate=24000, n_mels=128, plain=True)
wrong = {k: getattr(c, k) for k, v in expected.items() if getattr(c, k) != v}
if wrong:
    sys.exit(f'adt-str.ts expects {expected}, the model has {wrong}')


class Encoder(torch.nn.Module):
    def forward(self, mel):
        kv = model.decoder.precompute_cross_kv(model.encoder(model.project_to_mel(mel)))
        return torch.stack([k for k, _ in kv]), torch.stack([v for _, v in kv])


class Step(torch.nn.Module):
    def forward(self, token, position, cross_k, cross_v, past_k, past_v):
        d = model.decoder
        x = d.tgt_tok_emb(token) + d.positional_encoding.pos_embedding[:, position]
        present = []
        for i, layer in enumerate(d.decoder.layers):
            x, kv = d._run_layer_cached(layer, x, cross_k[i], cross_v[i], past_self_kv=(past_k[i], past_v[i]))
            present.append(kv)
        return d.generator(x)[:, -1].argmax(-1), torch.stack([k for k, _ in present]), torch.stack([v for _, v in present])


encoder, step = Encoder(), Step()
encoder.model = step.model = model  # registers the weights with the exported module
os.makedirs(out_dir, exist_ok=True)
files = [os.path.join(out_dir, f) for f in ('encoder.onnx', 'decoder.onnx')]
audio = torch.randn(3, round(c.input_sec * c.sample_rate), generator=torch.Generator().manual_seed(0)) * 0.1
mel = model.compute_spectrogram(audio)
cross_k, cross_v = encoder(mel)
past = torch.zeros(c.dec_layers, 3, c.nhead, 2, c.d_query)
torch.onnx.export(encoder, (mel,), files[0], input_names=['mel'], output_names=['cross_k', 'cross_v'], opset_version=17, dynamo=False,
                  dynamic_axes={'mel': {0: 'n'}, 'cross_k': {1: 'n'}, 'cross_v': {1: 'n'}})
torch.onnx.export(step, (torch.full((3, 1), 2), torch.tensor([2]), cross_k, cross_v, past, past), files[1],
                  input_names=['token', 'position', 'cross_k', 'cross_v', 'past_k', 'past_v'], output_names=['next', 'present_k', 'present_v'],
                  opset_version=17, dynamo=False,
                  dynamic_axes={'token': {0: 'n'}, 'cross_k': {1: 'n'}, 'cross_v': {1: 'n'}, 'next': {0: 'n'},
                                **{k: {1: 'n', 3: 't'} for k in ('past_k', 'past_v', 'present_k', 'present_v')}})

sessions = []
for file in files:
    onnx.checker.check_model(file)
    sessions.append(ort.InferenceSession(file, providers=['CPUExecutionProvider']))
length, few = 40, audio[:2]  # another batch size than the trace's
want = model.sample(few, None, None, max_length=length).numpy()
cross = sessions[0].run(None, {'mel': mel[:2].numpy()})
pk = pv = np.zeros((c.dec_layers, 2, c.nhead, 0, c.d_query), np.float32)
got = np.full((2, 1), 2)
done = np.zeros(2, bool)
while got.shape[1] < want.shape[1]:
    token, pk, pv = sessions[1].run(None, {'token': got[:, -1:], 'position': np.array([got.shape[1] - 1]), 'cross_k': cross[0], 'cross_v': cross[1], 'past_k': pk, 'past_v': pv})
    token = np.where(done, 3, token)
    done |= token == 3
    got = np.concatenate([got, token[:, None]], 1)
same = np.array_equal(got, want)
print(f'wrote {" and ".join(files)} ({sum(os.path.getsize(f) for f in files) / 1e6:.0f} MB); {"the same" if same else "DIFFERENT"} tokens as PyTorch on noise ({want.shape[1]} steps)')
sys.exit(0 if same else 1)
