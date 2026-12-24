# Exports the drum model ADTOF (https://github.com/MZehren/ADTOF, weights CC BY-NC-SA 4.0) to the ONNX file of lyricsync's transcribe
# module, from its PyTorch version (https://github.com/xavriley/ADTOF-pytorch), which has the weights in its package.
#   adtof.onnx  spectrogram [1, T, 84, 1] (a frame every 10 ms) -> activations [1, T, 5] (kick, snare, tom, hat, cymbals)
# The spectrogram and the peak picking are TypeScript: packages/lyricsync/src/transcribe/adtof.ts.
# Checks the file against PyTorch on noise. Needs torch, onnx, onnxruntime, numpy, librosa and pretty_midi.
# usage: python scripts/transcribe/export_adtof.py <ADTOF-pytorch checkout> <out dir>
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

src, out_dir = sys.argv[1:3]
sys.path.insert(0, os.path.join(src, 'src'))
import adtof_pytorch as adtof  # noqa: E402

torch.set_grad_enabled(False)
bands = adtof.calculate_n_bins()
model = adtof.load_pytorch_weights(adtof.create_frame_rnn_model(bands).eval(), adtof.get_default_weights_path(), strict=True)
os.makedirs(out_dir, exist_ok=True)
file = os.path.join(out_dir, 'adtof.onnx')
torch.onnx.export(model, torch.zeros(1, 1000, bands, 1), file, input_names=['spectrogram'], output_names=['activations'],
                  dynamic_axes={'spectrogram': {1: 'time'}, 'activations': {1: 'time'}}, opset_version=17, dynamo=False)
onnx.checker.check_model(file)
x = torch.rand(1, 2345, bands, 1, generator=torch.Generator().manual_seed(0)) * 2
got = ort.InferenceSession(file, providers=['CPUExecutionProvider']).run(None, {'spectrogram': x.numpy()})[0]
print(f'wrote {file} ({os.path.getsize(file) / 1e6:.1f} MB), {bands} bands, largest difference to PyTorch {np.abs(got - model(x).numpy()).max():.1e}')
