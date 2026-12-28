# Exports the chord model lv-chordia (https://github.com/openmirlab/lv-chordia, MIT; the network and weights of
# https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) to the ONNX file of lyricsync's transcribe module.
#   chords.onnx  spectrogram [1, T, 252] (constant-Q levels, 36 a octave from C1, a frame every 512 samples at 22050 Hz)
#                -> triad [T, 73], bass [T, 13], seventh [T, 4], ninth [T, 4], eleventh [T, 3], thirteenth [T, 3]
# The file holds the five networks of the package and gives the mean of their probabilities, as the package does.
# The spectrogram and the search for the chords are TypeScript: packages/lyricsync/src/transcribe/cqt.ts and chords.ts.
# Checks the file against PyTorch on noise. Needs lv-chordia (which brings torch, librosa and numpy), onnx and onnxruntime.
# usage: python scripts/transcribe/export_lv_chordia.py <out dir>
import os
import pickle
import sys
import types

import numpy as np
import onnx
import onnxruntime as ort
import torch

# pydub, which the package imports and does not use here, wants a module that Python 3.13 no longer has.
if sys.version_info >= (3, 13):
    sys.modules.setdefault('audioop', types.ModuleType('audioop'))
from lv_chordia.chord_recognition import MODEL_NAMES  # noqa: E402
from lv_chordia.chordnet_ismir_naive import SPEC_DIM, ChordNet  # noqa: E402
from lv_chordia.mir.common import CACHE_DATA_PATH  # noqa: E402

out_dir = sys.argv[1]
torch.set_grad_enabled(False)


class WeightsOnly(pickle.Unpickler):
    """The checkpoints are in PyTorch's old format, which torch.load(weights_only=True) does not read. Nothing but tensors may be in them."""

    def find_class(self, module, name):
        if (module, name) not in {('collections', 'OrderedDict'), ('torch._utils', '_rebuild_tensor_v2'), ('torch', 'FloatStorage')}:
            raise pickle.UnpicklingError(f'{module}.{name} in a checkpoint')
        return super().find_class(module, name)


reader = types.SimpleNamespace(Unpickler=WeightsOnly, load=lambda f, **k: WeightsOnly(f, **k).load(), __name__='weights')


class Ensemble(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.nets = torch.nn.ModuleList()
        for name in MODEL_NAMES:
            net = ChordNet(None).cpu().eval()
            net.use_gpu = False
            net.load_state_dict(torch.load(os.path.join(CACHE_DATA_PATH, f'{name}.sdict'), map_location='cpu', weights_only=False, pickle_module=reader)['net'])
            self.nets.append(net)

    def forward(self, x):
        each = [[torch.softmax(o, 1) for o in net(x)] for net in self.nets]
        return tuple(sum(p[i] for p in each) / len(each) for i in range(6))


names = ['triad', 'bass', 'seventh', 'ninth', 'eleventh', 'thirteenth']
model = Ensemble().eval()
os.makedirs(out_dir, exist_ok=True)
file = os.path.join(out_dir, 'chords.onnx')
torch.onnx.export(model, torch.rand(1, 300, SPEC_DIM), file, input_names=['spectrogram'], output_names=names,
                  dynamic_axes={'spectrogram': {1: 'time'}, **{n: {0: 'time'} for n in names}}, opset_version=17, dynamo=False)
onnx.checker.check_model(file)
x = torch.rand(1, 2345, SPEC_DIM, generator=torch.Generator().manual_seed(0)) * 0.5
got = ort.InferenceSession(file, providers=['CPUExecutionProvider']).run(None, {'spectrogram': x.numpy()})
worst = max(np.abs(a - b.numpy()).max() for a, b in zip(got, model(x)))
print(f'wrote {file} ({os.path.getsize(file) / 1e6:.1f} MB), largest difference to PyTorch {worst:.1e}')
