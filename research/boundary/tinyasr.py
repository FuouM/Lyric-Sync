# The encoder of TinyASR (huggingface.co/TelegramMessenger/TinyASR, Apache-2.0) as a frozen feature extractor: 16 kHz audio -> the outputs of all its
# stacks at 50 fps, each layer-normalised, side by side. Its last step, down to 25 fps, is left out.
# Needs train/zipformer_v9a/*.py of that repository in <root>/zip and checkpoints/float32/<pack>/{config.json,model.safetensors} in <root>/ckpt/<pack>.
# k2 and icefall are not needed: the few functions the inference code takes from them are defined here.
import contextlib
import json
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

ROOT = os.environ.get("TINYASR", ".cache/tinyasr")
SR = 16000


def _import():
    if "zipformer" not in sys.modules:
        k2 = types.ModuleType("k2")
        k2.swoosh_l_forward = k2.swoosh_l = lambda x: F.softplus(x - 4.0) - 0.08 * x - 0.035
        k2.swoosh_r_forward = k2.swoosh_r = lambda x: F.softplus(x - 1.0) - 0.08 * x - 0.313261687
        utils = types.ModuleType("icefall.utils")
        utils.torch_autocast = lambda *a, **k: contextlib.nullcontext()
        sys.modules.update({"k2": k2, "icefall": types.ModuleType("icefall"), "icefall.utils": utils})
        sys.path.append(os.path.join(ROOT, "zip"))
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2
    return Conv2dSubsampling, Zipformer2


class Fbank(nn.Module):
    """Kaldi's log-mel filterbank as the engine computes it (25 ms Povey window every 10 ms, mirrored ends, no dither), for a batch."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(400, periodic=False).pow(0.85))
        bank, _ = torchaudio.compliance.kaldi.get_mel_banks(80, 512, float(SR), 20.0, -400.0, 100.0, -500.0, 1.0)
        self.register_buffer("bank", F.pad(bank, (0, 1)).T)

    def forward(self, wav):
        T = (wav.shape[1] + 80) // 160
        right = (T - 1) * 160 + 400 - 120 - wav.shape[1]
        x = torch.cat([wav[:, :120].flip(1), wav, wav[:, wav.shape[1] - max(right, 0):].flip(1)], 1).unfold(1, 400, 160)[:, :T]
        x = x - x.mean(-1, keepdim=True)
        x = x - 0.97 * torch.cat([x[..., :1], x[..., :-1]], -1)
        power = torch.fft.rfft(x * self.window, n=512).abs().pow(2)
        return (power @ self.bank).clamp_min(torch.finfo(torch.float32).eps).log()


class TinyEncoder(nn.Module):
    def __init__(self, pack="en-es-it-pt", language=0):
        super().__init__()
        from safetensors.torch import load_file
        Conv2dSubsampling, Zipformer2 = _import()
        path = os.path.join(ROOT, "ckpt", pack)
        cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))["runtime_config"]
        per = {k: tuple(cfg["%s.%d" % (k, i)] for i in range(cfg["n_stacks"])) for k in (
            "num_encoder_layers", "downsampling_factor", "feedforward_dim", "num_heads", "encoder_dim", "query_head_dim", "value_head_dim", "pos_head_dim", "cnn_module_kernel")}
        self.encoder_embed = Conv2dSubsampling(80, per["encoder_dim"][0])
        self.encoder = Zipformer2(**per, encoder_unmasked_dim=per["encoder_dim"], pos_dim=cfg["pos_dim"], causal=True, chunk_size=(-1,), left_context_frames=(-1,))
        state = load_file(os.path.join(path, "model.safetensors"))
        own = {k: v for k, v in state.items() if k.startswith(("encoder.", "encoder_embed."))}
        self.load_state_dict(own)
        self.register_buffer("language", state["lang_embed.weight"][language].clone())
        self.fbank = Fbank()
        self.dims = per["encoder_dim"]
        self.dim = sum(self.dims)
        self.outputs = []
        for stack in self.encoder.encoders:
            stack.register_forward_hook(lambda m, i, o: self.outputs.append(o))
        self.eval().requires_grad_(False)

    def stacks(self, wav):
        """(B, S) -> [(T, B, dim)] at 50 fps, and the 25 fps output."""
        with torch.autocast("cuda", enabled=False):
            mel = self.fbank(wav.float())
        # The front end shortens the input by 7 frames: 3 repeated ones before and 4 after keep frame k near k / 50 s.
        mel = torch.cat([mel[:, :1].expand(-1, 3, -1), mel, mel[:, -1:].expand(-1, 4, -1)], 1)
        x, lens = self.encoder_embed(mel, torch.full((len(mel),), mel.shape[1], device=mel.device))
        self.outputs.clear()
        out, _ = self.encoder((x + self.language).transpose(0, 1), lens, None)
        return list(self.outputs), out

    def forward(self, wav):
        """(B, S) -> (B, about S / 320, sum of the stacks' widths)"""
        return torch.cat([F.layer_norm(o.float(), o.shape[-1:]) for o in self.stacks(wav)[0]], -1).transpose(0, 1)


if __name__ == "__main__":
    wav = torch.randn(3, SR * 5 + 777) * 0.1
    want = torch.stack([torchaudio.compliance.kaldi.fbank(w[None], num_mel_bins=80, high_freq=-400.0, dither=0.0, snip_edges=False, sample_frequency=SR) for w in wav])
    got = Fbank()(wav)
    print("fbank", tuple(got.shape), tuple(want.shape), "largest difference %.1e" % (got - want).abs().max())
    net = TinyEncoder().cuda()
    a = net(wav.cuda())
    with torch.autocast("cuda", dtype=torch.float16):
        b = net(wav.cuda())
    print("features", tuple(a.shape), "float16 differs by %.4f of %.3f" % ((a - b).abs().mean(), a.abs().mean()))
