# research/encoder/student.py
# Small replacements for the shared encoder (chinese-hubert-base). Both read the vocal at 16 kHz, (B, S), and give what the three heads read, at the
# same 50 frames per second and with the same frame count as HuBERT, T = (S - 400) // 320 + 1:
#   units     (B, T, 768)  HuBERT's last layer          -> hubert-base and hubert-combined heads
#   boundary  (B, T, 768)  the mix of its 13 layers     -> boundary head
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
WIN, HOP, N_FFT, N_MELS = 400, 160, 512, 80
OUT = 768
SIZES = {'xs': (144, 6), 's': (192, 8), 'm': (256, 8), 'l': (384, 10)}  # width, blocks


def frames_of(samples):
    return (samples - 400) // 320 + 1


def mel_filters():
    mel = lambda f: 2595 * math.log10(1 + f / 700)
    pts = torch.linspace(mel(20), mel(SR / 2), N_MELS + 2)
    hz = 700 * (10 ** (pts / 2595) - 1)
    f = torch.linspace(0, SR / 2, N_FFT // 2 + 1)[:, None]
    up, down = (f - hz[:-2]) / (hz[1:-1] - hz[:-2]), (hz[2:] - f) / (hz[2:] - hz[1:-1])
    return torch.minimum(up, down).clamp(min=0)


class LogMel(nn.Module):
    """Log-mel at 100 fps as a convolution (so it exports), relative to the level of the sung frames (within 40 dB of the loudest)."""

    def __init__(self):
        super().__init__()
        t, k = torch.arange(WIN), torch.arange(N_FFT // 2 + 1)[:, None]
        w = torch.hann_window(WIN) * torch.exp(-2j * math.pi * k * t / N_FFT)
        self.register_buffer('basis', torch.cat([w.real, w.imag])[:, None].float(), persistent=False)
        self.register_buffer('fb', mel_filters().float(), persistent=False)

    def forward(self, wav):
        with torch.autocast(wav.device.type, enabled=False):  # power spectra need float32
            s = F.conv1d(wav.float()[:, None], self.basis, stride=HOP)
            re, im = s[:, : N_FFT // 2 + 1], s[:, N_FFT // 2 + 1:]
            m = torch.log(((re * re + im * im).transpose(1, 2) @ self.fb).clamp(min=1e-8))
        level = m.mean(2, keepdim=True)
        loud = (level > level.amax(1, keepdim=True) - 40 / 10 * math.log(10)).float()
        return (m - (level * loud).sum(1, keepdim=True) / loud.sum(1, keepdim=True).clamp(min=1)) / 4


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.k = heads, d // heads
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.register_buffer('freq', 1 / 10000 ** (torch.arange(0, self.k, 2) / self.k), persistent=False)

    def rotate(self, x, t):
        a, b = x[..., : self.k // 2], x[..., self.k // 2:]
        return torch.cat([a * t[0] - b * t[1], a * t[1] + b * t[0]], -1)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.h, self.k).permute(2, 0, 3, 1, 4).unbind(0)
        p = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * self.freq
        rot = (p.cos().to(x.dtype), p.sin().to(x.dtype))
        y = F.scaled_dot_product_attention(self.rotate(q, rot), self.rotate(k, rot), v)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    """Conformer block: attention, convolution, feed-forward."""

    def __init__(self, d, heads, kernel=15, drop=0.05):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = Attention(d, heads)
        self.up, self.dw, self.dwn, self.down = nn.Linear(d, 2 * d), nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d), nn.LayerNorm(d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = x + self.drop(self.att(self.n1(x)))
        c = F.glu(self.up(self.n2(x)), -1)
        x = x + self.drop(self.down(F.gelu(self.dwn(self.dw(c.transpose(1, 2)).transpose(1, 2)))))
        return x + self.drop(self.ff(self.n3(x)))


class MelStudent(nn.Module):
    """From scratch. arch 'conformer' stays at 50 fps; 'multirate' runs its middle half at 25 fps (the Zipformer idea: cheap long context)."""

    def __init__(self, size='m', arch='conformer'):
        super().__init__()
        d, n = SIZES[size]
        self.arch, self.mel = arch, LogMel()
        self.front = nn.Sequential(nn.Conv1d(N_MELS, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 3, stride=2, padding=1), nn.GELU())
        self.blocks = nn.ModuleList([Block(d, d // 48 if d % 64 else d // 64) for _ in range(n)])
        self.slow = range(n // 4, n - n // 4) if arch == 'multirate' else range(0)
        self.merge, self.back = (nn.Linear(2 * d, d), nn.Linear(d, 2 * d)) if arch == 'multirate' else (None, None)
        self.mask = nn.Parameter(torch.zeros(d))
        self.norm = nn.LayerNorm(d)
        self.to_units, self.to_boundary = nn.Linear(d, OUT), nn.Linear(d, OUT)

    def forward(self, wav, mask=None):
        x = self.front(self.mel(wav).transpose(1, 2)).transpose(1, 2)
        if mask is not None:
            x = torch.where(mask[..., None], self.mask.to(x.dtype), x)
        for i, b in enumerate(self.blocks):
            if self.slow and i == self.slow.start:
                B, T, D = x.shape
                skip, x = x, self.merge(F.pad(x, (0, 0, 0, 1))[:, : (T + 1) // 2 * 2].reshape(B, (T + 1) // 2, 2 * D))
            if self.slow and i == self.slow.stop:
                B, T, D = skip.shape
                x = skip + self.back(x).reshape(B, (T + 1) // 2 * 2, D)[:, :T]
            x = b(x)
        x = self.norm(x)
        return self.to_units(x), self.to_boundary(x)


class HubertLayer(nn.Module):
    def __init__(self, d=768, heads=12):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.n1, self.n2, self.f1, self.f2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = (m(x).reshape(B, T, self.h, D // self.h).transpose(1, 2) for m in (self.q, self.k, self.v))
        x = self.n1(x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)))
        return self.n2(x + self.f2(F.gelu(self.f1(x))))


class HubertStudent(nn.Module):
    """chinese-hubert-base with only some of its transformer layers, started from its weights (`load_hubert`)."""

    def __init__(self, keep=(0, 1, 3, 5, 7, 9, 11)):
        super().__init__()
        self.keep = tuple(keep)
        k, s = (10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)
        self.convs = nn.ModuleList([nn.Conv1d(1 if i == 0 else 512, 512, k[i], s[i], bias=False) for i in range(7)])
        self.gn, self.fn, self.proj = nn.GroupNorm(512, 512), nn.LayerNorm(512), nn.Linear(512, 768)
        self.pos, self.n0 = nn.Conv1d(768, 768, 128, padding=64, groups=16), nn.LayerNorm(768)
        self.layers = nn.ModuleList([HubertLayer() for _ in self.keep])
        self.mask = nn.Parameter(torch.zeros(768))
        self.to_units, self.to_boundary = nn.Linear(768, OUT), nn.Linear(768 * (len(self.keep) + 1), OUT)
        with torch.no_grad():  # start as "the last kept layer" and "the mean of the kept layers"
            self.to_units.weight.copy_(torch.eye(768))
            self.to_boundary.weight.copy_(torch.eye(768).repeat(1, len(self.keep) + 1) / (len(self.keep) + 1))
            self.to_units.bias.zero_()
            self.to_boundary.bias.zero_()

    def hidden(self, wav, mask=None):
        x = wav[:, None]
        for i, c in enumerate(self.convs):
            x = c(x)
            x = F.gelu(self.gn(x) if i == 0 else x)
        x = self.proj(self.fn(x.transpose(1, 2)))
        if mask is not None:
            x = torch.where(mask[..., None], self.mask.to(x.dtype), x)
        h = [self.n0(x + F.gelu(self.pos(x.transpose(1, 2))[:, :, :-1]).transpose(1, 2))]
        for layer in self.layers:
            h.append(layer(h[-1]))
        return h

    def forward(self, wav, mask=None):
        h = self.hidden(wav, mask)
        return self.to_units(h[-1]), self.to_boundary(torch.cat([F.layer_norm(x, (768,)) for x in h], -1))

    def load_hubert(self, path):
        """path: pytorch_model.bin of TencentGameMate/chinese-hubert-base."""
        w = {k.removeprefix('hubert.'): v.float() for k, v in torch.load(path, map_location='cpu', weights_only=True).items()}
        g = w.get('encoder.pos_conv_embed.conv.weight_g', w.get('encoder.pos_conv_embed.conv.parametrizations.weight.original0'))
        v = w.get('encoder.pos_conv_embed.conv.weight_v', w.get('encoder.pos_conv_embed.conv.parametrizations.weight.original1'))
        new = {'pos.weight': v * g / v.norm(dim=(0, 1), keepdim=True), 'pos.bias': w['encoder.pos_conv_embed.conv.bias']}
        for i in range(7):
            new[f'convs.{i}.weight'] = w[f'feature_extractor.conv_layers.{i}.conv.weight']
        pairs = {'gn': 'feature_extractor.conv_layers.0.layer_norm', 'fn': 'feature_projection.layer_norm', 'proj': 'feature_projection.projection', 'n0': 'encoder.layer_norm'}
        for j, i in enumerate(self.keep):
            p = f'encoder.layers.{i}.'
            pairs.update({f'layers.{j}.{a}': p + b for a, b in {
                'q': 'attention.q_proj', 'k': 'attention.k_proj', 'v': 'attention.v_proj', 'o': 'attention.out_proj', 'n1': 'layer_norm',
                'n2': 'final_layer_norm', 'f1': 'feed_forward.intermediate_dense', 'f2': 'feed_forward.output_dense'}.items()})
        for a, b in pairs.items():
            new[a + '.weight'], new[a + '.bias'] = w[b + '.weight'], w[b + '.bias']
        missing, extra = self.load_state_dict(new, strict=False)
        left = [m for m in missing if not m.startswith(('to_', 'mask'))]
        if left or extra:
            raise ValueError(f'not a chinese-hubert-base checkpoint: missing {left[:4]}, unexpected {extra[:4]}')
        return self


def build(config):
    return HubertStudent(config['keep']) if config['student'] == 'layers' else MelStudent(config['size'], config['student'])
