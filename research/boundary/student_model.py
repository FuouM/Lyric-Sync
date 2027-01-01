# Small boundary models: BoundaryModel's head (log-mel + conv + BiGRU + phone-context queries) on a small encoder trained from scratch, or on
# frozen HuBERT / MERT features (stage 4 of the survey's experiment plan). MERT is MERT-v2-FullSong, the encoder of YuE2 (25 fps, CC BY-NC 4.0).
#   cfg["encoder"]: "conformer" (attention + convolution, 4 blocks; "conformer8": 8), "convnext" (convolution only), or "frozen:<teachers>"
#   "whisper": the pretrained encoder of openai/whisper-tiny (MIT), trained further
#   <teachers>: joined by "+": "hubert" (mHuBERT), "hubert4" (its first 4 layers; any number), "cnhubert" (the encoder HubertFA runs), "mert",
#   "tinyasr" (the encoder of its English pack, tinyasr.py)
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from boundary_model import SR, BoundaryModel, load_ssl

WIDTH = 256
MERT = "m-a-p/MERT-v2-FullSong"


class Teacher(nn.Module):
    """A frozen encoder. states: (B, S) at 16 kHz -> its hidden states (layers, B, frames, dim) at its own rate; at_50 interpolates them to
    50 fps and layer-normalises each frame. taps: the layers a student's three stages copy. HuBERT's follow the layer mix the production
    boundary model learned: heaviest at 8 to 10, lightest at 12."""

    def __init__(self, name, cache_dir=".cache/hf"):
        super().__init__()
        self.name = name
        if name.startswith("hubert"):
            self.net = load_ssl(cache_dir)
            self.net.encoder.layers = self.net.encoder.layers[: int(name[6:] or 12)]
            self.layers, self.taps = len(self.net.encoder.layers) + 1, (4, 7, 9)  # state 0 is the input of the first layer
        elif name == "cnhubert":
            from transformers import HubertModel
            self.net = HubertModel.from_pretrained("TencentGameMate/chinese-hubert-base", cache_dir=cache_dir, dtype=torch.float16, attn_implementation="sdpa")
            self.layers, self.taps = 13, (4, 7, 9)
        elif name == "mert":
            from transformers import AutoModel
            self.net = AutoModel.from_pretrained(MERT, cache_dir=cache_dir, trust_remote_code=True, dtype=torch.float16)
            self.up = torchaudio.transforms.Resample(SR, 24000)
            self.layers, self.taps = 24, (7, 15, 23)
        elif name == "tinyasr":
            from tinyasr import TinyEncoder
            self.net = TinyEncoder()
            self.layers, self.taps = 1, (0,)
        else:
            raise ValueError("unknown teacher %r" % name)
        self.dim = self.net.dim if name == "tinyasr" else self.net.config.hidden_size
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def states(self, wav):
        x = wav.float()
        if self.name == "tinyasr":
            with torch.autocast("cuda", dtype=torch.float16):
                return self.net(x)[None].float()
        if self.name == "mert":
            x = self.up(x)
        elif self.name != "cnhubert":  # HubertFA feeds that one the plain waveform
            x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
        with torch.autocast("cuda", dtype=torch.float16):
            return torch.stack(self.net(x, output_hidden_states=True).hidden_states).float()

    @staticmethod
    def at_50(hs, T):
        L, B = hs.shape[:2]
        hs = F.layer_norm(hs, hs.shape[-1:])
        return F.interpolate(hs.flatten(0, 1).transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2).unflatten(0, (L, B))

    def forward(self, wav):
        return self.at_50(self.states(wav), wav.shape[1] // 320)


class TimingTeacher(nn.Module):
    """A trained boundary model (a run of train_boundary.py) that reads the states of a "hubert" Teacher, so HuBERT runs once for both."""

    def __init__(self, run, dim):
        super().__init__()
        state = torch.load(os.path.join(run, "best.pt"), map_location="cpu")
        self.register_buffer("layer_w", state.pop("layer_w"))
        self.model = BoundaryModel(None, cached_dim=dim)
        self.model.load_state_dict(state)  # strict: a fine-tuned backbone has weights of its own and cannot share
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def frames(self, wav, states):
        """-> (B, T, d+1) at 100 fps, as BoundaryModel.frames."""
        m = self.model.logmel(wav / (wav.abs().amax(1, keepdim=True) + 1e-6) * 0.9)[:, : wav.shape[1] // 160]
        with torch.autocast("cuda", dtype=torch.float16):
            h = (torch.softmax(self.layer_w, 0)[:, None, None, None] * states).sum(0)
            return self.model.frame_out(self.model.head_forward(h, m)).float()


class ConvModule(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.inp = nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.norm2 = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        y = F.glu(self.inp(self.norm(x)), dim=-1)
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        return self.out(F.silu(self.norm2(y)))


class FeedForward(nn.Sequential):
    def __init__(self, d, mult):
        super().__init__(nn.LayerNorm(d), nn.Linear(d, mult * d), nn.SiLU(), nn.Dropout(0.1), nn.Linear(mult * d, d), nn.Dropout(0.1))


REACH = 100  # attention window either side, frames at 50 fps (2 s): the same in 5 s training crops and in 26 s chunks of a song


def rotary(x):
    """Rotary positions for (B, heads, T, dim)."""
    T, d = x.shape[-2:]
    freq = 10000.0 ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angle = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * freq
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class ConformerBlock(nn.Module):
    """Convolution, attention over nearby frames with rotary positions, feed-forward, each residual."""

    def __init__(self, d, heads=4, k=31):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.heads = heads
        self.conv = ConvModule(d, k)
        self.ffn = FeedForward(d, 4)

    def forward(self, x):
        x = x + self.conv(x)
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        at = torch.arange(x.shape[1], device=x.device)
        near = (at[:, None] - at[None]).abs() <= REACH
        x = x + self.proj(F.scaled_dot_product_attention(rotary(q), rotary(k), v, attn_mask=near).transpose(1, 2).flatten(2))
        return x + self.ffn(x)


class ConvNeXtBlock(nn.Module):
    def __init__(self, d, dilation, k=15):
        super().__init__()
        self.dw = nn.Conv1d(d, d, k, padding=dilation * (k // 2), dilation=dilation, groups=d)
        self.ffn = FeedForward(d, 4)

    def forward(self, x):
        return x + self.ffn(self.dw(x.transpose(1, 2)).transpose(1, 2))


class StudentEncoder(nn.Module):
    """log-mel (B, T, 80) at 100 fps -> three taps (B, T // 2, WIDTH) at 50 fps, the last one the output."""

    def __init__(self, kind):
        super().__init__()
        self.front = nn.Sequential(nn.Conv1d(80, WIDTH, 5, padding=2), nn.GELU(), nn.Conv1d(WIDTH, WIDTH, 4, stride=2, padding=1), nn.GELU())
        if kind in ("conformer", "conformer8"):
            depths = (1, 2, 1) if kind == "conformer" else (2, 4, 2)
            self.stages = nn.ModuleList(nn.Sequential(*(ConformerBlock(WIDTH) for _ in range(n))) for n in depths)
        elif kind == "convnext":
            self.stages = nn.ModuleList(nn.Sequential(*(ConvNeXtBlock(WIDTH, dil) for dil in dils)) for dils in ((1, 1, 2), (1, 2, 4), (1, 2)))
        else:
            raise ValueError("unknown encoder %r" % kind)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, mel):
        x = self.front(mel.transpose(1, 2)).transpose(1, 2)
        taps = []
        for stage in self.stages:
            x = stage(x)
            taps.append(x)
        taps[-1] = self.norm(x)
        return taps


class WhisperTiny(nn.Module):
    """The encoder of whisper-tiny on windows of any length up to 30 s: (B, S) -> (B, S // 320, 384). While training, a crop takes the learned
    positions of a random stretch of the 30 s, so all of them are trained."""

    def __init__(self, cache_dir=".cache/hf"):
        super().__init__()
        from transformers import WhisperModel
        self.net = WhisperModel.from_pretrained("openai/whisper-tiny", cache_dir=cache_dir, dtype=torch.float32, attn_implementation="sdpa").encoder
        self.net.requires_grad_(True)
        self.mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=400, hop_length=160, n_mels=80, f_min=0, f_max=8000, norm="slaney", mel_scale="slaney")

    def forward(self, wav):
        with torch.autocast("cuda", enabled=False):
            m = self.mel(wav.float())[:, :, : wav.shape[1] // 160].clamp_min(1e-10).log10()
            m = (torch.maximum(m, m.amax((1, 2), keepdim=True) - 8) + 4) / 4
        x = F.gelu(self.net.conv2(F.gelu(self.net.conv1(m)))).transpose(1, 2)
        places = self.net.embed_positions.weight
        at = int(torch.randint(len(places) - x.shape[1] + 1, ())) if self.training else 0
        x = x + places[at: at + x.shape[1]]
        for layer in self.net.layers:
            x = layer(x, None, layer_head_mask=None)[0]
        return self.net.layer_norm(x)


class ConvContext(nn.Module):
    """Stands in for the head's BiGRU, called the same way: the encoder already sees the whole crop, so local 100 fps context is enough."""

    def __init__(self, d):
        super().__init__()
        self.blocks = nn.Sequential(*(ConvNeXtBlock(d, dil) for dil in (1, 2, 4)))
        self.out = nn.Linear(d, 2 * d)

    def forward(self, x):
        return (self.out(self.blocks(x)),)


def spec_mask(m, bands=2, band=12, spans=2, span=20):
    """SpecAugment: per crop, `bands` stripes of up to `band` mels and `spans` stretches of up to `span` frames set to the crop's mean (0)."""
    for axis, count, widest in ((2, bands, band), (1, spans, span)):
        n = m.shape[axis]
        at = torch.arange(n, device=m.device)
        for _ in range(count):
            width = torch.rand(len(m), 1, device=m.device) * widest
            lo = torch.rand(len(m), 1, device=m.device) * (n - width)
            m = m.masked_fill(((at >= lo) & (at < lo + width)).unsqueeze(3 - axis), 0.0)
    return m


class StudentBoundary(BoundaryModel):
    """context: "gru" (BoundaryModel's head) or "conv" (75 instead of 290 ms per training step on an RTX 3060)."""

    def __init__(self, encoder, context="gru"):
        teachers = [Teacher(t) for t in encoder.split(":")[1].split("+")] if encoder.startswith("frozen:") else []
        whisper = encoder == "whisper"
        super().__init__(None, cached_dim=sum(t.dim for t in teachers) or (384 if whisper else WIDTH))
        self.teachers = nn.ModuleList(teachers)
        self.mixes = nn.ParameterList(nn.Parameter(torch.zeros(t.layers)) for t in teachers)
        self.encoder = None if teachers else WhisperTiny() if whisper else StudentEncoder(encoder)
        self.taps = None  # of the last batch, for feature copying
        self.mask_mel = False  # SpecAugment on the log-mel while training
        if context == "conv":
            self.gru = ConvContext(self.gru.hidden_size)

    def features(self, wav):
        T = wav.shape[1] // 160
        m = self.logmel(wav)[:, :T]
        if self.mask_mel and self.training:
            m = spec_mask(m)
        if isinstance(self.encoder, WhisperTiny):
            return self.encoder(wav), m
        if self.encoder is not None:
            self.taps = self.encoder(m)
            return self.taps[-1], m
        mixed = [(torch.softmax(w, 0)[:, None, None, None] * t(wav)).sum(0) for t, w in zip(self.teachers, self.mixes)]
        return torch.cat(mixed, dim=-1), m


def student_state(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith("teachers.")}
