"""Large pretrained encoders used as frozen feature extractors (the counterpart of our frozen FIN).

    enc = ENCODERS["unimts"]()
    emb = enc.embed(x)        # (n, C, T) windows at 20 Hz in m/s^2 and rad/s -> (n, d) float32, cached on disk

Weights live in pretrained/<name>/ and the authors' code in pretrained/code/ (both downloaded, not in git; see
SOURCE.txt in each folder). Checkpoints are loaded with weights_only=True.

UniMTS (Zhang et al., NeurIPS 2024): spatio-temporal graph network over 22 body joints, pretrained on motion time
series synthesised from skeletons; the released checkpoint uses the accelerometer only (3 inputs per joint) and
10 s at 20 Hz. As in the authors' code, shorter windows are wrap-padded to 200 samples. The phone's position is not
given to the model per dataset, so the accelerometer is placed on the joints of both thighs and the lower spine
(1, 5, 9: trouser pocket or waist), the placements the authors use for phone datasets.

SSL-Wearables / harnet5 (Yuan et al., npj Digital Medicine 2024): ResNet pretrained self-supervised (multi-task) on
~700k person-days of UK Biobank wrist accelerometry, 5 s windows at 30 Hz in g. The accelerometer is resampled from
20 to 30 Hz (polyphase 3/2), converted to g and wrap-padded to 150 samples; embedding = its 512 pooled features.

Chronos-Bolt (Ansari et al. 2024; small 48M, base 205M parameters): T5 encoder of a forecasting foundation model for
univariate series. Every channel (accelerometer and gyroscope) is embedded on its own; the encoder outputs (patches
and the [REG] token) are averaged and the six channel vectors concatenated.
"""
import hashlib
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRETRAINED = os.path.join(ROOT, "pretrained")
CACHE = os.path.join(PRETRAINED, "embeddings")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Encoder:
    """Shared: embeddings cached by content hash, cost counted on one window."""
    name = ""

    def _embed(self, x):
        raise NotImplementedError

    def embed(self, x):
        key = hashlib.sha1(np.ascontiguousarray(x, np.float32).tobytes()).hexdigest()[:16]
        path = os.path.join(CACHE, f"{self.name}_{key}.npy")
        if os.path.exists(path):
            return np.load(path)
        emb = self._embed(np.asarray(x, np.float32)).astype(np.float32)
        os.makedirs(CACHE, exist_ok=True)
        np.save(path, emb)
        return emb

    def cost(self, x1):
        """(parameters, MFLOPs) of the encoder for one window, by torch.utils.flop_counter."""
        from torch.utils.flop_counter import FlopCounterMode

        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            self._embed(np.asarray(x1, np.float32))
        return sum(p.numel() for p in self.net.parameters()), fc.get_total_flops() / 1e6


def _code(*parts):
    path = os.path.join(PRETRAINED, "code", *parts)
    if path not in sys.path:
        sys.path.insert(0, path)


class UniMTS(Encoder):
    name = "unimts"
    JOINTS, LENGTH = (1, 5, 9), 200

    def __init__(self):
        _code("UniMTS", "UniMTS-main")
        from model import ST_GCN_18  # the authors' encoder definition

        state = torch.load(os.path.join(PRETRAINED, "UniMTS", "checkpoint", "UniMTS.pth"), map_location="cpu",
                           weights_only=True)
        self.net = ST_GCN_18(in_channels=3)
        self.net.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("acc.")})
        self.net.eval().to(DEV)

    def graph(self, x):
        """(n, C, T) -> (n, 3, 200, 22, 1): accelerometer on JOINTS, wrap-padded in time."""
        acc = np.asarray(x[:, :3], np.float32)
        reps = -(-self.LENGTH // acc.shape[-1])
        acc = np.tile(acc, (1, 1, reps))[..., :self.LENGTH]
        g = np.zeros((len(x), 3, self.LENGTH, 22, 1), np.float32)
        for j in self.JOINTS:
            g[:, :, :, j, 0] = acc
        return torch.as_tensor(g)

    @torch.no_grad()
    def _embed(self, x, batch=256):
        out = [self.net(self.graph(x[i:i + batch]).to(DEV)).flatten(1).cpu() for i in range(0, len(x), batch)]
        return torch.cat(out).numpy()


class SSLWearables(Encoder):
    name = "harnet5"
    G = 9.80665

    def __init__(self):
        _code("ssl-wearables", "ssl-wearables-main")
        from sslearning.models.accNet import Resnet  # the authors' network

        self.net = Resnet(output_size=2, is_eva=True, epoch_len=5, resnet_version=1).feature_extractor
        state = torch.load(os.path.join(PRETRAINED, "code", "ssl-wearables", "ssl-wearables-main", "model_check_point",
                                        "mtl_5_best.mdl"), map_location="cpu", weights_only=True)
        prefix = "module.feature_extractor."
        self.net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
        self.net.eval().to(DEV)

    @torch.no_grad()
    def _embed(self, x, batch=1024):
        from scipy.signal import resample_poly

        acc = resample_poly(x[:, :3], 3, 2, axis=-1) / self.G  # 20 -> 30 Hz, m/s^2 -> g
        acc = np.tile(acc, (1, 1, -(-150 // acc.shape[-1])))[..., :150].astype(np.float32)
        out = [self.net(torch.as_tensor(acc[i:i + batch], device=DEV)).flatten(1).cpu()
               for i in range(0, len(acc), batch)]
        return torch.cat(out).numpy()


class ChronosBolt(Encoder):
    def __init__(self, size):
        from chronos import BaseChronosPipeline

        self.name = f"chronos-bolt-{size}"
        self.pipe = BaseChronosPipeline.from_pretrained(os.path.join(PRETRAINED, f"chronos-bolt-{size}"),
                                                        device_map=str(DEV))
        m = self.pipe.model  # only the parts the embedding uses count as parameters (not the forecasting decoder)
        self.net = torch.nn.ModuleList([m.input_patch_embedding, m.instance_norm, m.encoder])

    @torch.no_grad()
    def _embed(self, x, batch=4096):
        n, c, t = x.shape
        flat = torch.as_tensor(x.reshape(n * c, t))
        out = [self.pipe.embed(flat[i:i + batch])[0].float().mean(1).cpu() for i in range(0, len(flat), batch)]
        return torch.cat(out).reshape(n, -1).numpy()


ENCODERS = {"unimts": UniMTS, "harnet5": SSLWearables, "chronos-bolt-small": lambda: ChronosBolt("small"),
            "chronos-bolt-base": lambda: ChronosBolt("base")}
