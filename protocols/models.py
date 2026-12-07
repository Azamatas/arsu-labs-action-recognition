"""How each model is prepared for a protocol: input preprocessing, construction, FIN pretraining, learning rate.

    spec = make("bitfin", features="acc7")         # or bifin, tinyhar, tinierhar, cnn_ignatov, knn, logreg, ...
    spec.setup(xtr, ctx)                            # statistics of the training windows
    model = spec.build(channels, length, n_classes, ctx, seed)   # pretrains and freezes the FIN if configured
    spec.inputs(x)                                  # tuple of arrays the model takes

Neural specs return torch modules trained by bifin.train; classical specs (spec.classical = True) are fitted by the
protocol with baseline.classical.common.fit_predict.
"""
import hashlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from bifin import config, cost, features, model as fin_model, spectral, targets, train
from baseline import resnet1d, tinierhar, tinyhar
from baseline.classical import MODELS as CLASSICAL, common as classical_common
from baseline import cnn_ignatov

NEURAL = ("bifin", "bitfin", "tinyhar", "tinierhar", "resnet1d", "cnn_ignatov")


@dataclass
class Context:
    """What the protocol tells the model: the autocorrelation lag range of the imitation targets and which single
    axes the FIN is pretrained on (default: every channel of every training window)."""
    max_lag: int
    pretrain_axes: Callable = field(default=lambda xtr, seed, spec: xtr.reshape(-1, xtr.shape[-1]))


class FINSpec:
    classical = False

    def __init__(self, cfg, family):
        self.cfg, self.family = cfg, family
        self.lr = None
        self.info = {}

    def id(self):
        return f"bifin-{self.cfg.name()}"  # by configuration, whichever preset it started from

    def setup(self, xtr, ctx):
        self.std = features.Standardiser(features.compute(xtr, self.cfg.features))
        # window_norm: a window's s.d. is floored at 0.1 x the channel's s.d. over the training windows, so a still
        # window's sensor noise is not blown up to unit variance
        self.floor = 0.1 * xtr.std(axis=(0, 2), keepdims=True)

    def fin_input(self, x):
        """What the FIN sees: the raw window, or with window_norm each channel over its own (floored) s.d."""
        if self.cfg.window_norm:
            x = x / np.maximum(x.std(axis=2, keepdims=True), self.floor)
        return x  # unchanged without window_norm, so earlier configurations pretrain exactly as before

    def inputs(self, x):
        return self.fin_input(x).astype(np.float32), self.std(features.compute(x, self.cfg.features))  # features of the raw window

    def build(self, channels, length, n_classes, ctx, seed, xtr=None):
        train.seed_all(seed)
        m = fin_model.build(self.cfg, channels, n_classes).to(train.DEV)
        self.frozen = ()
        if self.cfg.random_frozen:  # control: random filters, never trained
            train.freeze(m.fin)
            self.frozen = (m.fin,)
        elif self.cfg.pretrained:
            axes = ctx.pretrain_axes(self.fin_input(xtr), seed, self)
            self.info["imitation_mse"] = train.pretrain_fin(m.fin, axes, ctx.max_lag, seed)
            if self.cfg.finetune:
                m.fin_lr_scale = self.cfg.finetune  # bifin.train.adam: the FIN at lr x finetune, the head at lr
            else:
                train.freeze(m.fin)
                self.frozen = (m.fin,)
            if self.cfg.circular:
                sample = axes[np.random.default_rng(seed).choice(len(axes), min(5000, len(axes)), replace=False)]
                self.info["spectral_error"] = spectral.max_relative_error(m.fin, sample)
        train.seed_all(seed)  # the head starts from the same initial weights whatever the pretraining did
        fin_model.glorot_(m.hidden), fin_model.glorot_(m.out)
        p_conv, f_conv = cost.conv_form(self.cfg, channels, length, n_classes)
        self.info.update(params=p_conv, mflops=f_conv / 1e6)
        if self.cfg.circular:
            p_spec, f_spec = cost.spectral_form(self.cfg, channels, length, n_classes)
            self.info.update(params_spectral=p_spec, mflops_spectral=f_spec / 1e6)
        return m

    def config(self):
        return self.cfg.as_dict()


class TinySpec:
    """TinyHAR (unpadded convolutions, as the authors' code), TinierHAR or ResNet1D on the per-channel standardised
    signal."""
    classical = False

    def __init__(self, family):
        self.family, self.lr, self.info, self.frozen = family, None, {}, ()

    def id(self):
        return self.family

    def setup(self, xtr, ctx):
        self.mu = xtr.mean(axis=(0, 2), keepdims=True)
        self.sd = xtr.std(axis=(0, 2), keepdims=True) + 1e-8

    def inputs(self, x):
        return (((x - self.mu) / self.sd).astype(np.float32),)

    def build(self, channels, length, n_classes, ctx, seed, xtr=None):
        train.seed_all(seed)
        if self.family == "tinyhar":
            m = tinyhar.TinyHAR(channels, length, n_classes, pad=0)
        elif self.family == "tinierhar":
            m = tinierhar.TinierHAR(channels, length, n_classes)
        else:
            m = resnet1d.ResNet1D(channels, n_classes)
        self.info["params"] = cost.count(m)
        return m.to(train.DEV)

    def config(self):
        return {"tinyhar": {"pad": 0}, "tinierhar": {"m": 4, "n": 16},
                "resnet1d": {"filters": [64, 128, 128]}}[self.family]


class FeatureSpec:
    """Control: the standardised statistical features alone into the FIN classifier's head (Dense ReLU, Dropout 0.5,
    Glorot initialisation), no FIN: how much of a FIN model's accuracy the features carry by themselves."""
    classical = False

    def __init__(self, feats, head=64):
        self.feats, self.head, self.lr, self.info, self.frozen = feats, head, None, {}, ()

    def id(self):
        return f"features-{self.feats}-h{self.head}"

    def setup(self, xtr, ctx):
        self.std = features.Standardiser(features.compute(xtr, self.feats))

    def inputs(self, x):
        return (self.std(features.compute(x, self.feats)),)

    def build(self, channels, length, n_classes, ctx, seed, xtr=None):
        import torch.nn as nn

        train.seed_all(seed)
        k = features.size(self.feats)
        m = nn.Sequential(nn.Linear(k, self.head), nn.ReLU(), nn.Dropout(0.5), nn.Linear(self.head, n_classes))
        fin_model.glorot_(m)
        flops = cost._feature_flops(self.feats, length) + 2 * (k * self.head + self.head * n_classes)
        self.info.update(params=cost.count(m), mflops=flops / 1e6)
        return m.to(train.DEV)

    def config(self):
        return {"features": self.feats, "head": self.head, "dropout": 0.5}


class CNNSpec:
    """Ignatov's CNN with the 40 statistical features ('acc40') or the 9 imitation targets of the FIN ('imitated9')."""
    classical = False

    def __init__(self, feats="acc40"):
        self.feats, self.lr, self.info, self.frozen = feats, cnn_ignatov.LR, {}, ()

    def id(self):
        return f"cnn_ignatov-{self.feats}"

    def _features(self, x):
        if self.feats == "imitated9":
            return np.concatenate([targets.imitated(x[:, a], self.max_lag) for a in range(3)], axis=1)
        return features.compute(x, self.feats)

    def setup(self, xtr, ctx):
        self.max_lag = ctx.max_lag
        self.std = features.Standardiser(self._features(xtr))

    def inputs(self, x):
        return cnn_ignatov.centred(x).astype(np.float32), self.std(self._features(x))

    def build(self, channels, length, n_classes, ctx, seed, xtr=None):
        train.seed_all(seed)
        n_feat = 9 if self.feats == "imitated9" else features.size(self.feats)
        m = cnn_ignatov.IgnatovCNN(channels, length, n_feat, n_classes)
        self.info["params"] = cost.count(m)
        return m.to(train.DEV)

    def config(self):
        return {"features": self.feats}


class EncoderSpec:
    """A large pretrained encoder (baseline.pretrained), frozen, with the same head as the FIN classifier
    (Dense 128 ReLU, Dropout 0.5) on its standardised embedding. Embeddings are computed once and cached."""
    classical = False
    _encoders = {}

    def __init__(self, family):
        self.family, self.lr, self.info, self.frozen = family, None, {}, ()

    def id(self):
        return f"{self.family}-frozen"

    @property
    def encoder(self):
        if self.family not in self._encoders:
            from baseline.pretrained import ENCODERS
            self._encoders[self.family] = ENCODERS[self.family]()
        return self._encoders[self.family]

    def setup(self, xtr, ctx):
        self.std = features.Standardiser(self.encoder.embed(xtr))

    def inputs(self, x):
        return (self.std(self.encoder.embed(x)),)

    def build(self, channels, length, n_classes, ctx, seed, xtr=None):
        import torch.nn as nn

        train.seed_all(seed)
        d = len(self.std.mu)
        m = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, n_classes))
        fin_model.glorot_(m)
        p_enc, f_enc = self.encoder.cost(np.zeros((1, channels, length), np.float32))
        self.info.update(params=p_enc + cost.count(m), mflops=f_enc + 2 * (d * 128 + 128 * n_classes) / 1e6,
                         encoder_params=p_enc)
        return m.to(train.DEV)

    def config(self):
        return {"encoder": self.family, "head": 128, "dropout": 0.5}


class CrossHARSpec:
    """CrossHAR (baseline.crosshar): self-supervised pretraining of its encoder on the protocol's unlabelled training
    windows, then its transformer classifier on the frozen per-time-step embeddings."""
    classical = False

    def __init__(self):
        self.lr, self.info, self.frozen, self.seed = None, {}, (), 0
        self._emb = {}

    def id(self):
        return "crosshar"

    def setup(self, xtr, ctx):
        from baseline import crosshar

        self.encoder = crosshar.pretrain(xtr, crosshar.PRETRAIN_SEED)
        self._emb = {}

    def inputs(self, x):
        from baseline import crosshar

        key = hashlib.sha1(np.ascontiguousarray(x, np.float32).tobytes()).hexdigest()
        if key not in self._emb:
            self._emb[key] = crosshar.embed(self.encoder, x)
        return (self._emb[key],)

    def build(self, channels, length, n_classes, ctx, seed, xtr=None):
        import torch
        from torch.utils.flop_counter import FlopCounterMode

        from baseline import crosshar

        train.seed_all(seed)
        m = crosshar.classifier(n_classes).to(train.DEV)
        x1 = torch.zeros((1, length, channels), device=train.DEV)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            self.encoder.output_embed = True
            m.eval()(self.encoder(x1))
            self.encoder.output_embed = False
        m.train()
        self.info.update(params=cost.count(self.encoder) + cost.count(m), mflops=fc.get_total_flops() / 1e6,
                         pretrain_steps=crosshar.PRETRAIN_STEPS)
        return m

    def config(self):
        return {"pretrain_steps": 32000, "batch": 512, "seq_len_note": "60 (paper: 120)"}


class ClassicalSpec:
    classical = True

    def __init__(self, family, feats):
        self.family, self.feats, self.module, self.info = family, feats, CLASSICAL[family], {}

    def id(self):
        return f"{self.family}-{self.feats}"

    def features(self, x, ctx):
        return classical_common.compute(x, self.feats, ctx.max_lag)

    def fit_predict(self, xtr, ytr, tests, seed, ctx):
        """tests: {name: windows}. Returns {name: predictions}."""
        f = {k: self.features(v, ctx) for k, v in tests.items()}
        return classical_common.fit_predict(self.module.make, self.module.scale(self.feats), self.features(xtr, ctx),
                                            ytr, f, seed, shuffle=self.module.SHUFFLE)

    def config(self):
        return {"features": self.feats}


def make(name, **opts):
    """opts: ModelConfig fields for bifin / bitfin (None = preset value); features for cnn_ignatov and classical."""
    if name in config.PRESETS:
        return FINSpec(config.preset(name, **opts), name)
    if name in ("tinyhar", "tinierhar", "resnet1d"):
        return TinySpec(name)
    if name == "features_only":
        return FeatureSpec(opts.get("features") or "acc7", opts.get("head") or 64)
    if name == "cnn_ignatov":
        return CNNSpec(opts.get("features") or "acc40")
    if name in ("unimts", "harnet5", "chronos-bolt-small", "chronos-bolt-base"):
        return EncoderSpec(name)
    if name == "crosshar":
        return CrossHARSpec()
    if name in CLASSICAL:
        return ClassicalSpec(name, opts.get("features") or "statistical")
    raise ValueError(name)
