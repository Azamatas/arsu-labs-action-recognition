"""A trained FIN classifier as one module from the raw window to the logits, for phones (TFLite / QNN).
"""
import copy

import torch
import torch.nn as nn

from . import features as feats


class OnDevice(nn.Module):
    def __init__(self, clf, std, features="acc7", t=60, spectral_form=True, fft=False):
        super().__init__()
        self.clf, self.features = copy.deepcopy(clf).eval(), features
        if spectral_form:
            self.clf.fin.to_spectral(t, fft)
        self.register_buffer("mu", torch.as_tensor(std.mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(std.sd, dtype=torch.float32))

    def forward(self, x):
        return self.clf(x, (feats.compute(x, self.features) - self.mu) / self.sd)
