"""Refine only missing local edge energy, preserving the source path elsewhere."""
import torch
from torch.nn import functional as F
from .DirectionalFusion import DirectionalFusion, differences, adjoint, up
from .IterativeBands import IterativeMatch
from .SourcePreserving import SourcePreserving
from .ops import avg


class SelectiveEdges(DirectionalFusion):
    def make_matcher(self):
        matcher = IterativeMatch()
        matcher.resample_supervision = True
        return matcher

    def render(self, reg, v, latent, fields):
        reg, z = SourcePreserving.render(self, reg, v, latent, fields)
        if not self.gradient_enabled:
            return reg, z
        a, b, c = differences(torch.cat([reg, v, z])).chunk(3)
        def energy(t):
            return (t.square().sum(1, keepdim=True) + 1e-8).sqrt()
        ea, eb, ec = energy(a), energy(b), energy(c)
        inputs = torch.cat([reg, v, z, 12*ea, 12*eb, 12*ec,
                            8*energy(a-c), 8*energy(b-c), 100*(a*b).sum(1,keepdim=True)], 1)
        logits = self.flux(torch.cat([latent, F.avg_pool2d(inputs, 4)], 1))
        ir, vis, step = up(logits, z).chunk(3, 1)
        sa, sb, sc = avg(torch.cat([a,b,c]).abs(), 3).chunk(3)
        strength = torch.maximum(sa, sb)
        missing = (strength-sc).relu()/(strength+.004)
        # Avoid changing flat regions or adding a second edge to a strong contour.
        support = ((strength-.005)/.025).clamp(0,1)
        alpha = (ir-vis+4*(sa-sb)/(sa+sb+.004)).sigmoid()
        flux = .18*step.sigmoid()*support*missing*(torch.lerp(b,a,alpha)-c)
        return reg, (z+adjoint(flux).clamp(-.018,.018)).clamp(0,1)
