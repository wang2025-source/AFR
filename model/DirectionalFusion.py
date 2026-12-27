"""Orientation-guided matching and a learned gradient-domain fusion update."""
import torch
from torch import nn
from torch.nn import functional as F
from .InteractiveFusion import head,up
from .PyramidMatch import PyramidMatch,conv,warp
from .ops import descriptor, avg
from .SourcePreserving import SourcePreserving


def differences(y):
    dx=F.pad(y[:,:,:,1:]-y[:,:,:,:-1],(0,1,0,0))
    dy=F.pad(y[:,:,1:]-y[:,:,:-1],(0,0,0,1))
    return torch.cat([dx,dy],1)


def adjoint(d):
    # Exact transpose of the two forward differences with zero boundary flux.
    x,y=d.chunk(2,1)
    x,y=x[:,:,:,:-1],y[:,:,:-1]
    return F.pad(x,(1,0,0,0))-F.pad(x,(0,1,0,0))+F.pad(y,(0,0,1,0))-F.pad(y,(0,0,0,1))


class DirectionalMatch(PyramidMatch):
    def __init__(self):
        super().__init__(second_pass=True,context=True)
        self.reciprocal=True
        self.orientation=True
        self.subpixel=nn.Sequential(conv(17,24),conv(24,24,d=2),conv(24,16),head(16,3))

    def forward(self,moved,v,return_features=False):
        (flow,coarse,mid,logits),features=super().forward(moved,v,True)
        if self.orientation:
            aligned=warp(moved,flow)
            # Doubled angles make reversed thermal/visible polarity equivalent.
            a,b=F.avg_pool2d(descriptor(torch.cat([aligned,v])),2).chunk(2)
            n,c,h,w=a.shape
            patches=F.unfold(a,3,padding=1).reshape(n,c,9,h,w)
            corr=(patches*b.unsqueeze(2)).sum(1)
            conf,entropy=features[-2:]
            raw=self.subpixel(torch.cat([a,b,corr,up(conf,a),up(entropy,a)/8],1))
            flow=flow+up(1.5*raw[:,:2].tanh()*raw[:,2:].sigmoid(),flow)
        outputs=flow,coarse,mid,logits
        return (outputs,features) if return_features else outputs


class DirectionalFusion(SourcePreserving):
    def make_matcher(self):
        return DirectionalMatch()

    def __init__(self):
        super().__init__()
        self.gradient_enabled=True
        self.flux=nn.Sequential(conv(32+9,32),conv(32,24,d=2),head(24,6))

    def render(self,reg,v,latent,fields):
        reg,z=super().render(reg,v,latent,fields)
        if not self.gradient_enabled:
            return reg,z
        a,b,c=differences(torch.cat([reg,v,z])).chunk(3)
        energy=lambda g: (g.square().sum(1,keepdim=True)+1e-6).sqrt()
        features=torch.cat([reg,v,z,12*energy(a),12*energy(b),12*energy(c),
                            8*energy(a-c),8*energy(b-c),100*(a*b).sum(1,keepdim=True)],1)
        controls=up(self.flux(torch.cat([latent,F.avg_pool2d(features,4)],1)),z)
        ir,vis,step=controls.chunk(3,1)
        activity=lambda g: (avg(g.abs(),3)+.003).log()
        weights=torch.stack([ir+activity(a),vis+activity(b)],1).softmax(1)
        target=weights[:,0]*a+weights[:,1]*b
        # Two bounded descent steps on gradient agreement with an intensity anchor.
        y=z
        strength=.2*step.sigmoid()
        for _ in range(2):
            change=adjoint(strength*(target-differences(y)))
            y=z+(.82*(y-z)+change).clamp(-.045,.045)
        return reg,y.clamp(0,1)
