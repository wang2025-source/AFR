"""Local shared flow updates (RAFT-inspired) and base/detail fusion (CDDFuse-inspired)."""
import torch
from torch import nn
import torch.nn.functional as F
from .DirectionalFusion import DirectionalMatch, DirectionalFusion, descriptor, conv, head, up, warp
from .SourcePreserving import SourcePreserving
from .ops import avg


class IterativeMatch(DirectionalMatch):
    def __init__(self):
        super().__init__()
        self.band_refiner = nn.Sequential(conv(25,24),conv(24,24,d=2),head(24,10))
        self.iterate = True

    def forward(self,moved,v,return_features=False):
        (flow,coarse,mid,logits),features=super().forward(moved,v,True)
        if self.iterate:
            b=F.avg_pool2d(descriptor(v),2)
            n,c,h,w=b.shape
            state=b.new_zeros(n,8,h,w)
            for i in range(2):
                a=F.avg_pool2d(descriptor(warp(moved,flow)),2)
                patches=F.unfold(a,3,padding=1).reshape(n,c,9,h,w)
                corr=(patches*b.unsqueeze(2)).sum(1)
                conf,entropy=features[-2:]
                x=torch.cat([a,b,corr,up(conf,b),up(entropy,b)/8,state],1)
                delta,state=self.band_refiner(x).tanh().split([2,8],1)
                flow=flow+(.85/(i+1))*up(delta,v)
        result=flow,coarse,mid,logits
        return (result,features) if return_features else result


class IterativeBands(DirectionalFusion):
    def make_matcher(self):
        return IterativeMatch()

    def __init__(self):
        super().__init__()
        self.base_net=nn.Sequential(conv(35,24),conv(24,16,d=2),head(16,2))
        self.detail_net=nn.Sequential(conv(38,24),conv(24,16),head(16,3))
        self.bands=True

    def render(self,reg,v,latent,fields):
        reg,z=SourcePreserving.render(self,reg,v,latent,fields)
        if not self.bands:
            return reg,z
        pair=torch.cat([reg,v,z],1)
        base=avg(pair,9)
        high=pair-avg(pair,3)
        mid=pair-base-high
        pool=lambda t:F.avg_pool2d(t,4)
        tone,blend=up(self.base_net(torch.cat([latent,pool(base)],1)),v).chunk(2,1)
        evidence=pool(torch.cat([high.abs()*24,mid.abs()*12],1))
        g,h,m=up(self.detail_net(torch.cat([latent,evidence],1)),v).chunk(3,1)
        def inject(band,gate):
            a,b,c=band.chunk(3,1)
            ea,eb,ec=avg(band.abs(),5).chunk(3,1)
            alpha=(5*(ea-eb)/(ea+eb+.004)+gate).sigmoid()
            deficit=(torch.maximum(ea,eb)-ec).relu()/(ea+eb+.004)
            return deficit*(torch.lerp(b,a,alpha)-c)
        dark,light,current=base.chunk(3,1)
        low=.045*tone.tanh()+.18*blend.tanh()*(.5*(dark+light)-current)
        delta=.55*inject(high,h)+.35*inject(mid,m)
        y=z+avg(low,9)+(delta-avg(delta,9)).clamp(-.04,.04)
        if self.gradient_enabled:
            sharpened=self.sharpen(reg,v,z,latent)
            y=y+(g-1.2).sigmoid()*(sharpened-z)
        return reg,y.clamp(0,1)

    def sharpen(self,reg,v,z,latent):
        from .DirectionalFusion import differences,adjoint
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
        return y.clamp(0,1)
