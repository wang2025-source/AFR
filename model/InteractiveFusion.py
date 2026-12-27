"""Two-scale feature exchange with fusion-conditioned displacement correction."""
import torch
from torch import nn
from torch.nn import functional as F
from .PyramidMatch import PyramidMatch,conv,descriptor,resize_flow,warp
from .ops import avg, remap


def up(x,ref):
    return F.interpolate(x,ref.shape[-2:],mode='bilinear',align_corners=False)


def head(channels,n):
    out=nn.Conv2d(channels,n,3,padding=1)
    nn.init.normal_(out.weight,std=.001)
    nn.init.zeros_(out.bias)
    return out


class Exchange(nn.Module):
    """Pixel-wise modality gates and contextual residuals at a single scale."""
    def __init__(self,n):
        super().__init__()
        self.mix=nn.Sequential(conv(3*n+2,n),conv(n,n,d=2),nn.Conv2d(n,2*n,1))

    def forward(self,q,k,certainty):
        gate,delta=self.mix(torch.cat([q,k,(q-k).abs(),certainty],1)).chunk(2,1)
        return torch.lerp(q,k,gate.sigmoid())+.25*delta


class InteractiveFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.matcher=self.make_matcher()
        self.matcher.reciprocal=True
        self.global_mix=Exchange(64)
        self.local_mix=Exchange(16)
        self.bridge=nn.Sequential(conv(64+16+6,64),conv(64,64,d=2),conv(64,48))
        self.feedback=nn.Sequential(conv(48+32+2,48),conv(48,32),head(32,3))
        self.decoder=nn.Sequential(conv(48+16+6,64),conv(64,48,d=2),conv(48,32))
        self.detail=nn.Sequential(conv(32+6,24),conv(24,16),head(16,6))
        self.tone=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
        self.use_feedback=True
        self.use_features=True

    def make_matcher(self):
        return PyramidMatch(second_pass=True,context=True)

    def predict(self,ir,v):
        geometry,features=self.matcher(ir,v,return_features=True)
        flow,_,_,_=geometry
        q,k,u,w,conf,entropy=features
        certainty=torch.cat([conf,entropy/8],1)
        reliability=up(certainty,q)
        aligned=warp(k,resize_flow(flow,k.shape[-2:]))
        coarse=self.global_mix(u,warp(w,resize_flow(flow,w.shape[-2:])),certainty)
        local=self.local_mix(q,aligned,reliability)
        vis=descriptor(v)
        pair=torch.cat([descriptor(warp(ir,flow)),vis],1)
        joint=self.bridge(torch.cat([up(coarse,q),local,F.avg_pool2d(pair,4)],1))
        # Both directions are differentiable. Always resample the original IR.
        out=self.feedback(torch.cat([joint,q,aligned,reliability],1))
        correction=1.6*up(out[:,:2].tanh()*out[:,2:].sigmoid(),v)
        refined=flow+correction if self.use_feedback else flow
        reg=warp(ir,refined)
        updated=self.local_mix(q,warp(k,resize_flow(refined,k.shape[-2:])),reliability)
        pair=torch.cat([descriptor(reg),vis],1)
        exchanged=torch.cat([joint,updated],1)
        if not self.use_features:
            exchanged=torch.zeros_like(exchanged)
        latent=self.decoder(torch.cat([exchanged,F.avg_pool2d(pair,4)],1))
        half=F.avg_pool2d(pair,2)
        fields=up(self.detail(torch.cat([up(latent,half),half],1)),v).tanh()
        reg,fused=self.render(reg,v,latent,fields)
        return geometry,refined,reg,fused

    def render(self,reg,v,latent,fields):
        restore,threshold,blend,fine,mid,offset=fields.chunk(6,1)
        reg=(reg+.65*restore*(reg-avg(reg,3))).clamp(0,1)
        stats=torch.cat([latent.mean((2,3)),latent.std((2,3))],1)
        bias,amount,gain,mix=self.tone(stats).tanh()[:,:,None,None].chunk(4,1)
        # A continuous learned exposure replaces the discrete candidate search.
        th=(.17+.08*bias+.12*threshold).clamp(0,.32)
        alpha=(.04+.035*mix+.04*blend).clamp(.005,.15)
        y=torch.lerp(torch.maximum(reg-th,v),.5*(reg+v),alpha)
        diff=reg-v
        low=avg(diff,3)
        residual=.55*fine*(diff-low)+.35*mid*(low-avg(low,9))+.025*offset
        y=(y+residual-avg(residual,9)).clamp(0,1)
        z=remap(y,reg,v,.32+.25*amount)
        mean=lambda x:x.mean((2,3),keepdim=True)
        change=(.10+.12*gain)*(z-mean(z))+.5*(.5*(mean(reg)+mean(v))-mean(z))
        room=torch.where(change>0,1-z,z).clamp_min(1e-6)
        fused=(z+room*torch.tanh(change/room)).clamp(0,1)
        return reg,fused

    def forward(self,ir_img,vis_img):
        _,_,reg,y=self.predict(ir_img,vis_img)
        return dict(reg_recon_ir_gradient=reg,unreg_fus_img=y)
