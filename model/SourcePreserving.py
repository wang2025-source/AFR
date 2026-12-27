"""Keep an explicit source path and bound local synthesis by observed contrast."""
import torch
from torch import nn
import torch.nn.functional as F
from .InteractiveFusion import InteractiveFusion,up,head
from .ops import avg, remap


def source_path(r,v):
    # Direct path has no trainable head, but uses the current geometric alignment.
    base=.98*torch.maximum(v,r-.17)+.01*(r+v)
    return remap(base,r,v,.28)


class SourcePreserving(InteractiveFusion):
    def __init__(self):
        super().__init__()
        self.route=nn.Sequential(nn.Conv2d(38,32,3,padding=1),nn.SiLU(),
                                 nn.Conv2d(32,16,3,padding=2,dilation=2),nn.SiLU(),head(16,3))
        self.direct=True

    def render(self,reg,v,latent,fields):
        restore,threshold,blend,fine,mid,offset=fields.chunk(6,1)
        reg=(reg+.65*restore*(reg-avg(reg,3))).clamp(0,1)
        pair=torch.cat([reg,v],1)
        high=pair-avg(pair,3)
        band=avg(pair,3)-avg(pair,9)
        evidence=F.avg_pool2d(torch.cat([pair,high.abs()*20,band.abs()*12],1),4)
        gate,ir_gate,vis_gate=up(self.route(torch.cat([latent,evidence],1)),v).chunk(3,1)
        # Smooth spatial tone controls so that local variations encode edges only.
        smooth=lambda x:up(F.avg_pool2d(x,8),v)
        stats=torch.cat([latent.mean((2,3)),latent.std((2,3))],1)
        bias,amount,gain,mix=self.tone(stats).tanh()[:,:,None,None].chunk(4,1)
        th=.17+.045*bias+.045*smooth(threshold)
        alpha=(.033+.015*mix+.012*smooth(blend)).clamp(.006,.08)
        base=torch.lerp(torch.maximum(reg-th,v),.5*(reg+v),alpha)
        z=remap(base,reg,v,.32+.16*amount)
        mean=lambda x:x.mean((2,3),keepdim=True)
        change=(.10+.055*gain)*(z-mean(z))+.38*(.5*(mean(reg)+mean(v))-mean(z))
        room=torch.where(change>0,1-z,z).clamp_min(1e-6)
        z=z+room*torch.tanh(change/room)
        if self.direct:
            z=torch.lerp(source_path(reg,v),z,.2+.55*smooth(gate).sigmoid())
        # Inject only details that are underrepresented in the base image.
        def transfer(src,current,field):
            strength=avg(src.abs(),5)
            deficit=(strength-avg(current.abs(),5)).relu()/(strength+.004)
            weights=torch.cat([ir_gate,vis_gate],1).softmax(1)
            return ((src-current)*deficit*weights).sum(1,keepdim=True)*(.65+.35*field)
        delta=transfer(high,z-avg(z,3),fine)+.65*transfer(band,avg(z,3)-avg(z,9),mid)
        delta=delta*(.8+.2*offset)
        return reg,(z+(delta-avg(delta,9)).clamp(-.045,.045)).clamp(0,1)
