"""Multimodal backwards correspondence. dy,dx in pixels of each level."""
import torch
from torch import nn
import torch.nn.functional as F
from .ops import grid, warp, resize_flow


def conv(i,o,stride=1,d=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride,padding=d,dilation=d,bias=False),
                         nn.GroupNorm(4,o),nn.SiLU())


def stem():
    return nn.Sequential(conv(3,24,2),conv(24,24),conv(24,40,2),conv(40,40))


def descriptor(x):
    mu=F.avg_pool2d(x,9,1,4,count_include_pad=False)
    high=x-mu
    sigma=F.avg_pool2d(high.square(),9,1,4,count_include_pad=False).add(.0004).sqrt()
    return torch.cat((x,high/sigma,high.abs()/sigma),1)


def residual(i,scale):
    last=nn.Conv2d(48,2,3,padding=1)
    nn.init.normal_(last.weight,std=.001)
    nn.init.zeros_(last.bias)
    return nn.Sequential(conv(i,64),conv(64,64,d=2),conv(64,64,d=scale),conv(64,48),last)


class NeighborhoodFlow(nn.Module):
    """Predict convex local flow weights from cross-modal match evidence."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(conv(64*2+4,48),conv(48,32,d=2),nn.Conv2d(32,26,1))
        nn.init.constant_(self.net[-1].bias[-1:],-2.)

    def forward(self,u,w,prob,offset,confidence,entropy):
        n,c,h,l=u.shape
        matched=(prob@w.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(u)
        features=torch.cat([u,matched-u,offset,confidence,entropy],1)
        out=self.net(features)
        neighbors=F.unfold(F.pad(offset,(2,2,2,2),mode='replicate'),5).reshape(n,2,25,h,l)
        # Give uncertain neighbors less influence, even on repeated textures.
        reliability=F.unfold(F.pad(confidence,(2,2,2,2),mode='replicate'),5).reshape(n,25,h,l)
        weight=(out[:,:25]+(reliability+.03).log()).softmax(1)
        estimate=(neighbors*weight[:,None]).sum(2)
        return torch.lerp(offset,estimate,out[:,25:].sigmoid())


class PyramidMatch(nn.Module):
    def __init__(self,second_pass=False,context=False):
        super().__init__()
        self.ir=stem()
        self.vis=stem()
        self.deep=nn.Sequential(conv(40,64,2),conv(64,64),conv(64,64,d=2),nn.Conv2d(64,64,1))
        self.local=nn.Conv2d(40,16,1)
        self.propagate=residual(64+2+2,4)
        self.refine=residual(25+32+2,4)
        self.fine=residual(3+3+2,3)
        self.local_enabled=True
        if second_pass:
            self.update=nn.Sequential(conv(25+32+2,32),conv(32,32,d=2),nn.Conv2d(32,2,3,padding=1))
            nn.init.normal_(self.update[-1].weight,std=.001)
            nn.init.zeros_(self.update[-1].bias)

        if context:
            self.context=NeighborhoodFlow()

    def forward(self,moved,v,return_features=False):
        a,b=descriptor(moved),descriptor(v)
        k,q=self.ir(a),self.vis(b)
        deep=self.deep(torch.cat([q,k],0))
        u,w=F.normalize(deep,dim=1,eps=1e-5).chunk(2)
        batch,c,h,width=u.shape
        points=grid(u).flatten(2)
        # All-pairs similarities with a soft displacement prior in coarse pixels.
        pos=points.transpose(1,2)
        dist=(pos.square().sum(2,keepdim=True)+points.square().sum(1,keepdim=True)-2*(pos@points)).clamp_min(0)
        logits=18*(u.flatten(2).transpose(1,2)@w.flatten(2))-dist/14
        if getattr(self,'reciprocal',False):
            # Suppress keys attracting many unrelated queries. A bounded reverse
            # log probability keeps valid many-to-one matches near occlusions.
            logits=logits+.35*logits.log_softmax(1).clamp_min(-8)
        prob=logits.softmax(-1)
        offset=((prob@pos)-pos).transpose(1,2).reshape(batch,2,h,width)
        confidence=prob.amax(-1).reshape(batch,1,h,width)
        entropy=-(prob*prob.clamp_min(1e-9).log()).sum(-1).reshape(batch,1,h,width)
        if hasattr(self,'context') and getattr(self,'context_enabled',True):
            offset=self.context(u,w,prob,offset,confidence,entropy)
        coarse=offset+self.propagate(torch.cat([u,offset,confidence,entropy],1))
        initial=resize_flow(coarse,q.shape[-2:])
        q,k=F.normalize(self.local(torch.cat([q,k],0)),dim=1,eps=1e-5).chunk(2)
        aligned=warp(k,initial)
        patches=F.unfold(aligned,5,padding=2).reshape(batch,16,25,*q.shape[-2:])
        cost=(q.unsqueeze(2)*patches).sum(1)
        if not self.local_enabled:
            cost=torch.zeros_like(cost)
        mid=initial+self.refine(torch.cat([cost,q,aligned,initial/4],1))
        if hasattr(self,'update') and self.local_enabled:
            # Recompute local evidence from the original features at the updated flow.
            aligned=warp(k,mid)
            patch=F.unfold(aligned,5,padding=2).reshape(batch,16,25,*q.shape[-2:])
            scores=(q.unsqueeze(2)*patch).sum(1)
            step=self.update(torch.cat([scores,q,aligned,mid-initial],1))
            mid=mid+.75*step.tanh()
        half=resize_flow(mid,(a.shape[2]//2,a.shape[3]//2))
        feat=torch.cat([warp(F.avg_pool2d(a,2),half),F.avg_pool2d(b,2),half/8],1)
        fine=half+2*self.fine(feat).tanh()
        flow=resize_flow(fine,a.shape[-2:])
        if return_features:
            return (flow,coarse,mid,logits),(q,k,u,w,confidence,entropy)
        return flow,coarse,mid,logits
