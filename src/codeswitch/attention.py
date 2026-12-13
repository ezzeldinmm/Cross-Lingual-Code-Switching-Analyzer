"""Encoder-decoder Transformer using basic PyTorch operations; True means allowed."""
import math
import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self,width,heads,dropout=0.1):
        super().__init__()
        if width%heads:raise ValueError("Width must be divisible by heads")
        self.heads=heads;self.depth=width//heads
        self.q=nn.Linear(width,width);self.k=nn.Linear(width,width);self.v=nn.Linear(width,width)
        self.out=nn.Linear(width,width);self.dropout=nn.Dropout(dropout)
    def forward(self,query,key,value,allowed,return_weights=False):
        b,t,_=query.shape
        def split(x):return x.reshape(b,-1,self.heads,self.depth).transpose(1,2)
        q,k,v=split(self.q(query)),split(self.k(key)),split(self.v(value))
        scores=q@k.transpose(-2,-1)/math.sqrt(self.depth)
        weights=scores.masked_fill(~allowed,float("-inf")).softmax(-1)
        attended=self.dropout(weights)@v
        output=self.out(attended.transpose(1,2).contiguous().reshape(b,t,-1))
        return (output,weights) if return_weights else output


class PositionEncoding(nn.Module):
    def __init__(self,width,limit=512):
        super().__init__()
        position=torch.arange(limit).unsqueeze(1)
        scale=torch.exp(torch.arange(0,width,2)*(-math.log(10000.0)/width))
        table=torch.zeros(limit,width)
        table[:,0::2]=torch.sin(position*scale)
        table[:,1::2]=torch.cos(position*scale[:table[:,1::2].shape[1]])
        self.register_buffer("table",table.unsqueeze(0))
    def forward(self,x):return x+self.table[:,:x.shape[1]]


class EncoderBlock(nn.Module):
    def __init__(self,width,heads,ff_dim,dropout):
        super().__init__()
        self.attention=MultiHeadAttention(width,heads,dropout)
        self.ff=nn.Sequential(nn.Linear(width,ff_dim),nn.ReLU(),nn.Dropout(dropout),nn.Linear(ff_dim,width))
        self.norm1=nn.LayerNorm(width);self.norm2=nn.LayerNorm(width);self.dropout=nn.Dropout(dropout)
    def forward(self,x,mask):
        x=self.norm1(x+self.dropout(self.attention(x,x,x,mask)))
        return self.norm2(x+self.dropout(self.ff(x)))


class DecoderBlock(nn.Module):
    def __init__(self,width,heads,ff_dim,dropout):
        super().__init__()
        self.self_attention=MultiHeadAttention(width,heads,dropout)
        self.cross_attention=MultiHeadAttention(width,heads,dropout)
        self.ff=nn.Sequential(nn.Linear(width,ff_dim),nn.ReLU(),nn.Dropout(dropout),nn.Linear(ff_dim,width))
        self.norm1=nn.LayerNorm(width);self.norm2=nn.LayerNorm(width);self.norm3=nn.LayerNorm(width)
        self.dropout=nn.Dropout(dropout)
    def forward(self,x,memory,target_mask,source_mask):
        x=self.norm1(x+self.dropout(self.self_attention(x,x,x,target_mask)))
        x=self.norm2(x+self.dropout(self.cross_attention(x,memory,memory,source_mask)))
        return self.norm3(x+self.dropout(self.ff(x)))


class ScratchTransformer(nn.Module):
    def __init__(self,vocab_size,pad_id,d_model=128,heads=4,encoder_layers=2,decoder_layers=2,ff_dim=512,dropout=0.1):
        super().__init__()
        self.width=d_model;self.pad_id=pad_id
        self.embedding=nn.Embedding(vocab_size,d_model,padding_idx=pad_id)
        self.position=PositionEncoding(d_model);self.dropout=nn.Dropout(dropout)
        self.encoder=nn.ModuleList([EncoderBlock(d_model,heads,ff_dim,dropout) for _ in range(encoder_layers)])
        self.decoder=nn.ModuleList([DecoderBlock(d_model,heads,ff_dim,dropout) for _ in range(decoder_layers)])
        self.output=nn.Linear(d_model,vocab_size)
    def embed(self,x):return self.dropout(self.position(self.embedding(x)*math.sqrt(self.width)))
    def forward(self,source,decoder,source_mask,decoder_mask=None):
        sm=source_mask[:,None,None,:]
        if decoder_mask is None:decoder_mask=decoder.ne(self.pad_id)
        size=decoder.shape[1]
        causal=torch.ones(size,size,dtype=torch.bool,device=decoder.device).tril()
        tm=decoder_mask[:,None,None,:]&causal[None,None,:,:]
        memory=self.embed(source)
        for layer in self.encoder:memory=layer(memory,sm)
        x=self.embed(decoder)
        for layer in self.decoder:x=layer(x,memory,tm,sm)
        return self.output(x)
