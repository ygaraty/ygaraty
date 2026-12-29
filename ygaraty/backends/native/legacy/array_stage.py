"""Portable Qwen stage using a NumPy-compatible BLAS backend on Linux."""
from pathlib import Path

import numpy as np

from .attention_layer import _WEIGHTS as ATTENTION
from .delta_layer import _WEIGHTS as DELTA
from .layer_weights import load_weight
from .qwen_model import endpoints, vocabulary_chunks, VOCAB, WIDTH


class ArrayStage:
    def __init__(self, bundle, first, end, context_length, xp=np):
        self.xp, self.first, self.end, self.capacity = xp, first, end, context_length
        self.blocks, self.states = [], []
        root = Path(bundle).resolve().parent
        doc, embed, head = endpoints(Path(bundle), first, end)
        files = doc["files"]
        layers = {l["index"]: l for s in doc["stages"] for l in s["manifest"]["layers"]}
        for index in range(first, end):
            full = index%4 == 3
            layer = layers[index]
            if layer["type"] != ("full" if full else "linear"):
                raise ValueError("Unsupported Qwen layer order")
            weights = {}
            for name, shape, bf16 in ATTENTION if full else DELTA:
                arr = load_weight(root, files, layer["tensors"][name], shape, bf16)
                if bf16:
                    arr = (arr.astype(np.uint32)<<16).view(np.float32)
                weights[name] = xp.asarray(arr.reshape(shape))
            self.blocks.append(weights)
            shapes = ((context_length,2,256),)*2 if full else ((3,6144),(16,128,128))
            self.states.append(tuple(xp.zeros(shape,xp.float16 if full else xp.float32) for shape in shapes))
        if embed or head:
            self.table = xp.empty((VOCAB, WIDTH),xp.float32)
            for offset, data in vocabulary_chunks(root,files,embed or head):
                rows = (data.astype(np.uint32)<<16).view(np.float32).reshape(-1,WIDTH)
                self.table[offset:offset+len(rows)] = xp.asarray(rows)
        if head:
            self.scale = xp.asarray(load_weight(root,files,head["norm"],(WIDTH,),False))
        self.freq = xp.asarray(1e7**(-np.arange(32,dtype=np.float32)/32))
        self.position = 0

    def norm(self, x, weight):
        return x * (1/self.xp.sqrt((x*x).mean(axis=-1,keepdims=True)+1e-6))*weight

    def sigmoid(self,x):
        return 1/(1+self.xp.exp(-self.xp.clip(x,-80,80)))

    def delta(self,x,w,state):
        xp = self.xp
        history, memory = state
        now = w["attn_qkv.weight"] @ x
        taps = w["ssm_conv1d.weight"]
        conv = now*taps[:,3] + (history*taps[:,:3].T).sum(axis=0)
        history[:2] = history[1:].copy()
        history[2] = now
        q,k,v = (conv*self.sigmoid(conv)).reshape(3,16,128)
        q = q/xp.sqrt((q*q).sum(axis=1,keepdims=True)+1e-6)/np.float32(np.sqrt(128))
        k = k/xp.sqrt((k*k).sum(axis=1,keepdims=True)+1e-6)
        dt = w["ssm_alpha.weight"] @ x + w["ssm_dt.bias"]
        memory *= xp.exp(w["ssm_a"]*xp.logaddexp(0,dt))[:,None,None]
        beta = self.sigmoid(w["ssm_beta.weight"] @ x)
        correction = beta[:,None]*(v-(memory*k[:,:,None]).sum(axis=1))
        memory += k[:,:,None]*correction[:,None,:]
        z = (w["attn_gate.weight"] @ x).reshape(16,128)
        mixed = self.norm((memory*q[:,:,None]).sum(axis=1),w["ssm_norm.weight"])*z*self.sigmoid(z)
        return w["ssm_out.weight"] @ mixed.ravel()

    def attention(self,x,w,state):
        xp = self.xp
        q, gate = (w["attn_q.weight"] @ x).reshape(8,2,256).transpose(1,0,2)
        k = (w["attn_k.weight"] @ x).reshape(2,256)
        angle = self.freq*self.position
        def rotate(v,scale):
            v = self.norm(v,scale)
            a,b = v[:,:32].copy(),v[:,32:64].copy()
            v[:,:32] = a*xp.cos(angle)-b*xp.sin(angle)
            v[:,32:64] = b*xp.cos(angle)+a*xp.sin(angle)
            return v
        keys, values = state
        keys[self.position] = rotate(k,w["attn_k_norm.weight"])
        values[self.position] = (w["attn_v.weight"] @ x).reshape(2,256)
        q = rotate(q,w["attn_q_norm.weight"]).reshape(2,4,256)
        stop = self.position+1
        scores = xp.einsum("hgc,thc->hgt",q,keys[:stop].astype(xp.float32))/16
        a = xp.exp(scores-scores.max(axis=-1,keepdims=True))
        a /= a.sum(axis=-1,keepdims=True)
        mix = xp.einsum("hgt,thc->hgc",a,values[:stop].astype(xp.float32))
        return w["attn_output.weight"] @ (mix.ravel()*self.sigmoid(gate.ravel()))

    def forward(self,data,emit=True):
        if not 1 <= len(data) <= min(64,self.capacity-self.position):
            raise ValueError("Invalid batch length")
        xp = self.xp
        rows = self.table[xp.asarray(data)] if self.first==0 else xp.asarray(data).copy()
        for row in rows:
            for i,(w,state) in enumerate(zip(self.blocks,self.states),self.first):
                x = self.norm(row,w["attn_norm.weight"])
                row += (self.attention if i%4==3 else self.delta)(x,w,state)
                x = self.norm(row,w["post_attention_norm.weight"])
                gate = w["ffn_gate.weight"] @ x
                row += w["ffn_down.weight"] @ (gate*self.sigmoid(gate)*(w["ffn_up.weight"] @ x))
            self.position += 1
        out = rows if self.end < 24 else (self.table @ self.norm(rows[-1],self.scale) if emit else xp.empty(0))
        return (out if xp is np else xp.asnumpy(out)), None

    def reset(self):
        self.position = 0
        for i, pair in enumerate(self.states,self.first):
            if i%4 != 3:
                for a in pair:
                    a.fill(0)
