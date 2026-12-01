"""Native OpenCL Qwen3.5-0.8B stage. One in-order device queue owns all model state."""
from pathlib import Path

import numpy as np
import pyopencl as cl

from .attention_layer import _WEIGHTS as ATTENTION
from .delta_layer import _WEIGHTS as DELTA
from .layer_weights import load_weight
from .qwen_model import WIDTH, VOCAB, endpoints, vocabulary_chunks


def radeon():
    for platform in cl.get_platforms():
        for device in platform.get_devices(device_type=cl.device_type.GPU):
            if device.vendor_id == 0x1002 or "radeon" in device.name.lower():
                return device
    raise RuntimeError("No Radeon OpenCL GPU. Check RUSTICL_ENABLE=radeonsi clinfo -l")


class OpenCLStage:
    def __init__(self, bundle, first, end, capacity, device=None):
        self.device = radeon() if device is None else device
        self.ctx = cl.Context([self.device])
        self.queue = cl.CommandQueue(self.ctx)
        self.first, self.end, self.capacity = first, end, capacity
        program = cl.Program(self.ctx, Path(__file__).with_name("qwen_opencl.cl").read_text()).build(
            options=["-cl-std=CL1.2"])
        self.kernels = {k.function_name:k for k in program.all_kernels()}
        path = Path(bundle).resolve()
        doc, embed, head = endpoints(path,first,end)
        files = doc["files"]
        layers = {l["index"]:l for s in doc["stages"] for l in s["manifest"]["layers"]}
        self.blocks, self.table = [], []
        for index in range(first,end):
            full = index%4 == 3
            layer = layers[index]
            if layer["type"] != ("full" if full else "linear"):
                raise ValueError("Unsupported layer order")
            weights = {}
            for name,shape,bf16 in ATTENTION if full else DELTA:
                data = load_weight(path.parent,files,layer["tensors"][name],shape,bf16)
                weights[name] = self.upload(data)
            sizes = [capacity*512*2]*2 if full else [3*6144*4,16*128*128*4]
            self.blocks.append((weights,tuple(self.alloc(n) for n in sizes)))
        if embed or head:
            for offset,data in vocabulary_chunks(path.parent,files,embed or head):
                self.table.append((offset,data.size//WIDTH,self.upload(data)))
        if head:
            self.scale = self.upload(load_weight(path.parent,files,head["norm"],(WIDTH,),False))
        counts = dict(rows=64*WIDTH,ids=64,norm=WIDTH,qkv=6144,z=2048,a=16,b=16,
                      mix=2048,gate=3584,up=3584,q=4096,k=512,v=512,scores=capacity*8)
        if head:
            counts["logits"] = VOCAB
        self.scratch = {name:self.alloc(n*4) for name,n in counts.items()}
        self.reset()

    def upload(self,data):
        return cl.Buffer(self.ctx,cl.mem_flags.READ_ONLY|cl.mem_flags.COPY_HOST_PTR,hostbuf=data)

    def alloc(self,n):
        return cl.Buffer(self.ctx,cl.mem_flags.READ_WRITE,size=n)

    def dispatch(self,name,size,width,*args):
        return self.kernels[name](self.queue,(size,),(width,),
                                  *(np.uint32(a) if isinstance(a,int) else a for a in args))

    def reset(self):
        for index,(_,state) in enumerate(self.blocks,self.first):
            if index%4 != 3:
                for buf in state:
                    cl.enqueue_fill_buffer(self.queue,buf,np.uint32(0),0,buf.size)
        self.queue.finish()
        self.position = 0

    def project(self,weight,x,out,n,d,xoff=0,outoff=0,add=False):
        self.dispatch("project",n*64,64,weight,x,out,d,xoff,outoff,int(add))

    def forward(self,data,emit=True):
        s = self.scratch
        data = np.asarray(data)
        if data.ndim==0 or not 1 <= len(data) <= min(64,self.capacity-self.position):
            raise ValueError("Invalid OpenCL batch size or exhausted context")
        count = len(data)
        if self.first==0:
            if data.ndim!=1 or data.dtype.kind not in "ui" or np.any(data<0) or np.any(data>=VOCAB):
                raise ValueError("Invalid input IDs")
            cl.enqueue_copy(self.queue,s["ids"],np.ascontiguousarray(data,np.uint32))
            for first,n,table in self.table:
                self.dispatch("embed",count*WIDTH,64,table,s["ids"],s["rows"],first,n)
        else:
            if data.shape != (count,WIDTH):
                raise ValueError("Invalid input hidden rows")
            cl.enqueue_copy(self.queue,s["rows"],np.ascontiguousarray(data,np.float32))
        for layer,(w,state) in enumerate(self.blocks,self.first):
            for row in range(count):
                off, pos = row*WIDTH, self.position+row
                self.dispatch("normalize",128,128,s["rows"],w["attn_norm.weight"],s["norm"],off)
                if layer%4 == 3:
                    for key,n in (("q",4096),("k",512),("v",512)):
                        self.project(w[f"attn_{key}.weight"],s["norm"],s[key],n,WIDTH)
                    self.dispatch("append_kv",10*256,256,s["q"],s["k"],s["v"],
                                  w["attn_q_norm.weight"],w["attn_k_norm.weight"],*state,pos)
                    self.dispatch("scores",8*(pos+1)*64,64,s["q"],state[0],s["scores"],pos+1)
                    self.dispatch("attend",8*256,256,s["q"],state[1],s["scores"],s["mix"],pos+1)
                    out_weight = w["attn_output.weight"]
                else:
                    for key,name,n in (("qkv","attn_qkv.weight",6144),("z","attn_gate.weight",2048),
                                       ("a","ssm_alpha.weight",16),("b","ssm_beta.weight",16)):
                        self.project(w[name],s["norm"],s[key],n,WIDTH)
                    self.dispatch("convolution",6144,64,s["qkv"],w["ssm_conv1d.weight"],state[0])
                    self.dispatch("recurrence",2048,128,s["qkv"],s["z"],s["a"],s["b"],w["ssm_a"],
                                  w["ssm_dt.bias"],w["ssm_norm.weight"],state[1],s["mix"])
                    out_weight = w["ssm_out.weight"]
                self.project(out_weight,s["mix"],s["rows"],WIDTH,2048,outoff=off,add=True)
                self.dispatch("normalize",128,128,s["rows"],w["post_attention_norm.weight"],s["norm"],off)
                for key in ("gate","up"):
                    self.project(w[f"ffn_{key}.weight"],s["norm"],s[key],3584,WIDTH)
                self.dispatch("swiglu",3584,64,s["gate"],s["up"])
                self.project(w["ffn_down.weight"],s["gate"],s["rows"],WIDTH,3584,outoff=off,add=True)
        if self.end<24:
            result=np.empty((count,WIDTH),np.float32)
            cl.enqueue_copy(self.queue,result,s["rows"])
        elif emit:
            self.dispatch("normalize",128,128,s["rows"],self.scale,s["norm"],(count-1)*WIDTH)
            for first,n,table in self.table:
                self.project(table,s["norm"],s["logits"],n,WIDTH,outoff=first)
            result=np.empty(VOCAB,np.float32)
            cl.enqueue_copy(self.queue,result,s["logits"])
        else:
            self.queue.finish()
            result=np.empty(0,np.float32)
        self.position+=count
        return result,None


if __name__ == "__main__":
    d=radeon()
    print(f"{d.platform.name}: {d.name} ({d.driver_version})")
