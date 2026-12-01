// Local Deno binding for the C stage executor. Plan expansion, kernel selection and
// WGSL sources are shared with the browser; all device objects belong to wgpu-native.
import {Gpu} from "./qwen35_gpu.mjs";

const symbol = (parameters, result) => ({parameters, result});
const ctx = "pointer", u = "u32", buf = "buffer";
const api = {
  yg_open: symbol([], ctx), yg_close: symbol([ctx], "void"),
  yg_name: symbol([ctx,buf], "void"), yg_limits: symbol([ctx, buf], "void"),
  yg_buffer: symbol([ctx,u,u],u), yg_release_buffer: symbol([ctx,u],"void"),
  yg_write: symbol([ctx,u,u,buf,u],"i32"), yg_map: symbol([ctx,u,buf,u],"i32"),
  yg_pipeline: symbol([ctx,buf,u],u), yg_bind: symbol([ctx,u,buf,u],u),
  yg_release_bind: symbol([ctx,u],"void"), yg_wait: symbol([ctx],"i32"),
  yg_execute: symbol([ctx,buf,u,"i32",buf],"i32"),
};
function requireOk(value, action) {
  if (!value) throw Error("C WebGPU failed to "+action);
  return value;
}
function word(value) {
  if (!Number.isSafeInteger(value) || value < 0 || value > 0xffffffff) throw RangeError("Invalid C stage command operand");
  return value;
}
class Encoder {
  constructor() { this.words=[]; this.refs=[]; }
  beginComputePass() {
    let group;
    return {
      setPipeline() {}, // Each native binding retains its compatible pipeline.
      setBindGroup: (_,binding)=>{ group=binding; },
      dispatchWorkgroups: (x,y=1,z=1)=>{
        this.refs.push(group);
        this.words.push(0,group.id,word(x),word(y),word(z),0);
      },
      end() {},
    };
  }
  copyBufferToBuffer(src,from,dst,to,size) {
    this.words.push(1,src.id,dst.id,word(from),word(to),word(size));
  }
  clearBuffer(buffer,offset=0,size=buffer.size-offset) {
    this.words.push(2,buffer.id,word(offset),word(size),0,0);
  }
  finish() { return this; }
}
class NativeDevice {
  constructor(path) {
    this.library=Deno.dlopen(path,api);
    this.fn=this.library.symbols;
    this.context=this.fn.yg_open();
    if (!this.context) { this.library.close(); throw Error("Could not open native hardware WebGPU adapter"); }
    const caps=new BigUint64Array(6);
    this.fn.yg_limits(this.context,caps);
    const name=new Uint8Array(256);
    this.fn.yg_name(this.context,name);
    this.description=new TextDecoder().decode(name.subarray(0,name.indexOf(0)));
    const keys=["maxBufferSize","maxStorageBufferBindingSize","maxStorageBuffersPerShaderStage","maxComputeWorkgroupStorageSize","maxComputeInvocationsPerWorkgroup"];
    this.limits=Object.fromEntries(keys.map((k,i)=>[k,Number(caps[i])]));
    this.features=new Set(caps[5]?["timestamp-query"]:[]);
    this.lost=new Promise(()=>{});
    this.groups=new FinalizationRegistry(id=>{ if(this.context) this.fn.yg_release_bind(this.context,id); });
    this.queue={
      writeBuffer:(b,offset,data,dataOffset=0,size)=>{
        const view=ArrayBuffer.isView(data), unit=view?(data.BYTES_PER_ELEMENT||1):1;
        const start=dataOffset*unit, bytes=size===undefined?data.byteLength-start:size*unit;
        if(start<0 || bytes<0 || start+bytes>data.byteLength) throw RangeError("Invalid buffer upload");
        const slice=new Uint8Array(view?data.buffer:data,(view?data.byteOffset:0)+start,bytes);
        requireOk(this.fn.yg_write(this.context,b.id,word(offset),slice,word(bytes)),"write buffer");
      },
      submit:encoders=>{
        if(!encoders.length) this.execute(new Encoder());
        for(const enc of encoders) this.execute(enc);
      },
      onSubmittedWorkDone:async()=>{ requireOk(this.fn.yg_wait(this.context),"wait for queue"); },
    };
  }
  createBuffer({size,usage}) {
    const id=requireOk(this.fn.yg_buffer(this.context,word(size),usage),"allocate buffer");
    let mapped=null,alive=true;
    return {id,size,
      mapAsync:async()=>{
        // Give Deno a network event turn while the submitted GPU copy is pending.
        // A microtask here starves the streamed token reports during resident decode.
        await new Promise(resolve=>setTimeout(resolve,0));
        mapped=new Uint8Array(size);
        requireOk(this.fn.yg_map(this.context,id,mapped,size),"map staging buffer");
      },
      getMappedRange:()=>mapped.buffer, unmap:()=>{mapped=null;},
      destroy:()=>{if(alive && this.context) this.fn.yg_release_buffer(this.context,id); alive=false;},
    };
  }
  createShaderModule({code}) { return code; }
  createComputePipeline({compute}) {
    const bytes=new TextEncoder().encode(compute.module);
    const id=requireOk(this.fn.yg_pipeline(this.context,bytes,bytes.length),"compile WGSL");
    return {getBindGroupLayout:()=>id};
  }
  createBindGroup({layout,entries}) {
    const triples=new Uint32Array(entries.length*3);
    for(const {binding,resource:r} of entries){
      const offset=r.offset??0;
      triples.set([r.buffer.id,word(offset),word(r.size??r.buffer.size-offset)],binding*3);
    }
    const id=requireOk(this.fn.yg_bind(this.context,layout,triples,entries.length),"bind resident buffers");
    const group={id};
    this.groups.register(group,id);
    return group;
  }
  createCommandEncoder() { return new Encoder(); }
  execute(enc,timed=false) {
    const words=enc.words instanceof Uint32Array ? enc.words : Uint32Array.from(enc.words), ms=new Float64Array(1);
    requireOk(this.fn.yg_execute(this.context,words,words.length/6,+timed,ms),"execute stage commands");
    return ms[0];
  }
  destroy() {
    if(!this.context) return;
    this.fn.yg_close(this.context);
    this.context=null;
    this.library.close();
  }
}
export class CStageGpu extends Gpu {
  static open(path) {
    const device=new NativeDevice(path);
    const gpu=new CStageGpu(device);
    gpu.adapter={info:{description:device.description},limits:device.limits,features:device.features};
    gpu.errors=[];
    return gpu;
  }
  // Only replay admitted plans whose dynamic position operands have a known
  // uniform location. All other shapes use the ordinary command-stream path.
  canReplay(stage) {
    const positionArg={rotary_partial:6, cache_store:3, gated_attention:6};
    function supported(tasks) {
      return tasks.every(({op,attrs})=>{
        if(attrs.body) return supported(attrs.body);
        return attrs.call.every((arg,i)=>{
          const position=i===positionArg[op];
          if(position) return arg?.$==="var" && arg.name==="position";
          return !JSON.stringify(arg).includes('"position"');
        });
      });
    }
    return supported(stage.plan.tasks);
  }
  positionWord(binding, index) {
    if(!this.capture) return;
    if(binding.buffer!==this.uniformPool) this.capture.invalid=true;
    else this.capture.patch.push(binding.offset/4+index);
  }
  async replayDecode(stage, upload) {
    if(this.program?.stage!==stage) {
      this.program=undefined;
      if(this.checkedStage!==stage){
        this.checkedStage=stage;
        this.supported=this.canReplay(stage);
      }
    }
    if(!this.supported || stage.plan.submit_token_layers<stage.layers.length) return false;
    const split=Math.floor(stage.position/512);
    const p=this.program;
    if(!p || p.split!==split){
      this.capture={stage,split,patch:[]};
      return false;
    }
    const start=performance.now();
    upload();
    for(const at of p.patch) p.uniforms[at]=stage.position;
    this.device.queue.writeBuffer(this.uniformPool,0,p.uniforms);
    const ms=this.device.execute(p,!!this.profiling);
    if(!this.defer || this.profiling) await this.device.queue.onSubmittedWorkDone();
    if(this.profiling) this.profileLog.push({gpuMs:ms});
    stage.submitMs.push(performance.now()-start);
    stage.submitLayers.push(stage.layers.length);
    this.replayed=(this.replayed??0)+1;
    return true;
  }
  begin() {
    const mode=this.profiling;
    if(mode==="detail") throw Error("C stage supports whole-pass GPU timestamps");
    this.profiling=false; // native executor owns the query set and resolve buffers
    try { super.begin(); } finally { this.profiling=mode; }
  }
  async end() {
    this.pass.end();
    if(this.uniformUsed) this.device.queue.writeBuffer(this.uniformPool,0,this.uniformStaging,0,this.uniformUsed);
    const encoder=this.encoder.finish();
    const ms=this.device.execute(encoder,!!this.profiling);
    if(this.capture){
      const c=this.capture;
      this.capture=undefined;
      if(!this.transient.length && !c.invalid && c.patch.length===40) {
        this.program={...c,words:Uint32Array.from(encoder.words),refs:encoder.refs,
          uniforms:new Uint32Array(this.uniformStaging.slice(0,this.uniformUsed))};
      }
    }
    this.pass=undefined;
    if(!this.defer || this.profiling) await this.device.queue.onSubmittedWorkDone();
    if(this.profiling) this.profileLog.push({gpuMs:ms});
    for(const b of this.transient) b.destroy();
    this.transient=[];
  }
}
export async function probeCStage(path) {
  const gpu=CStageGpu.open(path);
  try {
    const b=gpu.buffer(4);
    gpu.begin();
    gpu.dispatch("probe","@group(0) @binding(0) var<storage,read_write> v:array<u32>; @compute @workgroup_size(1) fn main(){v[0]=42u;}",[b],[1,1,1]);
    await gpu.end();
    const compute=new Uint32Array((await gpu.read(b,4)).buffer)[0];
    if(compute!==42) throw Error("C stage probe returned "+compute);
    return {adapter:gpu.adapter.info,backend:"C wgpu-native",compute};
  } finally { gpu.device.destroy(); }
}
