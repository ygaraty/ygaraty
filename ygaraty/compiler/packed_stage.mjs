import {Gpu, Stage, F16, SPLIT} from '../backends/webgpu/browser/qwen35_gpu.mjs';

export async function recordStage(data, stageIndex, manifest, length, options) {
  if (!Number.isInteger(stageIndex) || stageIndex < 0 || stageIndex >= data.stages.length)
    throw Error(`Stage ${stageIndex} is outside this bundle (expected 0 through ${data.stages.length - 1})`);
  const assignment = data.stages[stageIndex], f = assignment.fixture;
  const config = manifest.config;
  const isS5 = manifest.plan?.family === "qwen35" && config.hidden === 2560 &&
      config.intermediate === 9216 && config.tied_embeddings === true;
  if(config.layers!==32 || (config.hidden!==4096 && !isS5) ||
     (data.stages.length>1 && f.wire!=="f32") ||
     f.max_positions>(isS5 ? 16384 : 512) || f.max_tokens>64 || f.kv!=='f16')
    throw Error('Expected a packed Qwen3.5-9B or S5-nano stage with FP16 cache, FP32 boundaries and a supported context (S5 <=16384, 9B <=512)');
  const image={format:1, manifest, cases:data.selftest.cases, files:{}, buffers:[], shaders:[], bindings:[], tests:[], programs:[]};
  globalThis.GPUBufferUsage={STORAGE:128,COPY_SRC:4,COPY_DST:8,UNIFORM:64};
  const device={limits:{maxStorageBuffersPerShaderStage:16},queue:{writeBuffer(){}}};
  const shaders=new Map(), bindings=new Map();
  class Recorder extends Gpu {
    buffer(bytes,usage=140) {
      const size=Math.max(16,Math.ceil(bytes/16)*16);
      const b={id:image.buffers.length,size,usage};
      image.buffers.push(b);
      return b;
    }
    upload(data) {
      const b=this.buffer(data.byteLength);
      if(data.file) { b.files=[data.file]; this.pending=[]; }
      else if(this.pending?.length) {
        if(this.pending.length!==2 || !this.pending[0].endsWith('ssm_a') || !this.pending[1].endsWith('ssm_dt.bias'))
          throw Error('Unexpected combined tensor');
        b.files=this.pending;this.pending=[];
      } else b.bytes=Array.from(new Uint8Array(data.buffer??data,data.byteOffset??0,data.byteLength));
      return b;
    }
    begin(){ this.batch={commands:[],words:[],positions:[]}; this.program.push(this.batch); }
    async end(){}
    uniform(values){
      const at=this.batch.words.length;
      const bytes=new ArrayBuffer(4*Math.ceil(values.length/4)*4);
      const u=new Uint32Array(bytes),fl=new Float32Array(bytes);
      values.forEach(([type,n],i)=>{(type==='f'?fl:u)[i]=n;});
      this.batch.words.push(...u);
      while(this.batch.words.length%64) this.batch.words.push(0);
      if(this.batch.words.length*4>this.pool.size)throw Error('Uniform capacity');
      return {buffer:this.pool,offset:at*4,size:bytes.byteLength};
    }
    positionWord(u,i){this.batch.positions.push(u.offset/4+i);}
    groupShape(weights) {
      if (this.decodeGateUp && weights.length === 2 && this.gatePairs.get(weights[0]) === weights[1])
        return {tpr:16, lanes:4};
      return super.groupShape(weights);
    }
    dispatch(name,source,buffers,groups){
      if (this.decodeGateUp && name === "matvecGlu16x4_Q4_K_Q4_K") {
        if (buffers[2] !== stage.h || buffers[3] !== stage.f1 || buffers[4] !== stage.f2)
          throw Error("Unexpected S5 gate/up bindings");
        name = "matvec_s5_gate_up";
        source = "// s5_q4_gate_up\n" + source;
        this.gateCalls++;
      }
      if (this.decodeDown && this.downWeights.has(buffers[0]) && name === "matvec1_" + this.downWeights.get(buffers[0])) {
        if (buffers[1] !== stage.f2 || buffers[2] !== stage.x) throw Error("Unexpected S5 MLP down bindings");
        name = "matvec_s5_down_" + this.downWeights.get(buffers[0]);
        source = "// " + name + "\n" + source;
        this.downCalls++;
      }
      if (this.decodeHead && name === "matvec1_Q6_K" && buffers[2] === stage.logits &&
          this.headWeights.has(buffers[0])) {
        // Give the Metal lowerer a distinct pipeline even when another tensor has the same WGSL.
        source = "// s5_q6_head\n" + source;
        name = "matvec_s5_q6_head";
        this.headCalls++;
      }
      if (f.max_positions > SPLIT) {
        const command = this.batch.commands.length;
        if (name === "attention_f16") {
          const word = buffers.at(-1).offset / 4;
          this.attentionPatch = {command, tokens: this.batch.words[word], tile: SPLIT, splitsWord: word + 2};
        } else if (name === "combine") {
          if (this.attentionPatch?.command !== command - 1) throw Error("Missing attention dispatch");
          (this.batch.attentionSplits ??= []).push({...this.attentionPatch, combineWord: buffers.at(-1).offset / 4 + 1});
          this.attentionPatch = undefined;
        }
      }
      if(!shaders.has(source)){ shaders.set(source,image.shaders.length);image.shaders.push(source); }
      const entries=buffers.flatMap(b=>{const base=b.buffer??b,offset=b.offset??0;return [base.id,offset,b.size??base.size-offset];});
      const descriptor=[shaders.get(source),entries],key=JSON.stringify(descriptor);
      if(!bindings.has(key)){bindings.set(key,image.bindings.length); image.bindings.push(descriptor);}
      this.batch.commands.push([bindings.get(key),groups[0],groups[1]??1,groups[2]??1]);
    }
  }
  const gpu=new Recorder(device);
  if (!isS5) gpu.configurePrunedQwen();
  gpu.pool=gpu.buffer(1024*1024,72);image.pool=gpu.pool.id;
  function testInput(file,bytes){const b=gpu.buffer(bytes);b.test=file;return b;}
  for(const c of image.cases){
    const [rows,cols]=c.shape;
    const w=testInput(c.file,rows*c.row_bytes),x=testInput(c.x,c.tokens*cols*4),y=gpu.buffer(c.tokens*rows*4);
    gpu.program=[];gpu.begin();const previous=gpu.prefill; if(c.kernel)gpu.prefill=c.kernel;
    gpu.matmul({kind:c.kind,rows,cols,rowBytes:c.row_bytes,buffer:w},x,y,c.tokens);
    gpu.prefill=previous;
    image.tests.push({program:gpu.program,output:y.id,bytes:c.tokens*rows*4});
  }
  const f16=data.selftest.f16;
  const x=testInput(f16,length),bits=gpu.buffer(length/2),back=gpu.buffer(length);
  gpu.program=[];gpu.begin();
  gpu.dispatch('conversion',F16+`
  @group(0) @binding(0) var<storage,read> x:array<f32>;
  @group(0) @binding(1) var<storage,read_write> z:array<u32>;
  @group(0) @binding(2) var<storage,read_write> back:array<f32>;
  @compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid:vec3<u32>){
   let i=gid.x;if(i<${length/8}u){let u=f16_bits(x[2u*i])|(f16_bits(x[2u*i+1u])<<16u);
   z[i]=u;let v=f16x2(u);back[2u*i]=v.x;back[2u*i+1u]=v.y;}}`,[x,bits,back],[Math.ceil(length/8/256)]);
  image.f16={program:gpu.program,file:f16,bytes:length,bits:bits.id,back:back.id};
  image.testBuffers=image.buffers.length;
  Object.assign(gpu,options);
  const stage=new Stage(gpu,manifest,f.max_tokens,f.max_positions);
  await stage.load(async file=>{
    const {length,sha256}=data.files[file];
    image.files[file]={length,sha256};
    (gpu.pending??=[]).push(file);
    return {file,byteLength:length};
  });
  Object.assign(image,{ids:stage.ids.id,token:stage.token?.id,vocab:stage.vocab || stage.embed?.reduce((n,w)=>n+w.rows,0) || 0,capacity:f.max_positions,
    reset:stage.layers.filter(l=>l.type==='linear').flatMap(l=>[l.S.id,l.convState.id])});
  if(data.stages.length>1) Object.assign(image,{x:stage.x.id,range:assignment.layers,stages:data.stages.length});
  if (gpu.s5MetalGateUp) {
    if (!isS5) throw Error("S5 geometry required");
    gpu.gatePairs = new Map(stage.layers.map(layer => {
      const pair = ["ffn_gate.weight", "ffn_up.weight"].map(name => layer.matrices[name]);
      if (!pair.every(w => w.kind === "Q4_K" && w.rows === 9216 && w.cols === 2560 && w.rowBytes === 1440))
        throw Error("Unsupported S5 gate/up projections");
      return pair;
    }));
    gpu.gateCalls = 0;
  }
  if (gpu.s5MetalDown) {
    if (!isS5) throw Error("S5 geometry required");
    gpu.downWeights = new Map(stage.layers.map(layer => {
      const w = layer.matrices["ffn_down.weight"];
      if (w.rows !== 2560 || w.cols !== 9216 || w.rowBytes !== ({Q4_K:5184, Q6_K:7560})[w.kind])
        throw Error("Unsupported S5 down projection");
      return [w.buffer, w.kind];
    }));
    gpu.downCalls = 0;
  }
  if (gpu.s5MetalHead) {
    if (!isS5 || !stage.output?.length || !stage.output.every(w =>
        w.kind === "Q6_K" && w.cols === 2560 && w.rowBytes === 2100))
      throw Error("S5 Metal decode head requires a resident Q6_K vocabulary projection");
    gpu.headWeights = new Set(stage.output.map(w => w.buffer));
    gpu.headCalls = 0;
  }
  const positions=5*stage.layers.filter(l=>l.type==="full").length;
  for(let n=1;n<=f.max_tokens;n++){
    gpu.decodeGateUp = gpu.s5MetalGateUp && n === 1;
    gpu.decodeDown = gpu.s5MetalDown && n === 1;
    gpu.decodeHead = gpu.s5MetalHead && n === 1;
    stage.positions[0]=0;gpu.program=[];
    await stage.run(stage.embed ? {ids:Array(n).fill(0),tokens:n} : {hidden:new Float32Array(n*stage.hidden),tokens:n});
    if(gpu.program.reduce((n,b)=>n+b.positions.length,0)!==positions)throw Error("Unexpected attention position layout");
    image.programs.push(gpu.program);
  }
  if (gpu.s5MetalGateUp && gpu.gateCalls !== stage.layers.length) throw Error("Incomplete S5 gate/up fusion");
  if (gpu.s5MetalDown && gpu.downCalls !== stage.layers.length) throw Error("Incomplete S5 down selection");
  if (gpu.s5MetalHead && gpu.headCalls !== stage.output.length) throw Error("Incomplete S5 head selection");
  return image;
}
