import {test} from 'node:test';
import assert from 'node:assert/strict';
import {supportsResidentTraining,supportsF32ResidentTraining,validateResidentTask} from '../../../ygaraty/backends/webgpu/browser/resident_training_plan.mjs';
import {WGSL_POINT_OPS,WGSL_CONV_OPS} from '../../../ygaraty/backends/webgpu/browser/training_wgsl_generated.mjs';
import {residentTrainingGPU} from '../../../ygaraty/backends/webgpu/browser/resident_training.mjs';
import {DiLoCoTrainer} from '../../../ygaraty/backends/webgpu/browser/diloco.mjs';
import {ComputeSDK} from '../../../ygaraty/backends/webgpu/browser/sdk_compute.mjs';
import {tensor} from '../../../ygaraty/backends/webgpu/browser/sdk_tensor.mjs';
const t=x=>tensor([1,1],[x]);
const task=(id,op,inputs,attrs={})=>({id,op,inputs:inputs.map(value=>({value})),attrs,shape:[1,1]});
const plan=(step=1)=>({step,parameters:{w:'w'},state_parameters:{m:{w:'m'},v:{}},
 constants:{g:{shape:[1,1],data:[.1]}},updates:{w:'next',m:'moment'},loss:'loss',
 tasks:[task('moment','add',['m','g']),task('next','add',['w','moment']),task('loss','sum',['next'])]});
const request=()=>({weights:{w:t(1)},moments:{m:{w:t(0)},v:{}},steps:[{plan:plan(),constants:{g:t(.1)}}]});
const assignment=(version=0)=>({worker:'w',round_id:`r${version}`,version,steps:2,weights:{w:{shape:[1,1],data:[1]}}});
test('resident admission rejects unsupported graphs without touching a device',async()=>{
 const r=request();assert.equal(supportsResidentTraining(r),true);
 r.steps[0].plan.tasks[0].op='unknown';assert.equal(supportsResidentTraining(r),false);
 assert.equal(await residentTrainingGPU(null,r,'compensated'),null);
 assert.equal(await residentTrainingGPU(null,request(),'float32'),null);
});
test('resident admission validates every step before dispatch',()=>{
 for(const mutate of [
  r=>r.steps[0].plan.tasks[0].inputs[0].value='missing',
  r=>r.steps[0].plan.tasks[0].inputs[0].region=[0,2,0,1],
  r=>r.steps[0].plan.updates.w='missing',
  r=>r.steps[0].plan.tasks[0].id='w',
  r=>r.weights.w.data[0]=NaN,
  r=>r.steps[0].plan.state_parameters.m={other:'m'},
 ]){const r=request();mutate(r);assert.throws(()=>supportsResidentTraining(r));}
 const r=request();const invalid=structuredClone(r.steps[0].plan);invalid.step=2;invalid.updates.w='absent';
 r.steps.push({plan:invalid,constants:{g:t(.1)}});assert.throws(()=>supportsResidentTraining(r));
});
test('resident assembly forbids overlaps and holes; CE checks targets',()=>{
 const a={id:'assembled',op:'assemble',shape:[1,2],inputs:[],attrs:{blocks:[[0,1,0,1],[0,1,0,1]]}};
 assert.throws(()=>validateResidentTask(a,[[1,1],[1,1]]));
 a.attrs.blocks=[[0,1,0,1]];assert.throws(()=>validateResidentTask(a,[[1,1]]));
 assert.throws(()=>validateResidentTask({...task('loss','cross_entropy',['x']),attrs:{targets:[3]}},[[1,3]]));
});
test('resident failure and cancellation preserve the committed checkpoint',async()=>{
 for(const cancel of [false,true]){
  const controller=new AbortController(),sdk=new ComputeSDK();let calls=0;
  sdk.executeTrainingRound=async r=>{calls++;assert.equal(r.steps.length,2);if(cancel)controller.abort();throw Error('GPU round failed');};
  const trainer=new DiLoCoTrainer('w',{sdk,precision:'webgpu',signal:controller.signal});
  const saved={step:0,moments:{m:{w:{shape:[1,1],data:[.2]}},v:{}}};
  trainer.restore(saved,assignment().weights);
  await assert.rejects(trainer.runRound(assignment(),[plan(1),plan(2)]),/GPU round failed/);
  assert.deepEqual(trainer.checkpoint(),saved);assert.equal(trainer.weights,null);assert.equal(trainer.busy,false);assert.equal(calls,1);
 }
});
test('portable fallback carries moments across local steps and resume',async()=>{
 const sdk=new ComputeSDK();sdk.executeTrainingRound=async()=>null;
 const trainer=new DiLoCoTrainer('w',{sdk,precision:'webgpu'});
 const result=await trainer.runRound(assignment(),[plan(1),plan(2)]);
 assert.ok(Math.abs(result.pseudo_gradient.w.data[0]+.3)<1e-12);
 assert.equal(trainer.step,2);assert.ok(Math.abs(trainer.checkpoint().moments.m.w.data[0]-.2)<1e-12);
 const restored=new DiLoCoTrainer('w',{sdk,precision:'webgpu'});restored.restore(trainer.checkpoint(),assignment().weights);
 const a=await trainer.runRound(assignment(1),[plan(3),plan(4)]);
 const b=await restored.runRound(assignment(1),[plan(3),plan(4)]);
 assert.deepEqual(a,b);assert.deepEqual(trainer.checkpoint(),restored.checkpoint());
});
test('incomplete plan sequences fail before invoking the GPU',async()=>{
 const sdk=new ComputeSDK();sdk.executeTrainingRound=async()=>{throw Error('unexpected GPU invocation');};
 const trainer=new DiLoCoTrainer('w',{sdk,precision:'webgpu'});
 await assert.rejects(trainer.runRound(assignment(),[plan(1)]),/Not enough local plans/);
 await assert.rejects(trainer.runRound(assignment(),[plan(2),plan(3)]),/Wrong local optimizer step/);
});

test('oversized metadata returns to the portable executor before allocation',()=>{
 const r=request();
 r.steps[0].plan.tasks[0].inputs=Array.from({length:262145},()=>({value:'g'}));
 assert.equal(supportsResidentTraining(r),false);
 assert.equal(supportsF32ResidentTraining(r),false);
});

test('f32 resident admission accepts Llama/Transformer ops and rejects unknown ops',async()=>{
 assert.equal(new Set(Object.values(WGSL_POINT_OPS)).size,37);
 assert.equal(Object.keys(WGSL_CONV_OPS).length,8);
 const llamaPlan={
  step:1,
  parameters:{emb:'emb',gamma:'gamma'},
  state_parameters:{m:{emb:'m_emb',gamma:'m_gamma'},v:{emb:'v_emb',gamma:'v_gamma'}},
  constants:{qkv:{shape:[4,12],data:new Float64Array(48)},dy:{shape:[4,4],data:new Float64Array(16)}},
  updates:{emb:'emb_next',gamma:'gamma_next',m_emb:'m_emb',v_emb:'v_emb',m_gamma:'m_gamma',v_gamma:'v_gamma'},
  loss:'loss',
  tasks:[
   {id:'h0',op:'embedding',shape:[4,4],inputs:[{value:'emb'}],attrs:{ids:[0,1,2,3]}},
   {id:'h1',op:'rms_norm',shape:[4,4],inputs:[{value:'h0'},{value:'gamma'}],attrs:{epsilon:1e-5}},
   {id:'h2',op:'rope',shape:[4,4],inputs:[{value:'h1'}],attrs:{seq_len:4,head_dim:4,theta:10000}},
   {id:'h3',op:'silu',shape:[4,4],inputs:[{value:'h2'}],attrs:{}},
   {id:'h4',op:'dropout',shape:[4,4],inputs:[{value:'h3'}],attrs:{prob:0.1,seed:7,tag:1}},
   {id:'attn',op:'mha_causal_fwd',shape:[4,4],inputs:[{value:'qkv'}],attrs:{seq_len:4,head_dim:4,scale:0.5}},
   {id:'emb_next',op:'adam_update',shape:[4,4],inputs:[{value:'emb'},{value:'m_emb'},{value:'v_emb'}],attrs:{learning_rate:1e-3,beta1:0.9,beta2:0.999,epsilon:1e-8,weight_decay:0.01,step:1}},
   {id:'gamma_next',op:'adam_update',shape:[1,4],inputs:[{value:'gamma'},{value:'m_gamma'},{value:'v_gamma'}],attrs:{learning_rate:1e-3,beta1:0.9,beta2:0.999,epsilon:1e-8,weight_decay:0.0,step:1}},
   {id:'loss',op:'sum',shape:[1,1],inputs:[{value:'attn'}],attrs:{}},
  ],
 };
 const req={
  weights:{emb:tensor([4,4],new Float64Array(16)),gamma:tensor([1,4],new Float64Array([1,1,1,1]))},
  moments:{
   m:{emb:tensor([4,4],new Float64Array(16)),gamma:tensor([1,4],new Float64Array(4))},
   v:{emb:tensor([4,4],new Float64Array(16)),gamma:tensor([1,4],new Float64Array(4))},
  },
  steps:[{plan:llamaPlan,constants:{qkv:tensor([4,12],new Float64Array(48)),dy:tensor([4,4],new Float64Array(16))}}],
 };
 assert.equal(supportsResidentTraining(req),false);
 assert.equal(supportsF32ResidentTraining(req),true);
 assert.equal(await residentTrainingGPU(null,req,'float32'),null);
 llamaPlan.tasks[0].op='not_a_real_op';
 assert.equal(supportsF32ResidentTraining(req),false);
});
