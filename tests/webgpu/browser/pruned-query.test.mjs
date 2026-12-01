import assert from 'node:assert/strict';
import test from 'node:test';
import {Gpu} from '../../../ygaraty/backends/webgpu/browser/webgpu_kernels.mjs';

test('only a full, unoffset decode of the tagged Q4_0 query selects the compiled projection', () => {
  const gpu = Object.create(Gpu.prototype);
  const weight = {attentionQuery: true, kind: 'Q4_0', rows: 8192, cols: 4096, rowBytes: 2304, buffer: {}};
  const input = {}, output = {}, dispatches = [];
  gpu.q4QueryShader = 'compiled query';
  gpu.dispatch = (...args) => dispatches.push(args);
  gpu.uniform = () => { throw Error('generic matmul'); };

  gpu.matmul(weight, input, output, 1);
  assert.deepEqual(dispatches, [['q4_0_query', 'compiled query', [weight.buffer,input,output], [4096,1,1]]]);
  for (const [changes, tokens, options] of [
    [{attentionQuery:false}, 1, {}], [{kind:'Q8_0'}, 1, {}], [{rowBytes:2048}, 1, {}],
    [{}, 4, {}], [{}, 1, {accumulate:true}], [{}, 1, {rows:4096}], [{}, 1, {yOffset:1}],
  ]) {
    assert.throws(() => gpu.matmul({...weight,...changes}, input, output, tokens, options), /generic matmul/);
  }
});

test('attention K/V fusion requires a shared input, distinct outputs and both eligible weight roles', () => {
  const gpu = Object.create(Gpu.prototype);
  gpu.device = {limits:{maxStorageBuffersPerShaderStage:8}};
  gpu.q4AttentionKvShader = 'KV';
  const commands = [];
  gpu.dispatch = (...args) => commands.push(args);
  const x = {};
  function projection(role) {
    return {W:{attentionProjection:role, kind:'Q4_0', rows:1024, cols:4096, rowBytes:2304, buffer:{}},
      x, y:{}, yOffset:0};
  }
  const key=projection('key'), value=projection('value');
  assert.equal(gpu.q4AttentionKv(key,value),true);
  assert.deepEqual(commands,[['q4_0_attention_kv','KV',[key.W.buffer,value.W.buffer,x,key.y,value.y],[512,1,1]]]);
  for (const wrong of [{...value,x:{}},{...value,y:key.y},{...value,yOffset:32},
    {...value,W:{...value.W,kind:'Q8_0'}},{...value,W:{...value.W,rows:512}},key]) {
    assert.equal(gpu.q4AttentionKv(key,wrong),false);
  }
  gpu.device.limits.maxStorageBuffersPerShaderStage=4;
  assert.equal(gpu.q4AttentionKv(key,value),false);
  assert.equal(commands.length,1);
});

test('attention output specializes only unoffset, full residual decode', () => {
  const gpu=Object.create(Gpu.prototype);
  gpu.q4AttentionOutShader='output';
  const w={attentionProjection:'output',rows:4096,cols:4096,rowBytes:2304,kind:'Q4_0',buffer:{}};
  const x={}, y={}, commands=[];
  gpu.dispatch=(...args)=>commands.push(args);
  gpu.uniform=()=>{throw Error('generic matmul');};
  gpu.matmul(w,x,y,1,{accumulate:true});
  assert.deepEqual(commands,[['q4_0_attention_out','output',[w.buffer,x,y],[2048,1,1]]]);
  for (const [weight,tokens,options] of [
    [w,1,{}],[w,2,{accumulate:true}],[w,1,{accumulate:true,yOffset:2}],
    [{...w,attentionProjection:undefined},1,{accumulate:true}],
  ]) assert.throws(()=>gpu.matmul(weight,x,y,tokens,options),/generic matmul/);
});

test('prefill gate/up tiles partial batches and preserves single-token selection', () => {
  const gpu=Object.create(Gpu.prototype);
  gpu.device={limits:{maxStorageBuffersPerShaderStage:8}};
  gpu.q4PrefillGateUpShader='prefill';
  const calls=[],shape={};
  gpu.dispatch=(...args)=>calls.push(args);
  gpu.uniform=words=>{shape.words=words;return shape;};
  const gate={kind:'Q4_0',rows:12288,cols:4096,rowBytes:2304,buffer:{}};
  const up={...gate,buffer:{}}, x={}, gateOut={}, hidden={};
  for (const n of [2,4,30,33,64]) {
    assert.equal(gpu.q4PrefillGateUp(gate,up,x,gateOut,hidden,n),true);
    assert.deepEqual(calls.at(-1),['q4_0_prefill_gate_up','prefill',
      [gate.buffer,up.buffer,x,gateOut,hidden,shape],[6144,Math.ceil(n/4),1]]);
    assert.deepEqual(shape.words,[['u',n],['u',0],['u',0],['u',0]]);
  }
  for (const args of [[gate,up,x,gateOut,hidden,1],[gate,up,x,gateOut,hidden,65],
    [gate,up,x,hidden,hidden,4],[gate,up,{buffer:x},gateOut,hidden,4],
    [gate,{...up,kind:'Q8_0'},x,gateOut,hidden,4]]) assert.equal(gpu.q4PrefillGateUp(...args),false);
  assert.equal(calls.length,5);
});

test('batched MLP down requires a full contiguous residual projection', () => {
  const gpu=Object.create(Gpu.prototype);
  gpu.q4PrefillDownShader='prefill down';
  const w={kind:'Q4_0',cols:12288,rows:4096,rowBytes:6912,buffer:{}};
  const x={},y={},calls=[];
  gpu.uniform=words=>{
    if(words.length!==4)throw Error('generic matmul');
    return words;
  };
  gpu.dispatch=(...args)=>calls.push(args);
  for(const n of [2,4,30,33,64]){
    gpu.matmul(w,x,y,n,{accumulate:true});
    assert.deepEqual(calls.at(-1),['q4_0_prefill_down','prefill down',
      [w.buffer,x,y,[['u',n],['u',0],['u',0],['u',0]]],[2048,Math.ceil(n/4),1]]);
  }
  for(const opts of [{accumulate:false},{xOffset:2},{yOffset:1},{xStride:12300},{yStride:4112},
                      {rowBase:1},{rows:1024}]){
    assert.throws(()=>gpu.matmul(w,x,y,30,{accumulate:true,...opts}),/generic matmul/);
  }
  for(const n of [1,65]){
    assert.throws(()=>gpu.matmul(w,x,y,n,{accumulate:true}),/generic matmul/);
  }
  assert.equal(calls.length,5);
});
