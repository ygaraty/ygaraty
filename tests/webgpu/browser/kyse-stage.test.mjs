import {test} from 'node:test';
import assert from 'node:assert/strict';
import {KyseStage} from '../../../ygaraty/backends/webgpu/browser/kyse_stage.mjs';

test('negotiated prefill splits long inputs and emits only on the final chunk', async () => {
  for (const batched of [true, false]) {
    const stage=Object.create(KyseStage.prototype);
    const frames=[], replies=[new TextEncoder().encode((batched?'batch':'ready')+' 1024 24\n')];
    Object.assign(stage,{first:false,output:true,capacity:256,positions:[0],
      read:async n=>{
        const bytes=replies.shift();
        assert.equal(bytes.length,n);
        return bytes;
      },
      writer:{write:async frame=>{
        const op=String.fromCharCode(frame[0]);
        const chunk=op==='E'||op==='P';
        const rows=chunk?new DataView(frame.buffer).getUint32(1,true):1;
        const payload=frame.slice(chunk?5:1);
        const values=new Float32Array(payload.buffer);
        assert.equal(values.length,rows*1024);
        frames.push({op,rows,first:values[0],last:values.at(-1)});
        replies.push(op==='E'||op==='L'?new Uint8Array([42,0,0,0]):new Uint8Array([70]));
      }}});
    await stage.load();
    const hidden=Float32Array.from({length:66*1024},(_,i)=>i);
    await stage.run({hidden,tokens:66,slot:0},true);
    assert.equal(stage.next(),42);
    assert.deepEqual(stage.positions,[66]);
    if(batched) assert.deepEqual(frames,[
      {op:'P',rows:64,first:0,last:65535},{op:'E',rows:2,first:65536,last:67583}]);
    else {
      assert.equal(frames.length,66);
      assert.ok(frames.slice(0,-1).every(f=>f.op==='F'&&f.rows===1));
      assert.equal(frames.at(-1).op,'L');
    }
  }
});

import {supportsSpecialized} from '../../../ygaraty/backends/webgpu/browser/bundle_stage.mjs';

test('native assignment selection respects geometry, vocabulary, quantization and request shape', () => {
  const config={hidden:1024,intermediate:3584,layers:24,linear_k_heads:16,linear_v_heads:16,
    attention_heads:8,attention_kv_heads:2,tied_embeddings:true};
  const a={manifest:{config,plan:{family:'qwen35'},layers:[{tensors:{w:{kind:'F32'}}}]},
    fixture:{kv:'f16',max_positions:256,conversations:1}};
  assert.equal(supportsSpecialized(a), true);
  for (const patch of [{head:{vocab:52352}}, {config:{...config,hidden:4096}},
                       {layers:[{tensors:{w:{kind:'Q4_K'}}}]}]) {
    assert.equal(supportsSpecialized({...a,manifest:{...a.manifest,...patch}}), false);
  }
  assert.equal(supportsSpecialized({...a,fixture:{...a.fixture,conversations:2}}), false);
});

test('bundle worker reports the backend selected after loading its assignment', async () => {
  const stage = Object.create(KyseStage.prototype);
  const name = new TextEncoder().encode('NumPy CPU');
  const frames = [new TextEncoder().encode('typed 1024 24\n'), Uint8Array.of(name.length), name];
  stage.read = async n => {
    const data = frames.shift();
    assert.equal(data.length, n);
    return data;
  };
  await stage.load();
  assert.equal(stage.backend, 'NumPy CPU');
  assert.equal(stage.batchPrefill, true);
});
