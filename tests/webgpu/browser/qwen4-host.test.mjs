import test from 'node:test';
import assert from 'node:assert/strict';
import {Qwen4NgramLookup,decodeIQ4NL,decodeQ80,decodeBF16} from '../../../ygaraty/backends/webgpu/browser/qwen4_host.mjs';
const config={multipliers:['23703573157769','20109073645365','8052911324071'],offsets:[0,31],sizes:[31,37],heads_per_ngram:1,eos:0};
test('Qwen4 hash keeps uint64 precision and resets predecessors at EOS',async()=>{
 const raw=new Uint8Array(18);raw[0]=0;raw[1]=0x3c;raw.fill(0x98,2);
 const lookup=new Qwen4NgramLookup(config,32,async()=>raw,256);
 const tokens=[1,4,0,9,2147483647];const previous=[];
 for(let position=0;position<tokens.length;position++){
  const t=tokens[position],prev=previous.at(-1)??0,older=prev===0?0:previous.at(-2)??0;
  const p=[t,prev,older].map((x,i)=>BigInt.asUintN(64,BigInt(x)*BigInt(config.multipliers[i])));
  assert.deepEqual(lookup.rows(t),[Number((p[0]^p[1])%31n),Number((p[0]^p[1]^p[2])%37n)+31]);
  const values=await lookup.lookup(t,position);assert.equal(values.length,64);assert.equal(values[0],1);assert.equal(values[16],13);previous.push(t);
 }
 await assert.rejects(lookup.lookup(1,0),/position mismatch/);
 lookup.reset();await lookup.lookup(1,0);
});
test('IQ4_NL decode is low half then high half, and bounded cache reuses rows',async()=>{
 const raw=new Uint8Array(18);raw[1]=0x3c;raw.fill(0x98,2);
 const decoded=decodeIQ4NL(raw,32);assert.deepEqual([...decoded.slice(0,16)],Array(16).fill(1));assert.deepEqual([...decoded.slice(16)],Array(16).fill(13));
 let reads=0;const lookup=new Qwen4NgramLookup(config,32,async()=>{reads++;return raw;},256);
 await lookup.lookup(0,0);await lookup.lookup(0,1);assert.equal(reads,2);assert.equal(lookup.bytesRead,36);
 assert.throws(()=>decodeIQ4NL(raw.subarray(1),32),/Invalid/);
 assert.throws(()=>new Qwen4NgramLookup({...config,multipliers:['1.5','2','3']},32,async()=>raw),/integer/);
});
test('Q8_0 and BF16 n-gram decoders produce exact float32 values',()=>{
 const q8=new Uint8Array(34);q8[0]=0;q8[1]=0x3c;for(let i=0;i<32;i++)q8[2+i]=i===0?0xfe:i;
 const dq8=decodeQ80(q8,32);assert.equal(dq8[0],-2);assert.equal(dq8[1],1);assert.equal(dq8[31],31);
 const bf=new Uint8Array(4);bf[0]=0x80;bf[1]=0x3f;bf[2]=0x00;bf[3]=0xc0;
 const dbf=decodeBF16(bf,2);assert.equal(dbf[0],1);assert.equal(dbf[1],-2);
});
