import test from 'node:test';
import assert from 'node:assert/strict';
import {ExpertCache} from '../../../ygaraty/backends/webgpu/browser/qwen4_cache.mjs';
import {topToken, tokenBody, readResponse, responseFormat} from '../../../ygaraty/backends/webgpu/browser/qwen4_response.mjs';
const matrix = (id, size=4) => ({buffer:{id,size},kind:'F32',rows:1,cols:1,rowBytes:4});
test('expert eviction happens after submission, with byte-bounded LRU retention',()=>{
 const released=[];const cache=new ExpertCache(8,b=>released.push(b.id));
 cache.stage('a',matrix('a'));cache.stage('b',matrix('b'));cache.submitted();
 assert.equal(cache.get('a').buffer.id,'a');
 cache.stage('c',matrix('c'));assert.deepEqual(released,[]);
 cache.submitted();assert.deepEqual(released,['b']);
 assert.equal(cache.get('b'),undefined);assert.equal(cache.get('a').buffer.id,'a');
 assert.equal(cache.snapshot().residentBytes,8);assert.equal(cache.snapshot().peakBytes,8);
 cache.stage('oversize',matrix('oversize',12));cache.submitted();
 assert.deepEqual(released,['b','oversize']);assert.equal(cache.snapshot().residentBytes,8);
 cache.stage('pending',matrix('pending'));cache.clear();
 assert.equal(new Set(released).size,5);assert.equal(cache.snapshot().residentBytes,0);
 cache.clear();assert.equal(released.length,5);
});
test('aged-LFU pins frequent anchor experts over recent one-off misses',()=>{
 const released=[];const cache=new ExpertCache(8,b=>released.push(b.id));
 cache.stage('anchor',matrix('anchor'));cache.stage('cold',matrix('cold'));cache.submitted();
 // Hit anchor 4 times, then touch cold once so cold is more recent than anchor
 for(let i=0;i<4;i++) assert.equal(cache.get('anchor').buffer.id,'anchor');
 assert.equal(cache.get('cold').buffer.id,'cold');
 // Admitting a new expert must evict 'cold' (score 2) rather than 'anchor' (score 5)
 cache.stage('new1',matrix('new1'));cache.submitted();
 assert.deepEqual(released,['cold']);
 assert.equal(cache.get('anchor').buffer.id,'anchor');
 assert.equal(cache.get('cold'),undefined);
});
test('zero cache reproduces streaming lifetime; invalid budgets fail',()=>{
 const released=[];const cache=new ExpertCache(0,b=>released.push(b.id));
 cache.stage('a',matrix('a'));assert.equal(released.length,0);cache.submitted();
 assert.deepEqual(released,['a']);assert.equal(cache.get('a'),undefined);
 assert.equal(cache.snapshot().uploadedBytes,4);assert.equal(cache.snapshot().residentBytes,0);
 for(const n of [-1,0.5,NaN,Infinity]) assert.throws(()=>new ExpertCache(n,()=>{}),/budget/);
});
test('token-only framing selects the exact same greedy token including ties',()=>{
 const a=new Float32Array([-1,4,4,2]);const top=topToken(a);
 assert.equal(top,1);assert.equal(tokenBody(top).byteLength,4);
 assert.equal(readResponse(tokenBody(top),'token',4).top,readResponse(a.buffer,'logits',4).top);
 assert.throws(()=>readResponse(tokenBody(4),'token',4),/vocabulary/);
 assert.throws(()=>readResponse(new ArrayBuffer(8),'token',4),/size/);
 assert.throws(()=>topToken(new Float32Array([NaN])),/logits/);
 assert.throws(()=>responseFormat('other'),/format/);
});
