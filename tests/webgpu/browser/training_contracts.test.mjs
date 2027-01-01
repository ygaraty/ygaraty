import {test} from 'node:test';
import assert from 'node:assert/strict';
import {decodeJoin, decodeAssignment, decodeTensor, decodeBinaryAssignment, materializeStepPlan} from '../../../ygaraty/backends/webgpu/browser/training_contracts.mjs';
import {DiLoCoTrainer} from '../../../ygaraty/backends/webgpu/browser/diloco.mjs';
import {contribute} from '../../../ygaraty/backends/webgpu/browser/training_client.mjs';
import {CONTENT_TYPE, CONTENT_TYPE_STREAM, encodeStream, decodeStream, encodeHttpBody, decodeHttpBody} from '../../../ygaraty/backends/webgpu/browser/tensor_transport.mjs';

const tensor = {shape: [1, 1], data: [1]};
const bundle = () => ({state: 'assignment', format: 'ygaraty-diloco-round-v1',
  optimizer: {step: 0, moments: null},
  assignment: {worker: 'worker-0', round_id: 'round', version: 0, steps: 1, weights: {w: tensor}},
  plans: [{step: 1, loss: 'loss', constants: {x: tensor}, parameters: {w: 'w'}, updates: {w: 'out'},
    tasks: [{id: 'out', op: 'matmul', shape: [1, 1], attrs: {}, inputs: [{value: 'x', region: [0, 1, 0, 1]}]}]}]});

test('training protocol preserves zero-based regions and rejects malformed network data', () => {
  const decoded = decodeAssignment(bundle());
  assert.deepEqual(decoded.plans[0].tasks[0].inputs[0].region, [0, 1, 0, 1]);
  for (const mutate of [b => b.assignment.steps = -1, b => b.optimizer.step = '0',
    b => b.plans[0].parameters.w = 3, b => b.format = 'unknown',
    b => b.plans[0].tasks[0].inputs[0].region = [0, 'one', 0, 1]]) {
    const invalid = bundle(); mutate(invalid);
    assert.throws(() => decodeAssignment(invalid));
  }
});

test('tensor and contributor contracts reject unknown encodings and invalid credentials', () => {
  for (const value of [{shape: [1], data: [1]}, {shape: [1, 2], data: [1]},
    {shape: [1, 1], data: [NaN]}, {...tensor, dtype: 'unsupported'}])
    assert.throws(() => decodeTensor(value));
  assert.deepEqual(decodeJoin({state: 'complete', version: 2}), {state: 'complete', version: 2});
  assert.throws(() => decodeJoin({worker: 'w', token: 7, precision: 'float64', heartbeat_seconds: 1}));
  assert.throws(() => decodeJoin({worker: 'w', token: 't', precision: 'webgpu', heartbeat_seconds: Infinity}));
});

test('optimizer checkpoints round-trip typed tensors and reject mismatched moments', () => {
  const trainer = new DiLoCoTrainer('worker-0');
  const state = {step: 1, moments: {m: {w: tensor}, v: {w: tensor}}};
  trainer.restore(state, {w: tensor});
  assert.deepEqual(trainer.checkpoint(), state);
  assert.throws(() => trainer.restore({...state, moments: {m: {w: tensor}, v: {w: {...tensor, data: [-1]}}}}, {w: tensor}));
});

test('cancelled training never publishes local optimizer state', async () => {
  const controller = new AbortController(); controller.abort();
  const trainer = new DiLoCoTrainer('worker-0', {signal: controller.signal});
  await assert.rejects(trainer.runRound(bundle().assignment, bundle().plans), {name: 'AbortError'});
  assert.deepEqual(trainer.checkpoint(), {step: 0, moments: null});
});

test('contributor rejects malformed successful HTTP responses at the boundary', async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async () => new Response(JSON.stringify({worker: 'w', token: 7, precision: 'float64', heartbeat_seconds: 1}));
  try {
    await assert.rejects(contribute({baseURL: 'http://localhost', joinToken: 'test',
      sdk: {initialize: async () => 'test'}}), /Expected string/);
  } finally { globalThis.fetch = original; }
});

test('binary assignments materialize named embedding IDs, named CE targets, and SGD empty moments', () => {
  const meta = {
    state: 'assignment', format: 'ygaraty-diloco-round-v2',
    optimizer: {step: 1, moment_names: {m: [], v: []}},
    assignment: {worker: 'worker-0', round_id: 'r1', version: 0, steps: 1},
    steps: [{
      step: 2, plan_id: 'tpl', targets: [1], constants: ['x'],
      named_targets: {cls_targets: [2, 0]},
      named_ids: {src_tokens: [3, 4], tgt_tokens: [5, 6]},
    }],
  };
  const tensors = {
    'w/p': {shape: [1, 1], data: new Float64Array([1])},
    's/0/x': {shape: [1, 1], data: new Float64Array([2])},
  };
  const decoded = decodeBinaryAssignment(meta, tensors);
  assert.deepEqual(decoded.optimizer.moments, {m: {}, v: {}});
  assert.deepEqual(decoded.steps[0].named_ids, {src_tokens: [3, 4], tgt_tokens: [5, 6]});
  const tpl = {
    loss: 'l', constants: {}, parameters: {p: 'p'}, updates: {p: 'u'},
    state_parameters: {m: {}, v: {}},
    tasks: [
      {id: 'e1', op: 'embedding', shape: [2, 4], inputs: [{value: 'p'}], attrs: {ids: [0, 0], input_name: 'src_tokens'}},
      {id: 'e2', op: 'embedding', shape: [2, 4], inputs: [{value: 'p'}], attrs: {ids: [0, 0], input_name: 'tgt_tokens'}},
      {id: 'l', op: 'cross_entropy', shape: [1, 1], inputs: [{value: 'e2'}], attrs: {targets: [0, 0], target_name: 'cls_targets', count: 2}},
    ],
  };
  const plan = materializeStepPlan(tpl, decoded.steps[0], decoded.stepTensors[0]);
  assert.deepEqual(plan.tasks[0].attrs.ids, [3, 4]);
  assert.deepEqual(plan.tasks[1].attrs.ids, [5, 6]);
  assert.deepEqual(plan.tasks[2].attrs.targets, [2, 0]);
  const trainer = new DiLoCoTrainer('worker-0');
  trainer.restore({step: 1, moments: {m: {}, v: {}}}, {p: tensor});
  assert.deepEqual(trainer.checkpoint(), {step: 1, moments: {m: {}, v: {}}});
});

test('chunked YGT1 stream and f16le round-trip across multiple chunks', async () => {
  const meta = {state: 'assignment', version: 3, tag: 'stream-test'};
  const tensors = {
    'w/a': {shape: [4, 16], data: Float64Array.from({length: 64}, (_, i) => (i - 32) * 0.125)},
    'w/b': {shape: [4, 16], data: Float64Array.from({length: 64}, (_, i) => (i - 16) * 0.25)},
    'w/c': {shape: [4, 16], data: Float64Array.from({length: 64}, (_, i) => Math.sin(i * 0.2))},
  };
  const dtypes = {'w/a': 'f64le', 'w/b': 'f32le', 'w/c': 'f16le'};
  // Single frame when budget is large
  const single = await encodeHttpBody(meta, tensors, dtypes);
  assert.equal(single.contentType, CONTENT_TYPE);
  // Multi-chunk stream when maxChunkBytes is small
  const streamed = await encodeHttpBody(meta, tensors, dtypes, 700);
  assert.equal(streamed.contentType, CONTENT_TYPE_STREAM);
  const decoded = await decodeHttpBody(streamed.contentType, streamed.bytes);
  assert.deepEqual(decoded.metadata, meta);
  assert.deepEqual(Array.from(decoded.tensors['w/a'].data), Array.from(tensors['w/a'].data));
  assert.deepEqual(Array.from(decoded.tensors['w/b'].data), Array.from(tensors['w/b'].data));
  for (let i = 0; i < 64; i++) {
    assert.ok(Math.abs(decoded.tensors['w/c'].data[i] - tensors['w/c'].data[i]) < 2e-3);
  }
  // Truncated stream fails loudly
  await assert.rejects(() => decodeStream(streamed.bytes.subarray(0, streamed.bytes.byteLength - 4)));
  // Direct encodeStream / decodeStream with 1 tensor per chunk
  const multi = await encodeStream(meta, tensors, dtypes, 600);
  const decMulti = await decodeStream(multi);
  assert.equal(Object.keys(decMulti.tensors).length, 3);
});
