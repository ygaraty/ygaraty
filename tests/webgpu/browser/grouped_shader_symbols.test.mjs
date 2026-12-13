import test from 'node:test';
import assert from 'node:assert/strict';
import {matvecGroupShader} from '../../../ygaraty/backends/webgpu/browser/webgpu_kernels.mjs';

test('grouped matrix shaders namespace lookup tables for every segment', () => {
  for (const [kinds, glu] of [
    [['Q5_K', 'Q4_K', 'Q8_0', 'Q8_0'], false],
    [['Q4_K', 'Q4_K'], true],
    [['IQ4_XS', 'IQ4_XS'], false],
  ]) {
    const source = matvecGroupShader(kinds, kinds.map((_, i) => i), 16, 4, 64, glu);
    const names = [...source.matchAll(/var<private> (\w+)/g)].map(m => m[1]);
    assert.equal(new Set(names).size, names.length, 'duplicate WGSL private variable');
    assert.doesNotMatch(source, /\bIQ4_NL_T\b/, 'unscoped lookup table reference');
    for (let i = 0; i < kinds.length; i++) assert.ok(names.includes(`IQ4_NL_T_${i}`));
  }
});
