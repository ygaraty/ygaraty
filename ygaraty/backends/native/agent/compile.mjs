// Offline recorder for the portable WebGPU image.
import fs from 'node:fs';
import path from 'node:path';
import {recordStage} from '../../../compiler/legacy_packed/packed_stage.mjs';

const [bundle, output, index="0", preparedManifest] = process.argv.slice(2);
const data = JSON.parse(fs.readFileSync(bundle));
const stage = Number(index);
const manifest = preparedManifest ? JSON.parse(fs.readFileSync(preparedManifest)) : data.stages[stage].manifest;
const length = fs.statSync(path.join(path.dirname(bundle), data.test_files[data.selftest.f16])).size;
const options = JSON.parse(fs.readFileSync(0, 'utf8'));
const image = await recordStage(data, stage, manifest, length, options);
fs.writeFileSync(output, JSON.stringify(image), {flag:'wx'});
