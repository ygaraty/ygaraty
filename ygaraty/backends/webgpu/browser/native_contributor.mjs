// Live contributor using the same admission, self-test, weights and engine as Chromium.
import {initializeGPU, probeGPU} from './native_gpu.mjs';
import {contributorURL, installContributorEnvironment} from './native_environment.mjs';
const args = globalThis.Deno ? Deno.args : process.argv.slice(2);
const exit = code => globalThis.Deno ? Deno.exit(code) : process.exit(code);
let env, stopping=false;
async function stop(code) {
  if (stopping) return;
  stopping=true;
  await env?.close();
  exit(code);
}
try {
  let backend, bundleWorker, kyse, url, check=false, modulePath, webrtcPath, dawnOptions=[];
  for (let i=0;i<args.length;i++) {
    if (args[i]==='--backend') backend=args[++i];
    else if (args[i]==='--c-stage-library') globalThis.ygaratyCStageLibrary=args[++i];
    else if (args[i]==='--q4-delta') globalThis.ygaratyQ4Delta=args[++i];
    else if (args[i]==='--q4-delta-out') globalThis.ygaratyQ4DeltaOut=args[++i];
    else if (args[i]==='--q4-down') globalThis.ygaratyQ4Down=args[++i];
    else if (args[i]==='--q4-gate-up') globalThis.ygaratyQ4GateUp=args[++i];
    else if (args[i]==='--bundle-worker') { bundleWorker=args.slice(i+1,i+3); i+=2; }
    else if (args[i]==='--kyse') { kyse=args.slice(i+1,i+7); i+=6; }
    else if (args[i]==='--check') check=true;
    else if (args[i]==='--webgpu-module') modulePath=args[++i];
    else if (args[i]==='--dawn-option') dawnOptions.push(args[++i]);
    else if (args[i]==='--webrtc-module') webrtcPath=args[++i];
    else if (args[i].startsWith('-') || url) throw Error('Unexpected contributor argument');
    else url=args[i];
  }
  if (!check) contributorURL(url);
  const gpu = backend==="c-wgpu" ? null : await initializeGPU({modulePath,dawnOptions});
  globalThis.ygaratyNativeBackend=backend;
  let cStage;
  if (backend==="c-wgpu") {
    cStage=await import("./c_stage_executor.mjs");
    globalThis.ygaratyCreateGpu=()=>cStage.CStageGpu.open(globalThis.ygaratyCStageLibrary);
  }
  if (bundleWorker) {
    const {BundleStage}=await import('./bundle_stage.mjs');
    globalThis.ygaratyBundleStage=(assignment,budget)=>new BundleStage(bundleWorker,assignment,budget);
  }
  if (backend) console.log(`Ygaraty native contributor (backend: ${backend})`);
  if (kyse) {
    const {KyseStage,checkKyse}=await import('./kyse_stage.mjs');
    if(check){console.log(JSON.stringify(await checkKyse(kyse)));exit(0);}
    globalThis.ygaratyKyseStage=(assignment,budget)=>new KyseStage(kyse,assignment,budget);
    console.log('Qwen3.5-0.8B native beta: Kyse Metal inference, coordinator relay');
  }
  // DO-97: direct links through node-datachannel's RTCPeerConnection polyfill, when given.
  const webrtc = webrtcPath ? await import((await import('node:url')).pathToFileURL(webrtcPath).href) : null;
  if (webrtcPath && typeof webrtc.RTCPeerConnection !== 'function') throw Error('The WebRTC module has no RTCPeerConnection');
  if (check) {
    const probe = cStage ? await cStage.probeCStage(globalThis.ygaratyCStageLibrary) : await probeGPU(gpu);
    if (webrtc) {
      const pc = new webrtc.RTCPeerConnection({iceServers:[]});
      try { pc.createDataChannel('probe'); probe.webrtcOffer = (await pc.createOffer()).type === 'offer'; }
      finally { pc.close(); }
    }
    console.log(JSON.stringify(probe)); exit(0);
  }
  console.log(webrtc ? 'Native contributor: direct links (WebRTC) when the session routes them; no persistent weight cache.'
                     : 'Native contributor: coordinator relay; no WebRTC or persistent weight cache.');
  for (const signal of ['SIGINT','SIGTERM']) {
    if (globalThis.Deno) Deno.addSignalListener(signal,()=>stop(0));
    else process.on(signal,()=>stop(0));
  }
  env=installContributorEnvironment(url, {webrtc});
  const {contributorError, contributorReloadRequired} = await import('./qwen35_contributor.mjs');
  if (contributorError) throw contributorError;
  if (contributorReloadRequired || env.reloadRequested) throw Error('Loading interrupted by a coordinator restart; rerun this contributor command.');
  await stop(0);
} catch (error) {
  // Do not dump command arguments or share-link credentials.
  console.error('Contributor failed:', error.message);
  await stop(1);
}
