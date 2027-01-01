// Generated output: training_client.mjs. HTTP transport stays outside the trainer.
import { DiLoCoTrainer } from './diloco.mjs';
import { ComputeSDK } from './sdk_compute.mjs';
import { CONTENT_TYPE as TENSOR_CONTENT_TYPE, CONTENT_TYPE_STREAM as TENSOR_STREAM_TYPE, MAX_FRAME, MAX_STREAM, decodeHttpBody, encodeHttpBody, readFrameBody } from './tensor_transport.mjs';
import { decodeJoin, decodeAssignment, decodeBinaryAssignment, decodePlanTemplate, materializeStepPlan, object } from './training_contracts.mjs';
class HTTPError extends Error {
    status;
    constructor(message, status) {
        super(message);
        this.status = status;
    }
}
class ContributorError extends Error {
}
const errorMessage = (error) => error instanceof Error ? error.message : String(error);
const sleep = (ms, signal) => new Promise(resolve => {
    const finish = () => { clearTimeout(timer); signal?.removeEventListener('abort', finish); resolve(); };
    const timer = setTimeout(finish, ms);
    signal?.addEventListener('abort', finish, { once: true });
    if (signal?.aborted)
        finish();
});
export async function contribute({ baseURL = globalThis.location?.origin, joinToken, clientId = crypto.randomUUID(), sdk = new ComputeSDK(), signal, onStatus = () => { } }) {
    await sdk.initialize(true);
    let credentials = null;
    let pending = null;
    const planCache = new Map();
    let heartbeat;
    let heartbeatRunning = false;
    const timeoutSignal = () => AbortSignal.any([AbortSignal.timeout(30000), ...(signal ? [signal] : [])]);
    const request = async (path, token, data = {}) => {
        const response = await fetch(new URL(path, baseURL), { method: 'POST',
            headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` },
            body: JSON.stringify(data), signal: timeoutSignal() });
        const body = await response.json();
        if (!response.ok) {
            const detail = object(body).error;
            throw new HTTPError(typeof detail === 'string' ? detail : `HTTP ${response.status}`, response.status);
        }
        return body;
    };
    const requestAssignment = async () => {
        if (!credentials)
            throw new ContributorError('No active contributor lease');
        const response = await fetch(new URL(`/api/workers/${credentials.worker}/assignment`, baseURL), {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                Accept: `${TENSOR_CONTENT_TYPE}, ${TENSOR_STREAM_TYPE}, application/json`,
                Authorization: `Bearer ${credentials.token}`,
            },
            body: '{}',
            signal: timeoutSignal(),
        });
        const contentType = response.headers.get('content-type') || '';
        if (!response.ok) {
            let detail;
            try {
                detail = object(await response.json()).error;
            }
            catch {
                detail = undefined;
            }
            throw new HTTPError(typeof detail === 'string' ? detail : `HTTP ${response.status}`, response.status);
        }
        if (contentType.startsWith(TENSOR_STREAM_TYPE)) {
            return { binary: true, contentType, bytes: await readFrameBody(response.body, MAX_STREAM) };
        }
        if (contentType.startsWith(TENSOR_CONTENT_TYPE)) {
            return { binary: true, contentType, bytes: await readFrameBody(response.body, MAX_FRAME) };
        }
        return { binary: false, data: await response.json() };
    };
    const fetchPlanTemplate = async (planId) => {
        const cached = planCache.get(planId);
        if (cached)
            return cached;
        if (!credentials)
            throw new ContributorError('No active contributor lease');
        const response = await fetch(new URL(`/api/workers/${credentials.worker}/plan/${planId}`, baseURL), {
            method: 'GET',
            headers: { Authorization: `Bearer ${credentials.token}` },
            signal: timeoutSignal(),
        });
        const body = await response.json();
        if (!response.ok) {
            const detail = object(body).error;
            throw new HTTPError(typeof detail === 'string' ? detail : `HTTP ${response.status}`, response.status);
        }
        const template = decodePlanTemplate(body);
        planCache.set(planId, template);
        return template;
    };
    const submitBinary = async (contentType, frame) => {
        if (!credentials)
            throw new ContributorError('No active contributor lease');
        const response = await fetch(new URL(`/api/workers/${credentials.worker}/result`, baseURL), {
            method: 'POST',
            headers: { 'Content-Type': contentType, Authorization: `Bearer ${credentials.token}` },
            body: frame,
            signal: timeoutSignal(),
        });
        const body = await response.json();
        if (!response.ok) {
            const detail = object(body).error;
            throw new HTTPError(typeof detail === 'string' ? detail : `HTTP ${response.status}`, response.status);
        }
        return body;
    };
    const workerRequest = (action, data) => {
        if (!credentials)
            throw new ContributorError('No active contributor lease');
        return request(`/api/workers/${credentials.worker}/${action}`, credentials.token, data);
    };
    try {
        while (!signal?.aborted) {
            try {
                if (!credentials) {
                    const joined = decodeJoin(await request('/api/join', joinToken, { client_id: clientId }));
                    if ('state' in joined) {
                        onStatus(joined);
                        return joined;
                    }
                    credentials = joined;
                    if (joined.precision === 'webgpu' && !sdk.device)
                        throw new ContributorError('WebGPU unavailable. Use a supported browser over HTTPS or localhost.');
                    clearInterval(heartbeat);
                    heartbeat = setInterval(async () => {
                        if (heartbeatRunning || !credentials)
                            return;
                        heartbeatRunning = true;
                        try {
                            await workerRequest('heartbeat');
                        }
                        catch (error) {
                            onStatus({ state: 'reconnecting', message: errorMessage(error) });
                        }
                        finally {
                            heartbeatRunning = false;
                        }
                    }, joined.heartbeat_seconds * 1000);
                    onStatus({ state: 'joined', worker: joined.worker, backend: sdk.reason });
                }
                // Retain exactly the same submission across transport failures. ACK loss
                // must never execute another local optimizer step or alter the result.
                if (pending) {
                    const receipt = object(pending.kind === 'binary'
                        ? await submitBinary(pending.contentType, pending.frame)
                        : await workerRequest('result', pending.data));
                    if (receipt.accepted !== true || typeof receipt.version !== 'number' ||
                        !Number.isSafeInteger(receipt.version) || receipt.version < 0)
                        throw new ContributorError('Invalid result acknowledgement');
                    pending = null;
                }
                const rawAssignment = await requestAssignment();
                if (rawAssignment.binary) {
                    const decoded = await decodeHttpBody(rawAssignment.contentType, rawAssignment.bytes);
                    const bundle = decodeBinaryAssignment(decoded.metadata, decoded.tensors);
                    const plans = await Promise.all(bundle.steps.map(async (meta, i) => {
                        const template = await fetchPlanTemplate(meta.plan_id);
                        return materializeStepPlan(template, meta, bundle.stepTensors[i]);
                    }));
                    const trainer = new DiLoCoTrainer(credentials.worker, { sdk, precision: credentials.precision, signal });
                    trainer.restore(bundle.optimizer, bundle.assignment.weights);
                    onStatus({ state: 'training', version: bundle.assignment.version, worker: credentials.worker });
                    const start = performance.now();
                    const result = await trainer.runRound(bundle.assignment, plans);
                    const tensors = {};
                    const dtypes = {};
                    const gradDtype = bundle.assignment.wire_dtype === 'float32' ? 'f32le' : 'f64le';
                    for (const [name, value] of Object.entries(trainer.lastPseudoGradient)) {
                        tensors[`g/${name}`] = value;
                        dtypes[`g/${name}`] = gradDtype;
                    }
                    for (const kind of ['m', 'v']) {
                        for (const [name, value] of Object.entries(trainer.moments[kind])) {
                            tensors[`${kind}/${name}`] = value;
                        }
                    }
                    const encoded = await encodeHttpBody({
                        result: {
                            round_id: result.round_id, version: result.version, worker: result.worker,
                            steps: result.steps, losses: result.losses,
                        },
                        optimizer: { step: trainer.step },
                        stats: { ...result.stats, seconds: (performance.now() - start) / 1000,
                            precision: credentials.precision, adapter: sdk.adapterInfo },
                    }, tensors, dtypes);
                    pending = { kind: 'binary', contentType: encoded.contentType, frame: encoded.bytes };
                    continue;
                }
                const bundle = decodeAssignment(rawAssignment.data);
                if (bundle.state !== 'assignment') {
                    onStatus(bundle);
                    if (bundle.state === 'complete' || bundle.state === 'failed')
                        return bundle;
                    await sleep(1000, signal);
                    continue;
                }
                const trainer = new DiLoCoTrainer(credentials.worker, { sdk, precision: credentials.precision, signal });
                trainer.restore(bundle.optimizer, bundle.assignment.weights);
                onStatus({ state: 'training', version: bundle.assignment.version, worker: credentials.worker });
                const start = performance.now();
                const result = await trainer.runRound(bundle.assignment, bundle.plans);
                pending = { kind: 'json', data: { result, optimizer: trainer.checkpoint(), stats: { ...result.stats,
                            seconds: (performance.now() - start) / 1000, precision: credentials.precision,
                            adapter: sdk.adapterInfo } } };
            }
            catch (error) {
                if (signal?.aborted)
                    break;
                if (error instanceof ContributorError)
                    throw error;
                if (error instanceof HTTPError) {
                    if (error.status === 401) {
                        credentials = null;
                        pending = null;
                        clearInterval(heartbeat);
                    }
                    // Restore committed state after a rejected/aborted round.
                    else if (error.status === 409 && pending)
                        pending = null;
                }
                else if (!(error instanceof Error) || !['TypeError', 'TimeoutError', 'AbortError'].includes(error.name)) {
                    throw error;
                }
                onStatus({ state: 'reconnecting', message: errorMessage(error) });
                await sleep(1500, signal);
            }
        }
        return { state: 'stopped' };
    }
    finally {
        clearInterval(heartbeat);
    }
}
