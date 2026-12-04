export type ResponseFormat = "token" | "logits";
export function responseFormat(value: unknown): ResponseFormat {
  if (value !== "token" && value !== "logits") {
    throw Error("Expected token or logits response format");
  }
  return value;
}
export function topToken(logits: Float32Array) {
  if (!logits.length || !logits.every(Number.isFinite)) {
    throw Error("Invalid logits");
  }
  let top = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[top]) top = i;
  return top;
}
export function tokenBody(token: number) {
  const body = new ArrayBuffer(4);
  if (!Number.isSafeInteger(token) || token < 0 || token > 0xffffffff) {
    throw Error("Invalid token");
  }
  new DataView(body).setUint32(0, token, true);
  return body;
}
export function readResponse(
  raw: ArrayBuffer,
  format: ResponseFormat,
  vocab: number,
) {
  if (raw.byteLength !== (format === "token" ? 4 : vocab * 4)) {
    throw Error("Wrong worker response size");
  }
  const logits = format === "logits" ? new Float32Array(raw) : null;
  const top = logits ? topToken(logits) : new DataView(raw).getUint32(0, true);
  if (top >= vocab) throw Error("Worker token outside vocabulary");
  return { top, logits };
}
