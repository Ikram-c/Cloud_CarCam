/* Fetch helpers shared by the control panel and the launcher. */

const REQUEST_TIMEOUT_MS = 20_000;

export const $ = (id) => document.getElementById(id);

/** An error whose message is ready to show to the user. */
export class ApiError extends Error {
  constructor(message, status = 0, fields = []) {
    super(message);
    this.status = status;
    this.fields = fields;     // names of the inputs the server rejected
  }
}

/** Turn FastAPI's error body into one sentence and the inputs at fault. */
function toError(body, status) {
  const detail = body?.detail;
  if (typeof detail === "string") return new ApiError(detail, status);
  if (!Array.isArray(detail)) {
    return new ApiError(`The server answered with an error (${status}).`, status);
  }
  const fields = [...new Set(detail.map((d) => String(d.loc?.[1] ?? "request")))];
  const names = fields.join(", ").replaceAll("_", " ");
  return new ApiError(`Check these fields: ${names}.`, status, fields);
}

/** Call the API; resolves to parsed JSON or throws an ApiError. */
export async function api(path, body) {
  const options = { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) };
  if (body !== undefined) {
    options.method = "POST";
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError("Could not reach the server. Check that it is running and try again.");
  }
  const payload = await response.json().catch(() => null);
  if (!response.ok) throw toError(payload, response.status);
  return payload;
}

/** Repeat an async step until it returns true, slowing down on failure. */
export function pollUntil(step, { interval, maxInterval = 8000, onTrouble = () => {} }) {
  let timer = 0;
  let delay = interval;
  async function tick() {
    try {
      const finished = await step();
      onTrouble(null);
      if (finished) return;
      delay = interval;
    } catch (error) {
      onTrouble(error);
      delay = Math.min(maxInterval, delay * 2);
    }
    timer = setTimeout(tick, delay);
  }
  tick();
  return () => clearTimeout(timer);
}
