// The opt-in bridge to the desktop companion (`v2m serve`).
//
// The page runs YIN and cannot run pYIN; the companion answers the desktop's
// own export payload over loopback when the singer asks for it. Nothing here
// is stored, sent without the checkbox, or allowed to replace the page's own
// reading: this module only speaks the two routes and maps a failure to a
// message key. `fetchImpl` is injected so Node tests prove every path without
// a server, and the browser resolves `globalThis.fetch` at call time so a
// check can watch the page's real requests.

export const COMPANION_URL = "http://127.0.0.1:8765";
export const HEALTH_TIMEOUT_MS = 1500;
export const ANALYZE_TIMEOUT_MS = 30000;

// Companion error codes translated for the page. A code outside this table is
// the generic refusal sentence, never the server's English code on screen.
export const COMPANION_ERROR_KEYS = {
  audio: "companion_audio",
  busy: "companion_busy",
  incomplete: "companion_incomplete",
  "media-type": "companion_media",
  "too-large": "companion_too_large",
};

/** The `strings.json` key for a failed request result. */
export function companionResultKey(result) {
  if (result?.ok) return null;
  if (result?.kind === "offline") return "companion_offline";
  if (result?.kind === "timeout") return "companion_timeout";
  if (result?.kind === "version") return "companion_version";
  return COMPANION_ERROR_KEYS[result?.code] ?? "companion_refused";
}

async function fetchWithTimeout(fetchImpl, url, init, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetchImpl(url, { ...init, signal: controller.signal });
    return { response };
  } catch (error) {
    if (error?.name === "AbortError" || controller.signal.aborted) return { timedOut: true };
    return { offline: true };
  } finally {
    clearTimeout(timer);
  }
}

async function readJson(response) {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

/**
 * Ask the companion to analyze one WAV take.
 *
 * `GET /health` must name this app, API version 1 and the `analyze` feature
 * before a single audio byte is posted; `POST /analyze` then receives the
 * WAV as `audio/wav`. Every failure is a result object, never a throw: the
 * page keeps its own reading and only prints the translated sentence.
 */
export async function requestCompanion(wav, options = {}) {
  const baseUrl = (options.baseUrl ?? COMPANION_URL).replace(/\/+$/, "");
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const healthTimeoutMs = options.healthTimeoutMs ?? HEALTH_TIMEOUT_MS;
  const analyzeTimeoutMs = options.analyzeTimeoutMs ?? ANALYZE_TIMEOUT_MS;
  if (typeof fetchImpl !== "function") return { ok: false, kind: "offline" };

  const healthCall = await fetchWithTimeout(
    fetchImpl,
    `${baseUrl}/health`,
    { method: "GET" },
    healthTimeoutMs,
  );
  if (healthCall.timedOut) return { ok: false, kind: "timeout" };
  if (healthCall.offline) return { ok: false, kind: "offline" };
  const healthResponse = healthCall.response;
  if (!healthResponse.ok) {
    return { ok: false, kind: "refused", status: healthResponse.status };
  }
  const health = await readJson(healthResponse);
  if (
    !health ||
    health.app !== "v2m" ||
    health.api !== 1 ||
    !Array.isArray(health.features) ||
    !health.features.includes("analyze")
  ) {
    return { ok: false, kind: "version" };
  }

  const analyzeCall = await fetchWithTimeout(
    fetchImpl,
    `${baseUrl}/analyze`,
    { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav },
    analyzeTimeoutMs,
  );
  if (analyzeCall.timedOut) return { ok: false, kind: "timeout" };
  if (analyzeCall.offline) return { ok: false, kind: "offline" };
  const analyzeResponse = analyzeCall.response;
  if (!analyzeResponse.ok) {
    const error = await readJson(analyzeResponse);
    const code = typeof error?.error === "string" ? error.error : undefined;
    const result = { ok: false, kind: "refused", status: analyzeResponse.status };
    if (code) result.code = code;
    return result;
  }
  const payload = await readJson(analyzeResponse);
  if (
    !payload ||
    payload.api !== 1 ||
    !payload.report ||
    typeof payload.report !== "object"
  ) {
    return { ok: false, kind: "version" };
  }
  return { ok: true, report: payload.report };
}
