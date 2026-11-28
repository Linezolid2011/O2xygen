// Thin fetch wrappers around the FastAPI backend.
export async function errDetail(r) {
  // non-OK bodies may be plain text ("Internal Server Error") - never let
  // JSON.parse of that kill the app with a confusing SyntaxError
  try {
    const d = await r.json();
    return d.detail?.toString() || r.statusText;
  } catch {
    return `${r.status} ${r.statusText}`;
  }
}
async function jpost(url, payload) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (r.status === 503) return { ...(await r.json()), _unavailable: true };
  if (!r.ok) throw new Error(await errDetail(r));
  return r.json();
}
async function jget(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await errDetail(r));
  return r.json();
}

export const api = {
  system: () => jget("/api/system"),
  state: (tDays) => tDays == null ? jget("/api/state")
                                  : jget(`/api/state?t_days=${tDays}`),
  // tDays=null -> 'current time' resolved INSIDE the server lock, so a
  // slow poll never scrubs the live clock back to its stale timestamp
  body: (name, tDays) => tDays == null
    ? jget(`/api/body/${encodeURIComponent(name)}`)
    : jget(`/api/body/${encodeURIComponent(name)}?t_days=${tDays}`),
  structure: (name, req) => jpost(`/api/body/${encodeURIComponent(name)}/structure`, req),
  temperature: (name, req) => jpost(`/api/body/${encodeURIComponent(name)}/temperature`, req),
  climate: (name) => jget(`/api/body/${encodeURIComponent(name)}/climate`),
  starStatus: () => jget("/api/star/status"),
  starEnsure: () => jget("/api/star/ensure"),
  starEstimate: (req) => jpost("/api/star/estimate", req),
  starEdit: (req) => jpost("/api/star/edit", req),
  starPreview: (req) => jpost("/api/star/preview", req),
  bodyEdit: (req) => jpost(`/api/body/${encodeURIComponent(req.name)}/edit`, req),
  bodyPreview: (req) => jpost(`/api/body/${encodeURIComponent(req.name)}/preview`, req),
  observations: () => jget("/api/observations"),
  observation: (name) => jget(`/api/observation?name=${encodeURIComponent(name)}`),
  observationSave: (req) => jpost("/api/observations", { ...req, confirm: true }),
  observationDelete: (name) => jpost("/api/observations/delete", { name, confirm: true }),
  atmosphereDefaults: () => jget("/api/atmosphere/defaults"),
  atmosphereStart: (body) => jpost("/api/atmosphere", { body }),
  atmosphereStatus: (body) => jget(`/api/atmosphere?body=${encodeURIComponent(body)}`),
  addBodyPreview: (req) => jpost("/api/add_body/preview", req),
  addBody: (req) => jpost("/api/add_body", { ...req, confirm: true }),
  worlds: () => jget("/api/worlds"),
  worldLoad: (name) => jpost("/api/world/load", { name }),
  worldSave: (name) => jpost("/api/world/save", { name }),
  worldAlign: () => jpost("/api/world/align", { confirm: true }),
  astroFrame: () => jget("/api/astroframe"),
  astroFrameSave: (req) => jpost("/api/astroframe", req),
  sky: (body, mlim = 8.0) =>
    jget(`/api/sky?body=${encodeURIComponent(body)}&mlim=${mlim}`),
  evolveStart: (durationDays, speedDps, climateBody = null) =>
    jpost("/api/evolve/start", {
      duration_days: durationDays, speed_days_per_s: speedDps,
      ...(climateBody ? { climate: { body: climateBody } } : {}),
    }),
  evolvePause: () => jpost("/api/evolve/pause", {}),
  evolveResume: () => jpost("/api/evolve/resume", {}),
  evolveCancel: () => jpost("/api/evolve/cancel", {}),
  evolveSpeed: (speedDps) => jpost("/api/evolve/speed", { speed_days_per_s: speedDps }),
  evolveStatus: () => jget("/api/evolve/status"),
};
