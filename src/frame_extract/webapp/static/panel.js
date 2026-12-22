/* Control panel: screens, launching runs, progress, and results. */

import { $, api, pollUntil } from "./api.js";
import { openFootage } from "./review.js";

const POLL_MS = 500;
const SCREENS = ["welcome", "configure", "processing", "complete", "review"];
const BASE_TITLE = document.title;

/* ---------- screens ----------
   The address bar's hash names the screen, so the browser's back button
   and swipe gesture move between screens instead of leaving the panel. */
function showScreen(name, { focus = true } = {}) {
  for (const screen of SCREENS) $(`screen-${screen}`).hidden = screen !== name;
  const heading = $(`title-${name}`);
  document.title = name === "welcome"
    ? BASE_TITLE : `${heading.textContent.trim()} · ${BASE_TITLE}`;
  if (focus) heading.focus();
}

function go(name, { replace = false } = {}) {
  history[replace ? "replaceState" : "pushState"](null, "", `#${name}`);
  showScreen(name);
}

/** Show what the hash asks for, without inventing a run that isn't there. */
async function restore(options) {
  const name = location.hash.slice(1);
  if (name === "content") return;
  if (name !== "processing" && name !== "complete") {
    showScreen(SCREENS.includes(name) ? name : "welcome", options);
    return;
  }
  const status = await api("/api/status").catch(() => null);
  if (status?.state === "running") {
    showScreen("processing", options);
    followRun();
  } else if (status && status.state !== "idle") {
    renderComplete(status);
    showScreen("complete", options);
  } else {
    showScreen("welcome", options);
  }
}

/* ---------- launching ---------- */
function gateChoices() {
  const switches = document.querySelectorAll("#gates input");
  return Object.fromEntries([...switches].map((s) => [s.dataset.gate, s.checked]));
}

async function launch(payload, errorBox) {
  const buttons = [$("btn-demo"), $("btn-start")];
  for (const button of buttons) button.disabled = true;
  errorBox.textContent = "";
  $("processing-notice").textContent = "";
  try {
    await api("/api/extract", payload);
  } catch (error) {
    if (error.status !== 409) {
      errorBox.textContent = error.message;
      return;
    }
    $("processing-notice").textContent =
      "Another run was already in progress, so this shows that one.";
  } finally {
    for (const button of buttons) button.disabled = false;
  }
  go("processing");
  followRun();
}

function configuredRun() {
  const payload = { gates: gateChoices() };
  if ($("in-network").value) payload.network = $("in-network").value;
  if ($("in-sampling").value) payload.sampling = $("in-sampling").value;
  if ($("path-fields").hidden) return payload;
  if ($("in-videos").value) payload.videos = $("in-videos").value;
  if ($("in-output").value) payload.output = $("in-output").value;
  if ($("in-gpx").value !== "config") payload.gpx_source = $("in-gpx").value;
  if ($("in-gpx").value === "local") payload.gpx_path = $("in-gpx-path").value;
  return payload;
}

/* ---------- progress ---------- */
let stopPolling = () => {};

function followRun() {
  stopPolling();
  renderProgress(0, null);
  let troubled = false;
  stopPolling = pollUntil(async () => {
    const status = await api("/api/status");
    if (status.state === "running") {
      renderProgress(Math.round(status.progress * 100), status.video);
      return false;
    }
    renderComplete(status);
    if (!$("screen-processing").hidden) go("complete", { replace: true });
    return true;
  }, {
    interval: POLL_MS,
    onTrouble(error) {
      if (error) $("processing-notice").textContent = `${error.message} Retrying…`;
      else if (troubled) $("processing-notice").textContent = "";
      troubled = Boolean(error);
    },
  });
}

function renderProgress(percent, video) {
  $("progress").value = percent;
  $("progress-label").textContent = `${percent}%`;
  $("processing-video").textContent = video ? `Processing ${video}` : "Starting pipeline…";
}

/* ---------- results ---------- */
function renderComplete({ state, error, summaries = [], zones = {}, network }) {
  const failed = state === "failed";
  $("title-complete").textContent = failed ? "Processing failed" : "Processing Complete";
  $("complete-error").textContent = failed ? `The run stopped: ${error ?? "unknown error"}` : "";
  $("complete-empty").hidden = failed || summaries.length > 0;
  $("summary").hidden = summaries.length === 0;
  $("btn-to-review").hidden = summaries.length === 0;
  $("summary").querySelector("tbody").replaceChildren(...summaries.map((v) => {
    const row = document.createElement("tr");
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = v.video;
    row.append(name);
    for (const count of [v.sampled, v.kept, v.blur, v.exposure, v.duplicate, v.reflectance]) {
      row.insertCell().textContent = count;
    }
    return row;
  }));
  $("zone-chips").replaceChildren(...Object.entries(zones).map(([zone, count]) => {
    const chip = document.createElement("li");
    chip.className = "chip";
    chip.textContent = `${zone}: ${count} ${count === 1 ? "chunk" : "chunks"}`
      + (network ? ` (${network})` : "");
    return chip;
  }));
}

/* ---------- setup ---------- */
async function loadOptions() {
  // Without this the form still works, using the configured network.
  const options = await api("/api/networks").catch(() => null);
  if (!options) return;
  $("in-network").replaceChildren(...options.networks.map((name) =>
    new Option(name, name, name === options.default, name === options.default)));
  $("path-fields").hidden = options.demo_only;
  $("welcome-local").hidden = options.demo_only;
  $("welcome-hosted").hidden = !options.demo_only;
  if (options.demo_only) {
    $("btn-demo").textContent = "Run Demo";
    $("btn-configure").textContent = "Adjust Settings";
    $("title-configure").textContent = "Demo settings";
  }
}

$("btn-demo").addEventListener("click", () =>
  launch({ demo: true, gates: gateChoices() }, $("welcome-error")));
$("btn-configure").addEventListener("click", () => go("configure"));
$("btn-review").addEventListener("click", () => go("review"));
$("btn-to-review").addEventListener("click", () => go("review"));
for (const button of document.querySelectorAll("[data-goto]")) {
  button.addEventListener("click", () => go(button.dataset.goto));
}
$("in-gpx").addEventListener("change", () => {
  const local = $("in-gpx").value === "local";
  $("gpx-path-field").hidden = !local;
  $("in-gpx-path").required = local;
});
$("configure-form").addEventListener("submit", (event) => {
  event.preventDefault();
  launch(configuredRun(), $("configure-error"));
});
$("review-file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) openFootage(file);
});
window.addEventListener("popstate", () => restore());

await loadOptions();
await restore({ focus: false });
