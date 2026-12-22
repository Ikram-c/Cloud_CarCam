/* Launcher: pick local or cloud, then start it. */

import { $, api, pollUntil } from "./api.js";

const POLL_MS = 1200;

function element(tag, text, properties = {}) {
  return Object.assign(document.createElement(tag), { textContent: text, ...properties });
}

/* ---------- mode ---------- */
function applyMode() {
  const cloud = document.querySelector("input[name=mode]:checked").value === "cloud";
  $("mode-local").hidden = cloud;
  $("mode-cloud").hidden = !cloud;
}
for (const radio of document.querySelectorAll("input[name=mode]")) {
  radio.addEventListener("change", applyMode);
}

/* ---------- local ---------- */
$("btn-local").addEventListener("click", async () => {
  $("btn-local").disabled = true;
  $("local-error").textContent = "";
  try {
    const { url } = await api("/api/local/start", {});
    window.location.assign(url);
  } catch (error) {
    $("local-error").textContent = error.message;
  } finally {
    $("btn-local").disabled = false;
  }
});

/* ---------- cloud ---------- */
function showSubmitting() {
  const line = element("p", "", { className: "ok" });
  line.append(
    element("span", "", { className: "spinner", ariaHidden: "true" }),
    "Packaging the repo and submitting the job…",
  );
  $("cloud-status").replaceChildren(line);
}

function showSubmitted({ job_name: name, console_url: consoleUrl, outputs_uri: outputs }) {
  const done = element("p", `Submitted ${name}. `, { className: "ok" });
  done.append(element("a", "Open it in Cloud Console (new tab)", {
    href: consoleUrl, target: "_blank", rel: "noopener noreferrer",
  }));
  $("cloud-status").replaceChildren(done, element("p", `Results will appear in ${outputs}`));
}

function showCloudError(message) {
  $("cloud-status").replaceChildren();
  $("cloud-error").textContent = message;
}

function markInvalid(names) {
  const inputs = [...$("cloud-form").elements].filter((input) => input.name);
  for (const input of inputs) {
    if (names.includes(input.name)) input.setAttribute("aria-invalid", "true");
    else input.removeAttribute("aria-invalid");
  }
  inputs.find((input) => names.includes(input.name))?.focus();
}

$("cloud-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  markInvalid([]);
  const button = $("btn-cloud");
  button.disabled = true;
  $("cloud-error").textContent = "";
  try {
    await api("/api/cloud/submit", Object.fromEntries(new FormData(event.target)));
  } catch (error) {
    showCloudError(error.message);
    markInvalid(error.fields ?? []);
    button.disabled = false;
    return;
  }
  showSubmitting();
  pollUntil(async () => {
    const status = await api("/api/cloud/status");
    if (status.state === "submitting") return false;
    button.disabled = false;
    if (status.state === "submitted") showSubmitted(status.detail);
    else showCloudError(`The job was not submitted: ${status.error}`);
    return true;
  }, { interval: POLL_MS });
});

applyMode();
const { machine_types: machines } = await api("/api/options").catch(() => ({ machine_types: [] }));
$("in-machine").replaceChildren(...machines.map((name) => new Option(name, name)));
