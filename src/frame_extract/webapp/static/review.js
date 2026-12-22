/* Footage review: a chart over the user's own video that replays how the
   last run processed it. The data comes from /api/timeline: frame capture
   times and on-disk sizes, chunk boundaries, and coverage windows. */

import { $, api } from "./api.js";

const BLUE = "#58a6ff", GREEN = "#3fb950", AMBER = "#d29922", TEXT = "#e6edf3";
const MARGIN = 12;
const CAPTION_SECONDS = 2;

const video = $("review-video");
const canvas = $("overlay-canvas");
const ctx = canvas.getContext("2d");
let timeline = null;
let uploads = [];          // [{ t, bytes }] simulated drain over the windows
let frameRequest = 0;
let objectUrl = null;

export async function openFootage(file) {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  video.src = objectUrl;
  $("review-error").textContent = "";
  $("player").hidden = false;
  await loadTimeline(file.name.replace(/\.[^.]+$/, ""));
  $("overlay-controls").hidden = !timeline || Boolean(video.error);
  draw();
}

async function loadTimeline(stem) {
  timeline = null;
  uploads = [];
  const notice = $("review-notice");
  notice.textContent = "";
  $("timeline-summary").textContent = "";
  try {
    timeline = await api(`/api/timeline?video=${encodeURIComponent(stem.slice(0, 255))}`);
  } catch (error) {
    notice.textContent = error.status === 404
      ? "There are no results to overlay yet. Run the demo or an extraction first, then choose the same footage here."
      : `The processing timeline could not be loaded. ${error.message}`;
    return;
  }
  if (!timeline.matched) {
    notice.textContent = `The last run did not include “${stem}”, so this shows the timeline of “${timeline.video}”.`;
  }
  uploads = simulateUploads(timeline);
  $("timeline-summary").textContent = summarise(timeline);
}

const plural = (count, noun) => `${count} ${noun}${count === 1 ? "" : "s"}`;

/** The chart's content as text, for anyone who cannot see the canvas. */
function summarise({ video: name, series, chunks, upstream, network }) {
  const parts = [`${name}: ${plural(series.length, "frame")} kept in ${plural(chunks.length, "chunk")}.`];
  if (upstream.length) {
    const windows = upstream.map((w) => `${w.zone} from ${w.t0.toFixed(1)} s to ${w.t1.toFixed(1)} s`);
    parts.push(`Upload windows on ${network}: ${windows.join("; ")}.`);
  } else {
    parts.push("No upload windows.");
  }
  return parts.join(" ");
}

/** Captured bytes queue up and drain only inside coverage windows. */
function simulateUploads({ series, upstream, duration, step }) {
  if (!series.length) return [];
  const last = series.at(-1);
  const covered = upstream.reduce((sum, w) => sum + (w.t1 - w.t0), 0);
  const rate = covered > 0 ? last.bytes / covered : 0;
  const curve = [];
  let captured = 0, uploaded = 0, next = 0;
  for (let t = 0; t <= Math.max(duration, last.t) + step; t += step) {
    while (next < series.length && series[next].t <= t) captured = series[next++].bytes;
    if (upstream.some((w) => t >= w.t0 && t <= w.t1)) {
      uploaded = Math.min(captured, uploaded + rate * step);
    }
    curve.push({ t, bytes: uploaded });
  }
  return curve;
}

function draw() {
  cancelAnimationFrame(frameRequest);
  render();
  if (!video.paused && !video.ended) frameRequest = requestAnimationFrame(draw);
}

function render() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const density = window.devicePixelRatio || 1;
  const pixelW = Math.round(w * density), pixelH = Math.round(h * density);
  if (canvas.width !== pixelW || canvas.height !== pixelH) {
    canvas.width = pixelW;
    canvas.height = pixelH;
  }
  ctx.setTransform(density, 0, 0, density, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (!timeline || !$("overlay-toggle").checked) return;

  const { series, chunks, upstream } = timeline;
  const now = video.currentTime;
  const end = Math.max(video.duration || 0, timeline.duration, series.at(-1)?.t ?? 0) || 1;
  const top = h * 0.62, bottom = h - 20;
  const peak = series.at(-1)?.bytes || 1;
  const x = (t) => MARGIN + Math.min(1, t / end) * (w - 2 * MARGIN);
  const y = (bytes) => bottom - (bytes / peak) * (bottom - top);
  const past = (points) => points.filter((p) => p.t <= now).map((p) => [x(p.t), y(p.bytes)]);
  const vertical = (at, from, colour) => stroke([[at, from], [at, bottom]], colour, 1);

  ctx.fillStyle = "rgba(13, 17, 23, .8)";
  ctx.fillRect(0, 0, w, 32);
  ctx.fillRect(0, top - 44, w, h - top + 44);

  for (const win of upstream) {
    ctx.fillStyle = "rgba(63, 185, 80, .22)";
    ctx.fillRect(x(win.t0), top - 18, Math.max(2, x(win.t1) - x(win.t0)), bottom - top + 18);
    label(win.zone, x(win.t0) + 4, top - 4, GREEN);
  }
  chunks.forEach((chunk, i) => {
    if (chunk.t > now) return;
    vertical(x(chunk.t), top, AMBER);
    label(`chunk ${i + 1}`, Math.min(x(chunk.t) + 4, w - 64), top + 16, AMBER);
  });
  stroke(past(series), BLUE, 2);
  stroke(past(uploads), GREEN, 2);
  vertical(x(now), top - 18, TEXT);

  label(caption(now), MARGIN, 21, TEXT, 600);
  let legendX = MARGIN;
  for (const [text, colour] of [["● captured", BLUE], ["● uploaded", GREEN], ["| chunk", AMBER]]) {
    legendX += label(text, legendX, top - 26, colour) + 16;
  }
}

function label(text, x, y, colour, weight = 400) {
  ctx.font = `${weight} 14px system-ui, sans-serif`;
  ctx.fillStyle = colour;
  ctx.fillText(text, x, y);
  return ctx.measureText(text).width;
}

function stroke(points, colour, width) {
  if (points.length < 2) return;
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.beginPath();
  for (const [px, py] of points) ctx.lineTo(px, py);
  ctx.stroke();
}

function caption(now) {
  const { series, chunks, upstream, network } = timeline;
  const win = upstream.find((u) => now >= u.t0 && now <= u.t1);
  if (win) return `Uploading in ${win.zone} (${network})`;
  const index = chunks.findLastIndex((c) => c.t <= now && now - c.t < CAPTION_SECONDS);
  if (index >= 0) return `Chunk ${index + 1} created, ${plural(chunks[index].frames, "frame")} long`;
  const kept = series.filter((p) => p.t <= now).length;
  return kept ? `Capturing: ${plural(kept, "frame")} kept` : "Waiting for the first kept frame";
}

$("overlay-toggle").addEventListener("change", draw);
$("overlay-opacity").addEventListener("input", (event) => {
  canvas.style.opacity = event.target.value / 100;
});
for (const name of ["play", "pause", "seeked", "loadedmetadata"]) {
  video.addEventListener(name, draw);
}
video.addEventListener("error", () => {
  if (video.src) {
    $("player").hidden = true;
    $("overlay-controls").hidden = true;
    $("review-error").textContent =
      "This browser cannot play that file. Try an MP4 encoded as H.264.";
  }
});
new ResizeObserver(draw).observe(canvas);
