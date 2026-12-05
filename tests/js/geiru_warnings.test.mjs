// web/geiru_warnings.js: the pack's setting checks, shown as a pop-up in ComfyUI.
import { test } from "node:test";
import assert from "node:assert/strict";
import { api, app, loadWeb } from "./fake_comfy.mjs";

await loadWeb("geiru_warnings.js");

test("F7: a setting check shows as a warning pop-up", () => {
  const shown = [];
  app.extensionManager = { toast: { add: (t) => shown.push(t) } };
  api.emit("geiru_context_suite.warning", { who: "Geiru Context", text: "the held audio starts at frame 85" });
  assert.equal(shown.length, 1);
  assert.equal(shown[0].severity, "warn");
  assert.equal(shown[0].summary, "Geiru Context");
  assert.equal(shown[0].detail, "the held audio starts at frame 85");
  assert.ok(shown[0].life >= 5000);
});

test("F7: without ComfyUI's pop-ups, it goes to the browser console", () => {
  delete app.extensionManager;
  const logged = [];
  const warn = console.warn;
  console.warn = (m) => logged.push(m);
  try {
    api.emit("geiru_context_suite.warning", { who: "Geiru Hybrid Windows", text: "context_length 120 isn't 17n + 5" });
    api.emit("geiru_context_suite.warning", {});           // nothing to say
  } finally {
    console.warn = warn;
  }
  assert.deepEqual(logged, ["[Geiru Hybrid Windows] context_length 120 isn't 17n + 5"]);
});
