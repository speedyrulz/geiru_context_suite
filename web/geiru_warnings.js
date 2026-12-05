// Setting checks: a setting that will spoil the render, said before the sampler starts. The pack logs it in the
// console and sends it here, to show as a pop-up in ComfyUI.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const EVENT = "geiru_context_suite.warning";
const LIFE = 15000;                  // ms on screen

api.addEventListener(EVENT, (e) => {
  const { who, text } = e.detail || {};
  if (!text) return;
  const summary = who || "Geiru Context Suite";
  const toast = app.extensionManager?.toast;
  if (typeof toast?.add === "function") {
    try {
      toast.add({ severity: "warn", summary, detail: text, life: LIFE });
      return;
    } catch (err) { /* below */ }
  }
  console.warn(`[${summary}] ${text}`);
});

app.registerExtension({ name: "geiru.context.suite.warnings" });
