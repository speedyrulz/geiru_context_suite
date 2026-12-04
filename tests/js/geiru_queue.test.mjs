// web/geiru_queue.js: did ComfyUI take the run, and which prompt is it?
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { api, app, loadWeb, settle } from "./fake_comfy.mjs";

const { isRun, queueRun, QUEUE_CHECK } = await loadWeb("geiru_queue.js");
const realQueue = app.queuePrompt;
QUEUE_CHECK.ms = 30;

beforeEach(() => {
  api.reset();
  app.queuePrompt = realQueue;
});

test("a run ComfyUI takes: queued, with its prompt id", async () => {
  assert.deepEqual(await queueRun(), { queued: true, promptId: "p1", ended: undefined });
  assert.deepEqual(await queueRun(), { queued: true, promptId: "p2", ended: undefined });
});

test("a run ComfyUI turns down: not queued", async () => {
  api.rejectNext = 1;
  assert.deepEqual(await queueRun(), { queued: false, promptId: null, ended: undefined });
  assert.deepEqual(await queueRun(), { queued: true, promptId: "p1", ended: undefined });
});

test("app.queuePrompt busy with an earlier run: ours goes out just after, and its id is still found", async () => {
  app.queuePrompt = async function () {
    setTimeout(() => api.queuePrompt(0, {}), 5);      // sent by the loop that is still running
    return false;
  };
  assert.deepEqual(await queueRun(), { queued: true, promptId: "p1", ended: undefined });
});

test("app.queuePrompt throwing before it sends anything: not queued, and nothing left waiting", async () => {
  app.queuePrompt = async () => { throw new Error("graph error"); };
  assert.deepEqual(await queueRun(), { queued: false, promptId: null, ended: undefined });
  assert.equal(api.__geiruQueue.waiters.length, 0);
});

test("no answer to go by: falls back to whether ComfyUI has a run going", async () => {
  app.queuePrompt = async () => true;                   // a frontend that doesn't send it with api.queuePrompt
  assert.deepEqual(await queueRun(), { queued: false, promptId: null, ended: undefined });
  assert.equal(api.__geiruQueue.waiters.length, 0, "the waiter is dropped, so it can't catch a later run");
  api.queue.queue_pending = [[1, "x"]];
  assert.deepEqual(await queueRun(), { queued: true, promptId: null, ended: undefined });
  api.queue.queue_pending = [];
  app.queuePrompt = async () => { setTimeout(() => api.emit("execution_start", { prompt_id: "x" }), 5); return true; };
  assert.deepEqual(await queueRun(), { queued: true, promptId: null, ended: undefined });
  app.queuePrompt = async () => { setTimeout(() => api.emit("execution_error", { prompt_id: "y" }), 5); return true; };
  assert.deepEqual(await queueRun(), { queued: true, promptId: null, ended: false });
  await settle();
});

// ---------------------------------------------------------------- B12: only this run's own events

test("a run that finished before its id came back is reported as ended", async () => {
  app.queuePrompt = async function () {
    const res = await api.queuePrompt(0, {});
    api.emit("execution_success", { prompt_id: res.prompt_id });   // a cached run: done at once
    return true;
  };
  assert.deepEqual(await queueRun(), { queued: true, promptId: "p1", ended: true });
});

test("isRun: the node's own prompt, or any when either id isn't known", () => {
  assert.equal(isRun({ detail: { prompt_id: "a" } }, "a"), true);
  assert.equal(isRun({ detail: { prompt_id: "b" } }, "a"), false);
  assert.equal(isRun({ detail: { prompt_id: "b" } }, null), true);
  assert.equal(isRun({ detail: {} }, "a"), true);
  assert.equal(isRun(undefined, "a"), true);
});
