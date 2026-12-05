// Geiru Window Director's buttons (web/window_director.js) against a fake ComfyUI frontend.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { api, app, button, click, dialogs, loadWeb, settle, text, widget } from "./fake_comfy.mjs";

await loadWeb("window_director.js");

let node, status;

beforeEach(async () => {
  api.reset();
  app.graph._nodes.length = 0;
  app.queued = 0;
  status = { run: "take1", total: 3, approved: 0, pending: 0, all_made: false, blended: false, joined: false,
             msg: "", thumbs: {}, aspect: 1.5 };
  api.routes["/geiru_window_director/status"] = () => [200, status];
  api.routes["/geiru_window_director/reset"] = () => [200, { ...status, total: 0 }];
  node = await app.addNode("GeiruWindowDirector", {
    run_name: "take1", rewind_to_window: 1, new_seed_on_reroll: false, keep_late_steps: false, bypass_blend: false,
    preview: "this window", action: "reroll",
  });
  await settle();
});

const busy = () => button(node, "Run/Re-roll").disabled;    // off only while a run is out

// the node fetches its status again when run_name changes: the same, from a test
async function refresh() {
  const w = widget(node, "run_name");
  w.callback?.(w.value);
  await settle();
}

// the server's side of a finished window: the status event, then the run's success
async function finish(s) {
  status = { ...status, ...s };
  api.emit("geiru_window_director.status", status);
  api.emit("execution_success", { prompt_id: api.prompts.at(-1) });
  await settle();
}

test("Approve queues one run with the approve action, then leaves a plain Run as a re-roll", async () => {
  let sent;
  const wrapped = api.queuePrompt;          // geiru_queue.js's wrapper
  api.queuePrompt = async function (...a) { sent = widget(node, "action").value; return wrapped.apply(this, a); };
  try {
    await click(button(node, "Approve"));
  } finally {
    api.queuePrompt = wrapped;
  }
  assert.equal(sent, "approve");
  assert.equal(widget(node, "action").value, "reroll");
  assert.equal(busy(), true);
  await finish({ pending: 1 });
  assert.equal(busy(), false);
});

test("B2: a run ComfyUI turns down gives the buttons back", async () => {
  api.rejectNext = 1;
  await click(button(node, "Approve"));
  await settle();
  assert.equal(busy(), false);
  assert.match(text(node), /ComfyUI didn't run it/);
});

test("B2: Stop gives the buttons back while a run is out", async () => {
  await click(button(node, "Run/Re-roll"));
  assert.equal(busy(), true);
  await click(button(node, "Stop"));
  assert.equal(busy(), false);
  assert.ok(button(node, "Direct"));
  await finish({ pending: 1 });              // the old run finishing doesn't press anything
  assert.equal(app.queued, 1);
});

test("Direct approves window after window until every window is made", async () => {
  await click(button(node, "Direct"));
  await finish({ pending: 1 });
  await finish({ approved: 1, pending: 2 });
  await finish({ approved: 2, pending: 3 });
  assert.equal(app.queued, 3);
  assert.equal(busy(), false);
  assert.ok(button(node, "Direct"));
});

test("F3: with blend_when_done, Direct presses Blend all once every window is made", async () => {
  node.widgets.push({ name: "blend_when_done", value: true });
  const actions = [];
  const wrapped = api.queuePrompt;
  api.queuePrompt = async function (...a) { actions.push(widget(node, "action").value); return wrapped.apply(this, a); };
  try {
    await click(button(node, "Direct"));
    assert.match(text(node), /Directing, then Blend all/);
    await finish({ pending: 1 });
    await finish({ approved: 1, pending: 2 });
    await finish({ approved: 2, pending: 3 });          // every window made: the blend goes out
    assert.deepEqual(actions, ["approve", "approve", "approve", "blend"]);
    assert.equal(busy(), true);
    await finish({ approved: 3, pending: 0, blended: true });
    assert.equal(app.queued, 4);
    assert.equal(busy(), false);
    assert.equal(button(node, "Direct").disabled, true);   // nothing left to do
  } finally {
    api.queuePrompt = wrapped;
  }
});

test("F3: Direct on a take with every window made and blend_when_done on only blends", async () => {
  node.widgets.push({ name: "blend_when_done", value: true });
  status = { ...status, approved: 2, pending: 3 };
  await refresh();
  assert.equal(button(node, "Direct").disabled, false);
  await click(button(node, "Direct"));
  assert.equal(widget(node, "action").value, "reroll");   // put back after queueing
  await finish({ approved: 3, pending: 0, blended: true });
  assert.equal(app.queued, 1);
  assert.equal(busy(), false);
});

test("F3: without blend_when_done, Direct stops when every window is made", async () => {
  node.widgets.push({ name: "blend_when_done", value: false });
  status = { ...status, approved: 2, pending: 3 };
  await refresh();
  assert.equal(button(node, "Direct").disabled, true);
});

test("F3: a blend that fails ends the directed take", async () => {
  node.widgets.push({ name: "blend_when_done", value: true });
  status = { ...status, approved: 2, pending: 3 };
  await refresh();
  await click(button(node, "Direct"));
  api.emit("execution_error", { prompt_id: api.prompts.at(-1) });
  await settle();
  assert.equal(busy(), false);
  assert.equal(app.queued, 1);
  assert.ok(button(node, "Direct"));
});

test("F6: the status line shows the step being rendered, then about how long the rest takes", async () => {
  status = { ...status, approved: 1, pending: 0, per_window: 40 };
  await refresh();
  assert.match(text(node), /about 40 s a window, 1 min 20 s for the other 2/);
  await click(button(node, "Approve"));
  const before = node._gwd.strip.children.map((c) => c);
  api.emit("geiru_window_director.progress", { run: "take1", window: 2, of: 3, step: 3, steps: 8, elapsed: 12.4 });
  await settle();
  assert.match(text(node), /window 2: step 3 of 8, 12 s/);
  // only the line changes, the squares are the same ones: a hover preview keeps playing
  assert.ok(before.length === 3 && node._gwd.strip.children.every((c, i) => c === before[i]));
  api.emit("geiru_window_director.progress", { run: "other", window: 1, of: 3, step: 1, steps: 8, elapsed: 1 });
  await settle();
  assert.match(text(node), /window 2: step 3 of 8/);
  await finish({ approved: 1, pending: 2, per_window: 42, msg: "window 2 of 3 ready to look at" });
  assert.doesNotMatch(text(node), /step 3 of 8/);
  assert.match(text(node), /ready to look at · about 42 s a window, 42 s for the other 1/);
});

test("F6: the blend's steps", async () => {
  status = { ...status, approved: 2, pending: 3 };
  await refresh();
  await click(button(node, "Blend all"));
  api.emit("geiru_window_director.progress", { run: "take1", window: 0, of: 3, step: 2, steps: 4, elapsed: 75 });
  await settle();
  assert.match(text(node), /blend: step 2 of 4, 1 min 15 s/);
});

test("Reset asks first", async () => {
  dialogs.answer = false;
  await click(button(node, "Reset"));
  assert.equal(api.posted.filter(([p]) => p === "/geiru_window_director/reset").length, 0);
  dialogs.answer = true;
  await click(button(node, "Reset"));
  assert.equal(api.posted.filter(([p]) => p === "/geiru_window_director/reset").length, 1);
});

test("F1: Branch asks for a name, copies the take and carries on in the copy", async () => {
  status = { ...status, total: 0 };
  await refresh();
  assert.equal(button(node, "Branch").disabled, true);              // nothing saved yet
  status = { ...status, total: 3, approved: 2, pending: 3, thumbs: { 1: 5, 2: 6, 3: 7 } };
  api.routes["/geiru_window_director/branch"] = (body) =>
    [200, { ...status, run: "take1_b", msg: `copied from '${body.run}'` }];
  await refresh();
  assert.equal(button(node, "Branch").disabled, false);
  dialogs.text = null;                                  // Cancel
  await click(button(node, "Branch"));
  assert.deepEqual(dialogs.prompt.at(-1)[1], "take1_b");
  assert.equal(api.posted.filter(([p]) => p === "/geiru_window_director/branch").length, 0);
  dialogs.text = "take1_b";
  await click(button(node, "Branch"));
  assert.deepEqual(api.posted.at(-1), ["/geiru_window_director/branch", { run: "take1", to: "take1_b" }]);
  assert.equal(widget(node, "run_name").value, "take1_b");
  assert.match(text(node), /copied from 'take1'/);
});

test("F1: a Branch the server turns down says why and keeps the take", async () => {
  status = { ...status, approved: 1, pending: 2 };
  api.routes["/geiru_window_director/branch"] = () => [400, { error: "'take1_b' already exists - pick another name" }];
  await refresh();
  dialogs.text = "take1_b";
  await click(button(node, "Branch"));
  assert.equal(widget(node, "run_name").value, "take1");
  assert.match(text(node), /already exists/);
  assert.equal(app.queued, 0);
});

test("F1: the copy's suggested name counts up", async () => {
  status = { ...status, approved: 1, pending: 2 };
  widget(node, "run_name").value = "take1_b";
  await refresh();
  dialogs.text = null;
  await click(button(node, "Branch"));
  assert.equal(dialogs.prompt.at(-1)[1], "take1_b2");
  widget(node, "run_name").value = "take1_b2";
  await click(button(node, "Branch"));
  assert.equal(dialogs.prompt.at(-1)[1], "take1_b3");
});

test("B12: another prompt finishing, or another tab's Cancel, doesn't free the buttons", async () => {
  await click(button(node, "Run/Re-roll"));
  api.emit("execution_interrupted", { prompt_id: "another-tab" });
  api.emit("execution_success", { prompt_id: "someone-else" });
  await settle();
  assert.equal(busy(), true);
  await finish({ pending: 1 });
  assert.equal(busy(), false);
});
