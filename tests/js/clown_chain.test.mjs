// Clown Chain's buttons (web/clown_chain.js) against a fake ComfyUI frontend.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { api, app, button, click, dialogs, loadWeb, settle, text, widget } from "./fake_comfy.mjs";

await loadWeb("clown_chain.js");

let chain, load, save;

beforeEach(async () => {
  api.reset();
  app.graph._nodes.length = 0;
  app.queued = 0;
  load = await app.addNode("GeiruLoadLatent", { latent_path: "h3_context", clip_index: 0 });
  save = await app.addNode("GeiruSaveLatent", { filename_prefix: "h3_context/clip", clip_index: 1 });
  chain = await app.addNode("H3ClownChain", { segments: 0 });
  api.routes["/clown_chain/slot_exists"] = () => [200, { exists: false }];
  api.routes["/clown_chain/clear_latents"] = (b) => [200, b.dry_run
    ? { count: 2, folder: "h3_context", names: ["clip_00001.safetensors", "clip_00002.safetensors"] }
    : { removed: 2 }];
  dialogs.confirm.length = 0;
  dialogs.answer = true;
});

function indices() {
  return [widget(load, "clip_index").value, widget(save, "clip_index").value];
}

test("Chain at Load 0 / Save 1 with no clip 1 saved makes clip 1 first", async () => {
  await click(button(chain, "Chain"));
  assert.equal(app.queued, 1);
  assert.deepEqual(indices(), [0, 1]);
});

test("Chain at Load 0 / Save 1 with clip 1 saved moves on to clip 2", async () => {
  api.routes["/clown_chain/slot_exists"] = () => [200, { exists: true }];
  await click(button(chain, "Chain"));
  assert.equal(app.queued, 1);
  assert.deepEqual(indices(), [1, 2]);
});

test("B1: a failed check never makes clip 1 again over the saved one", async () => {
  api.routes["/clown_chain/slot_exists"] = () => [403, { error: "Origin does not match Host." }];
  await click(button(chain, "Chain"));
  assert.equal(app.queued, 0);
  assert.deepEqual(indices(), [0, 1]);
  assert.match(text(chain), /Couldn't check for a saved clip 1: Origin does not match Host\./);
  assert.ok(button(chain, "Chain"), "the chain stopped");
});

test("B1: Clear latents shows the server's error instead of 'nothing to remove'", async () => {
  api.routes["/clown_chain/clear_latents"] = () => [403, { error: "Origin does not match Host." }];
  await click(button(chain, "Clear latents"));
  assert.match(text(chain), /Couldn't clear latents: Origin does not match Host\./);
  assert.doesNotMatch(text(chain), /No numbered chain slots/);
});

test("Clear latents reports how many it removed", async () => {
  await click(button(chain, "Clear latents"));
  assert.match(text(chain), /Removed 2 numbered slots/);
});

test("Approve advances Load / Save and queues once", async () => {
  widget(load, "clip_index").value = 2;
  widget(save, "clip_index").value = 3;
  await click(button(chain, "Approve"));
  assert.deepEqual(indices(), [3, 4]);
  assert.equal(app.queued, 1);
  await settle();
});

// ---------------------------------------------------------------- B2: runs ComfyUI turns down, Stop

function busy() {
  return button(chain, "Approve").disabled;
}

test("B2: a run ComfyUI turns down gives the buttons back", async () => {
  api.rejectNext = 1;
  await click(button(chain, "Run/Re-roll"));
  assert.equal(app.queued, 1);
  assert.equal(busy(), false);
  assert.match(text(chain), /ComfyUI didn't run it/);
  await click(button(chain, "Run/Re-roll"));                  // and they work again
  assert.equal(app.queued, 2);
  assert.equal(busy(), true);
});

test("B2: a chain whose next run is turned down stops", async () => {
  api.routes["/clown_chain/slot_exists"] = () => [200, { exists: true }];
  await click(button(chain, "Chain"));
  assert.deepEqual(indices(), [1, 2]);
  api.rejectNext = 1;
  api.emit("execution_success", { prompt_id: api.prompts.at(-1) });
  await settle();
  assert.deepEqual(indices(), [2, 3]);
  assert.equal(app.queued, 2);
  assert.equal(busy(), false);
  assert.ok(button(chain, "Chain"));
});

test("B2: while a run is out, Stop gives the buttons back", async () => {
  await click(button(chain, "Run/Re-roll"));
  assert.equal(busy(), true);
  await click(button(chain, "Stop"));
  assert.equal(busy(), false);
  assert.match(text(chain), /Stopped/);
  api.emit("execution_success", { prompt_id: api.prompts.at(-1) });   // the old run finishing changes nothing
  await settle();
  assert.equal(app.queued, 1);
  assert.deepEqual(indices(), [0, 1]);
});

test("Chain with segments = 2 makes two clips and stops", async () => {
  widget(chain, "segments").value = 2;
  api.routes["/clown_chain/slot_exists"] = () => [200, { exists: true }];
  await click(button(chain, "Chain"));
  assert.deepEqual(indices(), [1, 2]);
  api.emit("execution_success", { prompt_id: api.prompts.at(-1) });
  await settle();
  assert.deepEqual(indices(), [2, 3]);
  api.emit("execution_success", { prompt_id: api.prompts.at(-1) });
  await settle();
  assert.equal(app.queued, 2);
  assert.equal(busy(), false);
});

test("A failed run stops the chain", async () => {
  api.routes["/clown_chain/slot_exists"] = () => [200, { exists: true }];
  await click(button(chain, "Chain"));
  api.emit("execution_error", { prompt_id: api.prompts.at(-1) });
  await settle();
  assert.equal(app.queued, 1);
  assert.equal(busy(), false);
});

// ---------------------------------------------------------------- B4: Clear latents asks, and only the Save prefix

function clears() {
  return api.posted.filter(([p]) => p === "/clown_chain/clear_latents").map(([, b]) => b);
}

test("B4: Clear latents asks first, with the count, and sends the Save node's prefix", async () => {
  await click(button(chain, "Clear latents"));
  assert.equal(dialogs.confirm.length, 1);
  assert.match(dialogs.confirm[0], /Delete 2 numbered "clip" clips from output\/h3_context\//);
  assert.match(dialogs.confirm[0], /clip_00002\.safetensors/);
  assert.deepEqual(clears(), [
    { latent_path: "h3_context", prefix: "h3_context/clip", dry_run: true },
    { latent_path: "h3_context", prefix: "h3_context/clip", dry_run: false },
  ]);
  assert.match(text(chain), /Removed 2/);
});

test("B4: saying no deletes nothing", async () => {
  dialogs.answer = false;
  await click(button(chain, "Clear latents"));
  assert.equal(clears().filter((b) => !b.dry_run).length, 0);
  assert.match(text(chain), /Nothing deleted/);
});

test("B4: nothing to delete: no question", async () => {
  api.routes["/clown_chain/clear_latents"] = () => [200, { count: 0, folder: "h3_context", names: [] }];
  await click(button(chain, "Clear latents"));
  assert.equal(dialogs.confirm.length, 0);
  assert.match(text(chain), /No numbered chain slots/);
});

// ---------------------------------------------------------------- B12: only its own run

test("B12: another prompt finishing, or another tab's Cancel, doesn't move the chain", async () => {
  api.routes["/clown_chain/slot_exists"] = () => [200, { exists: true }];
  await click(button(chain, "Chain"));
  const mine = api.prompts.at(-1);
  api.emit("execution_success", { prompt_id: "someone-else" });
  api.emit("execution_interrupted", { prompt_id: "another-tab" });
  await settle();
  assert.deepEqual(indices(), [1, 2]);
  assert.equal(app.queued, 1);
  assert.equal(busy(), true);
  api.emit("execution_success", { prompt_id: mine });
  await settle();
  assert.deepEqual(indices(), [2, 3]);
  assert.equal(app.queued, 2);
});

test("B12: a cached run that finishes before its id comes back still moves the chain on", async () => {
  api.routes["/clown_chain/slot_exists"] = () => [200, { exists: true }];
  widget(chain, "segments").value = 2;
  const queue = app.queuePrompt;
  app.queuePrompt = async function () {
    const res = await api.queuePrompt(0, {});
    api.emit("execution_success", { prompt_id: res.prompt_id });
    return true;
  };
  try {
    await click(button(chain, "Chain"));
    await settle();
  } finally {
    app.queuePrompt = queue;
  }
  assert.equal(api.prompts.length, 2);
  assert.deepEqual(indices(), [2, 3]);
  assert.equal(busy(), false);
});
