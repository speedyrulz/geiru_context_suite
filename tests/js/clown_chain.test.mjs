// Clown Chain's buttons (web/clown_chain.js) against a fake ComfyUI frontend.
import { test, beforeEach } from "node:test";
import assert from "node:assert/strict";
import { api, app, button, click, loadWeb, settle, text, widget } from "./fake_comfy.mjs";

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
  api.routes["/clown_chain/clear_latents"] = () => [200, { removed: 2 }];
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
