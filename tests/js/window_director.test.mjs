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

// ---------------------------------------------------------------- F2: earlier versions of a window

const VERS = {
  2: [{ v: 2, saved: 1700000300, why: "re-roll", reroll: 1, keeps_later: false },
      { v: 1, saved: 1700000200, why: "re-roll", reroll: 0, keeps_later: true }],
  3: [{ v: 1, saved: 1700000100, why: "rewind", reroll: 0, keeps_later: false }],
};
const versions = () => node._gwd.vers.children.filter((c) => c.className.startsWith("gwd-ver"));

async function select(i) {
  node._gwd.strip.children[i - 1].onclick({ stopPropagation() {} });
  await settle();
}

test("F2: the selected window's earlier versions show under the strip, newest first", async () => {
  status = { ...status, approved: 2, pending: 3, thumbs: { 1: 5, 2: 6, 3: 7 }, versions: VERS };
  await refresh();
  assert.equal(versions().length, 0);                     // window 1 is selected: it has none
  assert.match(text(node), /Earlier versions of windows 2, 3: click it in the strip/);
  assert.match(node._gwd.strip.children[1].title, /2 earlier versions/);
  await select(2);
  assert.deepEqual(versions().map((b) => b.textContent), ["v2", "v1"]);
  assert.match(versions()[0].style.backgroundImage, /t=2&kind=png&v=1700000300&ver=2/);
  assert.match(versions()[0].title, /version 2: set aside by a re-roll at \d\d:\d\d \(re-roll 1\) · hover to play it, click to put it back/);
  versions()[1].onmouseenter({ clientX: 0, clientY: 0 });
  const pop = document.body.children.at(-1);
  assert.match(pop.children[0].src, /t=2&kind=webp&v=1700000200&ver=1/);
  assert.match(pop.children[1].textContent, /earlier version 1/);
});

test("F2: clicking a version asks first, says what happens to the later windows, then puts it back", async () => {
  status = { ...status, approved: 2, pending: 3, thumbs: { 1: 5, 2: 6, 3: 7 }, versions: VERS };
  api.routes["/geiru_window_director/restore"] = (body) =>
    [200, { ...status, approved: 1, pending: 2, versions: {}, msg: `window ${body.t}: version ${body.v} put back` }];
  await refresh();
  await select(2);
  dialogs.answer = false;
  await click(versions()[0]);
  assert.match(dialogs.confirm.at(-1), /Put back version 2 of window 2\? .* can be undone\. Window 3 was made on the window there now, so it is dropped\./);
  assert.equal(api.posted.filter(([p]) => p === "/geiru_window_director/restore").length, 0);
  await click(versions()[1]);
  assert.match(dialogs.confirm.at(-1), /Window 3 is kept: this version hands it the same frames\./);
  dialogs.answer = true;
  await click(versions()[0]);
  assert.deepEqual(api.posted.at(-1), ["/geiru_window_director/restore", { run: "take1", t: 2, v: 2 }]);
  assert.match(text(node), /window 2: version 2 put back/);
  assert.equal(versions().length, 0);
  assert.equal(app.queued, 0);                            // nothing is rendered
});

test("F2: a blended take says Blend all is needed again; the server's no is shown", async () => {
  status = { ...status, approved: 3, pending: 0, blended: true, thumbs: { 1: 5, 2: 6, 3: 7 }, versions: VERS };
  api.routes["/geiru_window_director/restore"] = () => [400, { error: "window 3 has no earlier version 1" }];
  await refresh();
  await select(3);
  await click(versions()[0]);
  assert.match(dialogs.confirm.at(-1), /Blend all needs pressing again afterwards/);
  assert.doesNotMatch(dialogs.confirm.at(-1), /Windows 4/);          // the last window: none after it
  assert.match(text(node), /no earlier version 1/);
});

test("F2: no putting a version back while a window is rendering", async () => {
  status = { ...status, approved: 2, pending: 3, thumbs: { 1: 5, 2: 6, 3: 7 }, versions: VERS };
  api.routes["/geiru_window_director/restore"] = () => [200, status];
  await refresh();
  await select(2);
  await click(button(node, "Run/Re-roll"));
  assert.ok(versions().every((b) => b.className.includes("off")));
  const asked = dialogs.confirm.length;
  await click(versions()[0]);
  assert.equal(dialogs.confirm.length, asked);
  assert.equal(api.posted.filter(([p]) => p === "/geiru_window_director/restore").length, 0);
});

test("F1: a Branch the server turns down on a blended take still says why", async () => {
  status = { ...status, approved: 3, pending: 0, blended: true };
  api.routes["/geiru_window_director/branch"] = () => [400, { error: "'take1_b' already exists - pick another name" }];
  await refresh();
  dialogs.text = "take1_b";
  await click(button(node, "Branch"));
  assert.match(text(node), /All 3 windows blended\. · 'take1_b' already exists/);
});

// ---------------------------------------------------------------- F4: the take manager

const NOW = Math.floor(Date.now() / 1000);
let TAKES;
const rows = () => node._gwd.list.children.filter((c) => c.className.startsWith("gwd-take"));
const row = (run) => rows().find((r) => r.children[0].textContent === run);

function takesRoutes() {
  TAKES = [
    { run: "take1_b", total: 3, made: 3, approved: 3, blended: true, branched_from: "take1",
      changed: NOW - 30, size: 300e6, frees: 120e6 },
    { run: "take1", total: 3, made: 2, approved: 1, blended: false, branched_from: null,
      changed: NOW - 7200, size: 250e6, frees: 70e6 },
    { run: "old", total: 0, made: 0, approved: 0, blended: false, branched_from: null,
      changed: NOW - 3 * 86400, size: 0, frees: 0 },
  ];
  api.routes["/geiru_window_director/takes"] = () => [200, { takes: TAKES, size: 3.7e9 }];
  api.routes["/geiru_window_director/delete"] = (body) => {
    const gone = TAKES.find((t) => t.run === body.run);
    TAKES = TAKES.filter((t) => t !== gone);
    return [200, { takes: TAKES, size: 1e9, deleted: body.run, freed: gone.frees }];
  };
}

test("F4: Takes lists every take with how far it got, its size and its last change", async () => {
  takesRoutes();
  assert.equal(rows().length, 0);
  await click(button(node, "Takes"));
  assert.ok(button(node, "Takes").classList.contains("on"));
  assert.match(text(node), /3 takes, 3\.7 GB on disk/);
  assert.deepEqual(rows().map((r) => r.children[1].textContent), [
    "3 windows, blended · 300 MB · just now",
    "2 of 3 windows · 250 MB · 2 h ago",
    "nothing made · 0 B · 3 days ago",
  ]);
  assert.ok(row("take1").className.includes("cur"));                  // this node's take
  assert.match(row("take1_b").children[1].title, /frees 120 MB: the rest is shared with a branch · branched from 'take1'/);
  await click(button(node, "Takes"));                                  // closes it
  assert.equal(rows().length, 0);
  assert.doesNotMatch(text(node), /takes, /);
});

test("F4: clicking a take switches the node to it", async () => {
  takesRoutes();
  await click(button(node, "Takes"));
  row("take1_b").children[0].onclick({ stopPropagation() {} });
  await settle();
  assert.equal(widget(node, "run_name").value, "take1_b");
  assert.ok(row("take1_b").className.includes("cur") && !row("take1").className.includes("cur"));
  assert.equal(app.queued, 0);
});

test("F4: Delete asks first, says what it frees, and the list follows", async () => {
  takesRoutes();
  await click(button(node, "Takes"));
  const del = (run) => row(run).children[2];
  dialogs.answer = false;
  await click(del("take1_b"));
  assert.match(dialogs.confirm.at(-1), /Delete take 'take1_b' and its 3 windows for good\? It frees about 120 MB \(the rest is shared with a branch, which keeps it\)\./);
  assert.equal(api.posted.filter(([p]) => p === "/geiru_window_director/delete").length, 0);
  dialogs.answer = true;
  await click(del("old"));
  assert.match(dialogs.confirm.at(-1), /Delete take 'old' and it for good\? It frees about 0 B\./);
  assert.deepEqual(api.posted.at(-1), ["/geiru_window_director/delete", { run: "old" }]);
  assert.deepEqual(rows().map((r) => r.children[0].textContent), ["take1_b", "take1"]);
  assert.match(text(node), /2 takes, 1\.0 GB on disk · 'old' deleted, 0 B freed/);
});

test("F4: deleting this node's own take empties its strip; not while it renders", async () => {
  takesRoutes();
  status = { ...status, approved: 1, pending: 2, thumbs: { 1: 5, 2: 6 } };
  await refresh();
  await click(button(node, "Takes"));
  await click(button(node, "Run/Re-roll"));
  assert.equal(row("take1").children[2].disabled, true);
  assert.equal(row("take1_b").children[2].disabled, false);
  row("take1_b").children[0].onclick({ stopPropagation() {} });       // no switching takes mid-render
  await settle();
  assert.equal(widget(node, "run_name").value, "take1");
  await finish({ pending: 2 });
  status = { ...status, total: 0, approved: 0, pending: 0, thumbs: {} };      // the server, once it's gone
  await click(row("take1").children[2]);
  assert.deepEqual(api.posted.filter(([p]) => p === "/geiru_window_director/delete"),
                   [["/geiru_window_director/delete", { run: "take1" }]]);
  assert.match(text(node), /Run once to see the windows/);
});

test("F4: a delete the server turns down says why", async () => {
  takesRoutes();
  api.routes["/geiru_window_director/delete"] = () => [400, { error: "there's no take 'old'" }];
  await click(button(node, "Takes"));
  await click(row("old").children[2]);
  assert.match(text(node), /3 takes, 3\.7 GB on disk · there's no take 'old'/);
  assert.equal(rows().length, 3);
});

test("F4: an open take list follows a Branch and a finished run", async () => {
  takesRoutes();
  status = { ...status, approved: 1, pending: 2 };
  await refresh();
  await click(button(node, "Takes"));
  const lists = () => api.posted.filter(([p]) => p === "/geiru_window_director/takes").length;
  const before = lists();
  api.routes["/geiru_window_director/branch"] = () => [200, { ...status, run: "take1_c", msg: "copied" }];
  TAKES.push({ run: "take1_c", total: 3, made: 2, approved: 1, blended: false, branched_from: "take1",
               changed: NOW, size: 250e6, frees: 0 });
  dialogs.text = "take1_c";
  await click(button(node, "Branch"));
  assert.equal(lists(), before + 1);
  assert.ok(row("take1_c").className.includes("cur"));
  await click(button(node, "Run/Re-roll"));
  await finish({ pending: 2 });
  assert.equal(lists(), before + 2);
  await click(button(node, "Takes"));                                  // closed: nothing fetched
  await click(button(node, "Run/Re-roll"));
  await finish({ pending: 2 });
  assert.equal(lists(), before + 2);
});
