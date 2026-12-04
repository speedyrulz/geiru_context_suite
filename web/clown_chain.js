// Clown Chain: a copy of the Chain node's buttons from NikoDemon80's ComfyUI-H3-Motion-Context, renamed.
// Original: https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context  (Copyright (C) 2026 NikoDemon80, GPL-3.0)
// Changes: node type H3ClownChain, routes /clown_chain/..., renamed CSS classes, widget and extension names,
// so it runs alongside Motion Context or Motion Context MultiRef without clashing. It drives the same
// H3 Motion Context Load / Save Latent nodes (both packs use those names), and Geiru Save / Load Latent.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { isRun, queueRun } from "./geiru_queue.js";

// Geiru Save / Load Latent, or the Motion Context ones: either works
const LOADS = ["MiniMaxH3MotionContextLoadLatent", "GeiruLoadLatent"];
const SAVES = ["MiniMaxH3MotionContextSaveLatent", "GeiruSaveLatent"];
const CHAIN = "H3ClownChain";
const MAX = 9999;
const CHAIN_TIP = "Approve on a loop. segments > 0 stops after that many clips; 0 runs until Stop.";

const CSS = `
.clownchain-chain{display:flex;flex-direction:column;gap:6px;color:#ddd;font:12px/1.3 sans-serif;width:100%;box-sizing:border-box;padding:2px 0 4px;}
.clownchain-chain-row{display:flex;gap:6px;}
.clownchain-chain-row button{flex:1;cursor:pointer;border:1px solid #555;background:#2a2a2a;color:#ddd;border-radius:4px;padding:6px 4px;font:12px sans-serif;}
.clownchain-chain-row button:hover{background:#3a3a3a;}
.clownchain-chain-row button:disabled{opacity:.45;cursor:default;}
.clownchain-chain-row button.on{border-color:#6f8bbd;background:#1f2a3a;color:#c5d4ee;}
.clownchain-chain-meta{opacity:.75;font-size:11px;min-height:14px;}
`;

let cssOnce = false;
function injectCss() {
  if (cssOnce) return;
  cssOnce = true;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.appendChild(s);
}

function swallow(el) {
  for (const type of ["pointerdown", "mousedown", "pointerup", "mouseup",
                      "click", "dblclick", "contextmenu"]) {
    el.addEventListener(type, (e) => e.stopPropagation());
  }
}

function graphNodes(graph) {
  return graph?._nodes || graph?.nodes || [];
}

function groupList(graph) {
  return graph?._groups || graph?.groups || [];
}

function groupMembers(group) {
  if (typeof group.recomputeInsideNodes === "function") {
    try { group.recomputeInsideNodes(); } catch (e) { /* older litegraph */ }
  }
  if (Array.isArray(group._nodes) && group._nodes.length) return group._nodes;
  if (Array.isArray(group.nodes) && group.nodes.length) return group.nodes;
  const kids = group._children || group.children;
  if (kids) return Array.from(kids);
  return [];
}

function inGroup(group, node) {
  const members = groupMembers(group);
  if (members.includes(node) || members.some((n) => n.id === node.id)) return true;
  const b = group._bounding || group.bounding;
  if (!b || b.length < 4 || !node.pos) return false;
  const x = node.pos[0] + (node.size?.[0] || 0) / 2;
  const y = node.pos[1] + (node.size?.[1] || 0) / 2;
  return x >= b[0] && x <= b[0] + b[2] && y >= b[1] && y <= b[1] + b[3];
}

function findPair(ctrl) {
  const graph = ctrl.graph || app.graph;
  const nodes = graphNodes(graph);
  const loads = nodes.filter((n) => LOADS.includes(n.comfyClass));
  const saves = nodes.filter((n) => SAVES.includes(n.comfyClass));
  for (const g of groupList(graph)) {
    if (!inGroup(g, ctrl)) continue;
    const members = groupMembers(g);
    const pool = members.length ? members : nodes.filter((n) => inGroup(g, n));
    const load = pool.find((n) => LOADS.includes(n.comfyClass));
    const save = pool.find((n) => SAVES.includes(n.comfyClass));
    if (load && save) return { load, save };
  }
  if (loads.length === 1 && saves.length === 1) return { load: loads[0], save: saves[0] };
  return null;
}

function clipWidget(node) {
  return node?.widgets?.find((w) => w.name === "clip_index");
}

function readClip(node) {
  return (clipWidget(node)?.value | 0) || 0;
}

function widgetValue(node, name) {
  return node?.widgets?.find((w) => w.name === name)?.value;
}

function loadPath(pair) {
  const p = widgetValue(pair.load, "latent_path");
  return (p == null || p === "") ? "h3_context" : p;
}

// POST to one of this pack's routes. Throws when the server couldn't be asked or turned the request down (say a
// reverse proxy changed the Host header), so a failed check is never mistaken for an answer.
async function post(path, body) {
  let r;
  try {
    r = await api.fetchApi(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (e) {
    throw new Error(e?.message || String(e));
  }
  let j = null;
  try { j = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) throw new Error(j?.error || `HTTP ${r.status} ${r.statusText || ""}`.trim());
  return j || {};
}

async function firstClipExists(pair) {
  return !!(await post("/clown_chain/slot_exists", { latent_path: loadPath(pair), clip_index: 1 })).exists;
}

// the Save node's filename_prefix: Clear latents only deletes that prefix's numbered slots
function savePrefix(pair) {
  const p = widgetValue(pair.save, "filename_prefix");
  return typeof p === "string" && p.trim() ? p.trim() : null;
}

async function clearLatents(pair, dryRun = false) {
  return post("/clown_chain/clear_latents",
              { latent_path: loadPath(pair), prefix: savePrefix(pair), dry_run: dryRun });
}

// a message under the indices until the next button press
function say(ctrl, msg) {
  if (!ctrl?._clownChain) return;
  ctrl._clownChain.note = msg || "";
  paint(ctrl);
}

function writeClip(node, value) {
  const w = clipWidget(node);
  if (!w) return false;
  const next = Math.max(0, Math.min(MAX, value | 0));
  w.value = next;
  return true;
}

function coerceSegments(node) {
  const w = node?.widgets?.find((x) => x.name === "segments");
  if (!w) return 0;
  const n = parseInt(w.value, 10);
  const v = Number.isFinite(n) && n >= 0 ? n : 0;
  w.value = v;
  return v;
}

function wireSegments(node) {
  const w = node?.widgets?.find((x) => x.name === "segments");
  if (!w || w._clownChainSeg) return;
  w._clownChainSeg = true;
  const prev = w.serializeValue?.bind(w);
  w.serializeValue = async function (n, i) {
    if (prev) {
      try { await prev(n, i); } catch (e) { /* keep coercing */ }
    }
    return coerceSegments(node);
  };
  const prevCb = w.callback;
  w.callback = function () {
    coerceSegments(node);
    return prevCb?.apply(this, arguments);
  };
  coerceSegments(node);
}

function readSegments(ctrl) {
  return coerceSegments(ctrl);
}

function paint(ctrl) {
  const meta = ctrl._clownChain?.meta;
  if (!meta) return;
  const pair = findPair(ctrl);
  if (!pair) {
    meta.textContent = "Load, Save, and Chain must share one canvas group.";
    return;
  }
  const a = readClip(pair.load);
  const b = readClip(pair.save);
  const left = ctrl._clownChain.remaining | 0;
  let text;
  if (ctrl._clownChain.chaining) {
    text = left
      ? `Chaining  Load ${a} / Save ${b}  ·  ${left} left`
      : `Chaining  Load ${a} / Save ${b}`;
  } else {
    text = `Load ${a} / Save ${b}`;
  }
  const note = ctrl._clownChain.note;
  meta.textContent = note ? `${text}  ·  ${note}` : text;
  // while a run is out, every button but Stop waits for it. Stop always gives them back.
  const busy = !!(ctrl._clownChain.chaining || ctrl._clownChain.awaiting);
  for (const b of ctrl._clownChain.buttons || []) b.disabled = busy;
  const chainBtn = ctrl._clownChain.chainBtn;
  if (chainBtn) {
    chainBtn.textContent = busy ? "Stop" : "Chain";
    chainBtn.title = busy
      ? "Stop chaining and free the buttons. A run already queued still finishes (ComfyUI's Cancel stops it)."
      : CHAIN_TIP;
    chainBtn.classList.toggle("on", busy);
  }
}

let live = null;

function stopChain(ctrl) {
  if (ctrl) {
    ctrl._clownChain.chaining = false;
    ctrl._clownChain.awaiting = false;
    ctrl._clownChain.remaining = 0;
    paint(ctrl);
  }
  if (live === ctrl) live = null;
}

function advance(ctrl) {
  const pair = findPair(ctrl);
  if (!pair) return false;
  const load = readClip(pair.load) + 1;
  let save = readClip(pair.save) + 1;
  if (save < 1) save = 1;
  writeClip(pair.load, Math.min(load, MAX));
  writeClip(pair.save, Math.min(save, MAX));
  app.graph?.setDirtyCanvas?.(true, true);
  paint(ctrl);
  return true;
}

function resetFirst(ctrl) {
  const pair = findPair(ctrl);
  if (!pair) return false;
  writeClip(pair.load, 0);
  writeClip(pair.save, 1);
  app.graph?.setDirtyCanvas?.(true, true);
  paint(ctrl);
  return true;
}

// true when the chain's first run was queued
async function startChain(ctrl) {
  const pair = findPair(ctrl);
  if (!pair) return false;
  const load = readClip(pair.load);
  const save = readClip(pair.save);
  const atFirst = load === 0 && save <= 1;
  if (atFirst) {
    let exists;
    try {
      exists = await firstClipExists(pair);
    } catch (e) {
      // couldn't ask: don't guess "not saved", or clip 1 would be made again over the saved one
      say(ctrl, `Couldn't check for a saved clip 1: ${e.message}`);
      return false;
    }
    if (!exists) return queueOnce(ctrl);
  }
  if (!advance(ctrl)) return false;
  return queueOnce(ctrl);
}

// queue one run. False (and the buttons given back) when ComfyUI turned it down.
async function queueOnce(ctrl) {
  const pair = findPair(ctrl);
  if (!pair) return false;
  const c = ctrl._clownChain;
  const run = (c.run = (c.run | 0) + 1);
  c.awaiting = true;
  c.promptId = undefined;                        // not known yet: its finishing is checked once it is
  live = ctrl;
  paint(ctrl);
  const { queued, promptId, ended } = await queueRun();
  if (c.run !== run || !c.awaiting) return queued;   // stopped meanwhile
  if (!queued) {
    stopChain(ctrl);
    say(ctrl, "ComfyUI didn't run it - check its error message.");
    return false;
  }
  c.promptId = promptId;
  if (ended !== undefined) onPromptDone(ended, { detail: { prompt_id: promptId } });   // a quick (cached) run
  return true;
}

// a run finished (ok) or failed / was cancelled. Only this node's own run counts.
function onPromptDone(ok, e) {
  const ctrl = live;
  const c = ctrl?._clownChain;
  if (!c?.awaiting || c.promptId === undefined || !isRun(e, c.promptId)) return;
  ctrl._clownChain.awaiting = false;
  if (!ok) {
    stopChain(ctrl);
    return;
  }
  if (!ctrl._clownChain.chaining) {
    live = null;
    paint(ctrl);
    return;
  }
  const left = ctrl._clownChain.remaining | 0;
  if (left > 0) {
    ctrl._clownChain.remaining = left - 1;
    if (ctrl._clownChain.remaining === 0) {
      ctrl._clownChain.chaining = false;
      live = null;
      paint(ctrl);
      return;
    }
  }
  if (!advance(ctrl)) {
    stopChain(ctrl);
    return;
  }
  queueOnce(ctrl);
}

api.addEventListener("execution_success", (e) => onPromptDone(true, e));
api.addEventListener("execution_error", (e) => onPromptDone(false, e));
api.addEventListener("execution_interrupted", (e) => onPromptDone(false, e));

app.registerExtension({
  name: "clown.context.suite.chain",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== CHAIN) return;
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      wireSegments(this);
      injectCss();
      const root = document.createElement("div");
      root.className = "clownchain-chain";
      const row = document.createElement("div");
      row.className = "clownchain-chain-row";
      const row2 = document.createElement("div");
      row2.className = "clownchain-chain-row";
      const row3 = document.createElement("div");
      row3.className = "clownchain-chain-row";
      const approve = document.createElement("button");
      approve.textContent = "Approve";
      approve.title = "Advance Load/Save, then run the next clip.";
      const reroll = document.createElement("button");
      reroll.textContent = "Run/Re-roll";
      reroll.title = "Queue at the current Load/Save indices. Use this instead of ComfyUI's Run button.";
      const chainBtn = document.createElement("button");
      chainBtn.textContent = "Chain";
      chainBtn.title = CHAIN_TIP;
      const resetBtn = document.createElement("button");
      resetBtn.textContent = "Reset";
      resetBtn.title = "Set Load 0 / Save 1. Does not queue or delete files.";
      const clearBtn = document.createElement("button");
      clearBtn.textContent = "Clear latents";
      clearBtn.title = "Delete the Save node's numbered chain slots (clip_00001.safetensors and so on), after asking. Other prefixes and custom filenames are left alone. Does not change indices or queue.";
      row.append(approve, reroll);
      row2.append(chainBtn, resetBtn);
      row3.append(clearBtn);
      const meta = document.createElement("div");
      meta.className = "clownchain-chain-meta";
      root.append(row, row2, row3, meta);
      swallow(root);
      this.addDOMWidget("clown_chain", "CLOWN_CHAIN", root, { serialize: false });
      this._clownChain = {
        chaining: false, awaiting: false, remaining: 0, note: "", meta, chainBtn,
        buttons: [approve, reroll, resetBtn, clearBtn],
      };
      approve.onclick = async (e) => {
        e.stopPropagation();
        this._clownChain.note = "";
        if (this._clownChain.awaiting) return;
        stopChain(this);
        if (!advance(this)) return;
        await queueOnce(this);
      };
      reroll.onclick = async (e) => {
        e.stopPropagation();
        this._clownChain.note = "";
        if (this._clownChain.awaiting) return;
        stopChain(this);
        await queueOnce(this);
      };
      chainBtn.onclick = async (e) => {
        e.stopPropagation();
        this._clownChain.note = "";
        if (this._clownChain.chaining || this._clownChain.awaiting) {
          const waiting = this._clownChain.awaiting;
          stopChain(this);
          if (waiting) say(this, "Stopped. The run already queued still finishes.");
          return;
        }
        if (!findPair(this)) {
          paint(this);
          return;
        }
        this._clownChain.chaining = true;
        this._clownChain.remaining = readSegments(this);
        paint(this);
        if (!await startChain(this)) stopChain(this);
      };
      resetBtn.onclick = (e) => {
        e.stopPropagation();
        this._clownChain.note = "";
        if (this._clownChain.awaiting) return;
        stopChain(this);
        resetFirst(this);
      };
      clearBtn.onclick = async (e) => {
        e.stopPropagation();
        this._clownChain.note = "";
        if (this._clownChain.awaiting || this._clownChain.chaining) return;
        const pair = findPair(this);
        if (!pair) {
          paint(this);
          return;
        }
        try {
          const found = await clearLatents(pair, true);
          const count = found.count | 0;
          if (!count) {
            say(this, "No numbered chain slots to remove.");
            return;
          }
          const prefix = savePrefix(pair);
          const where = `output/${found.folder ? found.folder + "/" : ""}`;
          const what = prefix ? `"${prefix.split(/[\\/]/).pop()}"` : "every";
          const list = (found.names || []).join("\n  ") + (count > (found.names || []).length ? "\n  ..." : "");
          if (!confirm(`Delete ${count} numbered ${what} clip${count === 1 ? "" : "s"} from ${where}?\n  ${list}\n\n` +
                       "This can't be undone.")) {
            say(this, "Nothing deleted.");
            return;
          }
          const n = (await clearLatents(pair)).removed | 0;
          say(this, `Removed ${n} numbered slot${n === 1 ? "" : "s"}. Custom names kept.`);
        } catch (err) {
          say(this, `Couldn't clear latents: ${err.message}`);
        }
      };
      paint(this);
      this.setSize?.([270, 168]);
      return r;
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      wireSegments(this);
      coerceSegments(this);
      return r;
    };
  },
});
