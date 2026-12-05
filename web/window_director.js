// Geiru Window Director: buttons and a window strip, in the style of Geiru Chain
// (whose buttons come from NikoDemon80's ComfyUI-H3-Motion-Context Chain node, GPL-3.0).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { isRun, queueRun } from "./geiru_queue.js";

const NODE = "GeiruWindowDirector";
const EVENT = "geiru_window_director.status";
const PROGRESS = "geiru_window_director.progress";   // each sampler step of a press
const DIRECT_TIP = "Approve on a loop until every window is made, or until Stop.";
const DIRECT_BLEND_TIP = "Approve on a loop until every window is made, then Blend all (blend_when_done), or until Stop.";

const CSS = `
.gwd{display:flex;flex-direction:column;gap:6px;color:#ddd;font:12px/1.3 sans-serif;width:100%;box-sizing:border-box;padding:2px 0 4px;}
.gwd>*{flex-shrink:0;}
.gwd-row{display:flex;gap:6px;}
.gwd-row button{flex:1;cursor:pointer;border:1px solid #555;background:#2a2a2a;color:#ddd;border-radius:4px;padding:6px 4px;font:12px sans-serif;}
.gwd-row button:hover{background:#3a3a3a;}
.gwd-row button:disabled{opacity:.4;cursor:default;background:#2a2a2a;}
.gwd-row button.on{border-color:#6f8bbd;background:#1f2a3a;color:#c5d4ee;}
.gwd-meta{opacity:.85;font-size:11px;min-height:14px;}
.gwd-strip{display:flex;flex-wrap:wrap;gap:3px;}
.gwd-sq{min-width:22px;flex:1 0 22px;max-width:40px;height:18px;border-radius:3px;font-size:10px;text-align:center;line-height:18px;cursor:pointer;background:#3a2430;color:#b08898;box-sizing:border-box;}
.gwd-sq.ok{background:#66bb6a;color:#111;}
.gwd-sq.cur{background:#ffca28;color:#111;}
.gwd-sq.run{background:#5c8dd6;color:#fff;animation:gwdpulse 1.2s ease-in-out infinite;}
@keyframes gwdpulse{0%,100%{opacity:1}50%{opacity:.45}}
.gwd-sq.sel{outline:2px solid #fff;outline-offset:1px;}
.gwd-sq.sz{flex:0 0 auto;min-width:0;max-width:none;border:2px solid transparent;}
.gwd-sq.th{height:34px;max-width:56px;flex-basis:40px;text-align:left;padding:1px 3px;background-size:cover;background-position:center;color:#fff;text-shadow:0 0 3px #000,0 0 2px #000;border:2px solid #3a2430;}
.gwd-sq.th,.gwd-sq.th.sz{line-height:normal !important;}
.gwd-sq.th.sz{max-width:none;flex-basis:auto;}
.gwd-sq.th.ok{border-color:#66bb6a;}
.gwd-sq.th.cur{border-color:#ffca28;}
.gwd-sq.th.run{border-color:#5c8dd6;}
.gwd-vers{display:flex;flex-wrap:wrap;align-items:center;gap:3px;font-size:11px;opacity:.9;}
.gwd-vers:empty{display:none;}
.gwd-ver{height:30px;min-width:30px;border-radius:3px;border:2px solid #555;background:#2a2a2a center/cover;cursor:pointer;box-sizing:border-box;font-size:10px;color:#fff;text-shadow:0 0 3px #000,0 0 2px #000;padding:1px 3px;}
.gwd-ver:hover{border-color:#ddd;}
.gwd-ver.off{opacity:.4;cursor:default;}
.gwd-takes{display:flex;flex-direction:column;gap:2px;border:1px solid #555;border-radius:4px;padding:4px;background:#1e1e1e;font-size:11px;}
.gwd-takes:empty{display:none;}
.gwd-take{display:flex;align-items:center;gap:6px;padding:1px 2px;border-radius:3px;}
.gwd-take.cur{background:#2c3442;}
.gwd-take .n{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer;}
.gwd-take .n:hover{text-decoration:underline;}
.gwd-take .d{opacity:.75;white-space:nowrap;}
.gwd-take button{cursor:pointer;border:1px solid #555;background:#2a2a2a;color:#ddd;border-radius:3px;padding:1px 6px;font:11px sans-serif;}
.gwd-take button:disabled{opacity:.4;cursor:default;}
.gwd-pop{position:fixed;z-index:10000;pointer-events:none;border:2px solid #555;border-radius:4px;background:#111;box-shadow:0 4px 14px rgba(0,0,0,.6);}
.gwd-pop img{display:block;width:256px;height:auto;}
.gwd-pop div{font:11px sans-serif;color:#ddd;padding:2px 4px;}
`;
const TITLE_PINK = "#c2407a";
const BODY_PINK = "#6e2347";

let cssOnce = false;
function injectCss() {
  if (cssOnce) return;
  cssOnce = true;
  const s = document.createElement("style");
  s.textContent = CSS;
  document.head.appendChild(s);
}

function swallow(el) {
  for (const t of ["pointerdown", "mousedown", "pointerup", "mouseup", "click", "dblclick", "contextmenu"]) {
    el.addEventListener(t, (e) => e.stopPropagation());
  }
}

const W = (node, name) => node.widgets?.find((w) => w.name === name);
const blendWhenDone = (node) => W(node, "blend_when_done")?.value === true;
const runName = (node) => String(W(node, "run_name")?.value ?? "take1");
const safe = (n) => (String(n).trim().replace(/[^A-Za-z0-9\-_.]/g, "_").replace(/^[._]+|[._]+$/g, "") || "run");

function hideWidget(w) {
  if (!w) return;
  w.hidden = true;
  w.computeSize = () => [0, -4];
  w.type = "hidden";
}

let live = null;      // the Director node whose render is running

// ask for a line of text: ComfyUI's own dialog where the frontend has one (the desktop app has no window.prompt)
async function ask(message, value) {
  const dlg = app.extensionManager?.dialog;
  if (typeof dlg?.prompt === "function") {
    try { return await dlg.prompt({ title: "Geiru Window Director", message, defaultValue: value }); } catch (e) { /* below */ }
  }
  return typeof window.prompt === "function" ? window.prompt(message, value) : null;
}

// a name for a copy of take `name`: take1 -> take1_b -> take1_b2 -> take1_b3 ...
function copyName(name) {
  const m = /^(.*)_b(\d*)$/.exec(name);
  return m ? `${m[1]}_b${(parseInt(m[2] || "1", 10) || 1) + 1}` : `${name}_b`;
}

async function branch(node) {
  const g = node._gwd;
  if (g.awaiting) return;
  const from = runName(node);
  const to = await ask(`Copy take '${from}' to a new run name, and carry on in the copy:`, copyName(safe(from)));
  if (to == null || !String(to).trim()) return;
  let msg;
  try {
    const r = await api.fetchApi("/geiru_window_director/branch", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run: from, to }),
    });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.run) {
      g.directing = false;
      const w = W(node, "run_name");
      if (w) w.value = j.run;
      g.status = j;
      node.setDirtyCanvas?.(true, true);
      paint(node);
      takesChanged(node);
      return;
    }
    msg = j.error || `couldn't copy it (${r.status})`;
  } catch (err) {
    msg = "couldn't copy it - is ComfyUI running?";
  }
  g.status = { ...(g.status || {}), msg, error: true };     // shown even on a blended take
  paint(node);
}

// little previews: each made window's square shows its first frame, and hovering plays the window
const thumbURL = (node, i, kind, v, ver) =>
  api.apiURL(`/geiru_window_director/thumb?run=${encodeURIComponent(runName(node))}&t=${i}&kind=${kind}&v=${v}`
             + (ver ? `&ver=${ver}` : ""));
let pop = null;
function hidePop() { if (pop) { pop.remove(); pop = null; } }
function showPop(node, i, v, e, ver) {
  hidePop();
  pop = document.createElement("div");
  pop.className = "gwd-pop";
  const img = document.createElement("img");
  img.src = thumbURL(node, i, "webp", v, ver);
  const cap = document.createElement("div");
  cap.textContent = ver ? `window ${i}, earlier version ${ver} (rough preview)` : `window ${i} (rough preview)`;
  pop.append(img, cap);
  document.body.appendChild(pop);
  movePop(e);
}
function movePop(e) {
  if (!pop) return;
  const w = 262, h = pop.offsetHeight || 220;
  let x = e.clientX + 16, y = e.clientY + 16;
  if (x + w > window.innerWidth) x = e.clientX - w - 16;
  if (y + h > window.innerHeight) y = Math.max(4, e.clientY - h - 16);
  pop.style.left = `${x}px`;
  pop.style.top = `${y}px`;
}

// a duration for the strip: 41 s, 3 min 20 s, 1 h 05 min
function secs(s) {
  s = Math.max(0, Math.round(s));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
  return `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")} min`;
}

// the line under the buttons: where the take is, what's rendering (window and step), about how long the rest takes
function statusLine(node) {
  const g = node._gwd;
  const s = g.status || {};
  const total = s.total | 0, approved = s.approved | 0, pending = s.pending | 0;
  const made = Math.max(approved, pending);
  let txt;
  if (!total) txt = "Nothing made yet.";
  else if (s.blended) txt = s.joined ? `All ${total} windows joined.` : `All ${total} windows blended.`;
  else txt = `Window ${pending || Math.min(approved + 1, total)} of ${total} · ` +
             (approved ? `windows 1–${approved} approved` : "none approved yet");
  if (g.directing === "blend") txt += ` · ${W(node, "bypass_blend")?.value ? "Joining" : "Blending"}`;
  else if (g.directing) txt += blendWhenDone(node) ? " · Directing, then Blend all" : " · Directing";
  const p = g.awaiting ? g.progress : null;
  if (p && p.steps) {
    txt += ` · ${p.window ? `window ${p.window}` : "blend"}: step ${p.step} of ${p.steps}, ${secs(p.elapsed || 0)}`;
  } else if (s.msg && (!s.blended || s.error)) {
    txt += ` · ${s.msg}`;
  }
  const left = total - made;
  if (s.per_window > 0 && left > 0 && !s.blended) {
    txt += ` · about ${secs(s.per_window)} a window, ${secs(s.per_window * left)} for the other ${left}`;
  }
  return txt;
}

// earlier versions of a window: put one back (the window there now becomes an earlier version, so it can be undone)
function clock(t) {
  if (!t) return "";
  const d = new Date(t * 1000);
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}
function versionTip(t, ver) {
  const why = ver.why ? ` by a ${ver.why}` : "";
  return `window ${t}, version ${ver.v}: set aside${why}${ver.saved ? ` at ${clock(ver.saved)}` : ""}`
         + (ver.reroll != null ? ` (re-roll ${ver.reroll})` : "") + " · hover to play it, click to put it back";
}
async function restore(node, t, ver) {
  const g = node._gwd;
  if (g.awaiting) return;
  const s = g.status || {};
  const made = Math.max(s.approved | 0, s.pending | 0);
  let q = `Put back version ${ver.v} of window ${t}? The window there now is kept as an earlier version, so this can be undone.`;
  if (made > t) {
    const one = made === t + 1;
    const them = one ? `Window ${made}` : `Windows ${t + 1}–${made}`;
    q += ver.keeps_later ? ` ${them} ${one ? "is" : "are"} kept: this version hands ${one ? "it" : "them"} the same frames.`
                         : ` ${them} ${one ? "was" : "were"} made on the window there now, so ${one ? "it is" : "they are"} dropped.`;
  }
  if (s.blended) q += " Blend all needs pressing again afterwards.";
  if (!confirm(q)) return;
  let msg;
  try {
    const r = await api.fetchApi("/geiru_window_director/restore", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run: runName(node), t, v: ver.v }),
    });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.run) { g.directing = false; g.status = j; paint(node); return; }
    msg = j.error || `couldn't put it back (${r.status})`;
  } catch (err) {
    msg = "couldn't put it back - is ComfyUI running?";
  }
  g.status = { ...(g.status || {}), msg, error: true };     // shown even on a blended take
  paint(node);
}

// the open take list, again: after a branch, a reset or a run, sizes and takes change
function takesChanged(node) {
  if (node._gwd?.takesOpen) loadTakes(node);
}

// the take manager: every take in the output folder, its size on disk and last change; open one, delete old ones
function bytes(n) {
  n = Math.max(0, n || 0);
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${Math.round(n / 1e6)} MB`;
  if (n >= 1e3) return `${Math.round(n / 1e3)} KB`;
  return `${n} B`;
}
function ago(t) {
  const s = Math.max(0, Date.now() / 1000 - (t || 0));
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  const d = Math.floor(s / 86400);
  return `${d} day${d > 1 ? "s" : ""} ago`;
}
function takeState(t) {
  if (!t.total) return "nothing made";
  if (t.blended) return `${t.total} windows, blended`;
  return `${t.made} of ${t.total} windows`;
}

async function loadTakes(node) {
  const g = node._gwd;
  try {
    const r = await api.fetchApi("/geiru_window_director/takes");
    g.takes = r.ok ? await r.json() : { error: `couldn't list the takes (${r.status})` };
  } catch (err) {
    g.takes = { error: "couldn't list the takes - is ComfyUI running?" };
  }
  paintTakes(node);
}

function openTake(node, run) {
  const g = node._gwd;
  if (g.awaiting) return;
  const w = W(node, "run_name");
  if (w) w.value = run;
  g.directing = false;
  node.setDirtyCanvas?.(true, true);
  refresh(node);
}

async function deleteTake(node, t) {
  const g = node._gwd;
  const mine = t.run === safe(runName(node));
  if (mine && g.awaiting) return;
  const shared = t.frees < t.size ? " (the rest is shared with a branch, which keeps it)" : "";
  const what = t.total ? `its ${t.made} window${t.made === 1 ? "" : "s"}` : "it";
  if (!confirm(`Delete take '${t.run}' and ${what} for good? It frees about ${bytes(t.frees)}${shared}.`)) return;
  try {
    const r = await api.fetchApi("/geiru_window_director/delete", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run: t.run }),
    });
    const j = await r.json().catch(() => ({}));
    if (r.ok && j.takes) g.takes = { ...j, note: `'${t.run}' deleted, ${bytes(j.freed)} freed` };
    else g.takes = { ...(g.takes || {}), note: j.error || `couldn't delete it (${r.status})` };
  } catch (err) {
    g.takes = { ...(g.takes || {}), note: "couldn't delete it - is ComfyUI running?" };
  }
  if (mine) refresh(node);         // this node's take is gone: its strip empties
  else paintTakes(node);
}

function paintTakes(node) {
  const g = node._gwd;
  g.takesB.classList.toggle("on", !!g.takesOpen);
  g.list.innerHTML = "";
  if (!g.takesOpen) return;
  const L = g.takes;
  const head = document.createElement("div");
  if (!L) head.textContent = "Looking for takes…";
  else if (L.error) head.textContent = L.error;
  else {
    const n = (L.takes || []).length;
    head.textContent = (n ? `${n} take${n > 1 ? "s" : ""}, ${bytes(L.size)} on disk` : "No takes saved yet.")
                       + (L.note ? ` · ${L.note}` : "");
  }
  g.list.appendChild(head);
  const cur = safe(runName(node));
  const busy = !!g.awaiting;
  for (const t of L?.takes || []) {
    const row = document.createElement("div");
    row.className = "gwd-take" + (t.run === cur ? " cur" : "");
    const name = document.createElement("span");
    name.className = "n";
    name.textContent = t.run;
    name.title = t.run === cur ? `'${t.run}': this node's take`
               : busy ? `'${t.run}' · not while a window is rendering` : `Switch this node to take '${t.run}'`;
    name.onclick = (e) => { e.stopPropagation(); if (t.run !== cur) openTake(node, t.run); };
    const d = document.createElement("span");
    d.className = "d";
    d.textContent = `${takeState(t)} · ${bytes(t.size)} · ${ago(t.changed)}`;
    d.title = (t.frees < t.size ? `deleting it frees ${bytes(t.frees)}: the rest is shared with a branch`
                                : `deleting it frees ${bytes(t.frees)}`)
              + (t.branched_from ? ` · branched from '${t.branched_from}'` : "");
    const del = document.createElement("button");
    del.textContent = "Delete";
    del.disabled = busy && t.run === cur;
    del.title = del.disabled ? "Not while this take is rendering" : `Delete take '${t.run}' (asks first)`;
    del.onclick = (e) => { e.stopPropagation(); deleteTake(node, t); };
    row.append(name, d, del);
    g.list.appendChild(row);
  }
  fit(node);
}

// a node that grew for a list that's gone: bring it back down to what it needs, once it's laid out
function shrink(node, tries = 60) {
  requestAnimationFrame(() => {
    if (!node._gwd || contentHeight(node._gwd.root) == null) { if (tries > 0) shrink(node, tries - 1); return; }
    const min = node.computeSize?.();
    if (min && node.size[1] > min[1] + 40) { node.setSize([node.size[0], min[1]]); node.setDirtyCanvas?.(true, true); }
  });
}

// the row under the strip: the selected window's earlier versions, newest first
function paintVersions(node, sel) {
  const g = node._gwd;
  const vers = g.status?.versions || {};
  g.vers.innerHTML = "";
  const mine = vers[String(sel)] || [];
  if (!mine.length) {
    const others = Object.keys(vers).filter((k) => vers[k]?.length).map(Number).sort((a, b) => a - b);
    if (others.length) {
      const hint = document.createElement("span");
      hint.textContent = `Earlier versions of window${others.length > 1 ? "s" : ""} ${others.join(", ")}: `
                         + "click it in the strip to see them.";
      g.vers.appendChild(hint);
    }
    return;
  }
  const label = document.createElement("span");
  label.textContent = `Window ${sel} before:`;
  g.vers.appendChild(label);
  const busy = !!g.awaiting;
  for (const ver of mine) {
    const b = document.createElement("div");
    b.className = "gwd-ver" + (busy ? " off" : "");
    b.textContent = `v${ver.v}`;
    if (g.status?.aspect > 0) b.style.width = `${Math.max(20, Math.min(80, Math.round(30 * g.status.aspect)))}px`;
    b.style.backgroundImage = `url("${thumbURL(node, sel, "png", ver.saved || 0, ver.v)}")`;
    b.title = busy ? `window ${sel}, version ${ver.v} · not while a window is rendering` : versionTip(sel, ver);
    b.onmouseenter = (e) => showPop(node, sel, ver.saved || 0, e, ver.v);
    b.onmousemove = movePop;
    b.onmouseleave = hidePop;
    b.onclick = (e) => { e.stopPropagation(); if (!node._gwd.awaiting) restore(node, sel, ver); };
    g.vers.appendChild(b);
  }
}

function paint(node) {
  const g = node._gwd;
  if (!g) return;
  const s = g.status || {};
  const total = s.total | 0, approved = s.approved | 0, pending = s.pending | 0;
  const sel = W(node, "rewind_to_window")?.value | 0;
  const made = Math.max(approved, pending);
  hidePop();
  g.strip.innerHTML = "";
  if (!total) {
    const t = document.createElement("div");
    t.className = "gwd-meta";
    t.textContent = "Run once to see the windows.";
    g.strip.appendChild(t);
  } else {
    for (let i = 1; i <= total; i++) {
      const sq = document.createElement("div");
      const run = g.awaiting && i === g.rendering;
      sq.className = "gwd-sq" + (run ? " run" : (i <= approved ? " ok" : (i === pending ? " cur" : ""))) + (i === sel ? " sel" : "");
      sq.textContent = i;
      if (s.aspect > 0) {                 // every square at the video's shape, made or not
        const hh = 34, ww = Math.max(20, Math.min(90, Math.round(hh * s.aspect)));
        sq.classList.add("sz");
        sq.style.width = `${ww}px`;
        sq.style.height = `${hh}px`;
        sq.style.lineHeight = `${hh - 4}px`;
      }
      const v = (s.thumbs || {})[String(i)];
      if (v && i <= made) {
        sq.classList.add("th");
        sq.style.backgroundImage = `url("${thumbURL(node, i, "png", v)}")`;
        sq.onmouseenter = (e) => showPop(node, i, v, e);
        sq.onmousemove = movePop;
        sq.onmouseleave = hidePop;
      }
      const nv = ((s.versions || {})[String(i)] || []).length;
      sq.title = (run ? `window ${i}: rendering` : i <= approved ? `window ${i}: approved` : (i === pending ? `window ${i}: ready to look at` : `window ${i}: not made yet`))
                 + (i <= made ? " · click to select it for Rewind or Replace" : "")
                 + (nv && i <= made ? ` · ${nv} earlier version${nv > 1 ? "s" : ""} (under the strip)` : "");
      sq.onclick = (e) => {
        e.stopPropagation();
        if (i > made) return;            // can only rewind to a window that exists
        const w = W(node, "rewind_to_window");
        if (w) w.value = i;
        node.setDirtyCanvas?.(true, true);
        paint(node);
      };
      g.strip.appendChild(sq);
    }
  }
  paintVersions(node, sel);
  g.meta.textContent = statusLine(node);
  const busy = !!g.awaiting;
  g.approve.disabled = busy || (total && made >= total && approved >= total);
  g.reroll.disabled = busy;
  g.rewind.disabled = busy || !made || !sel || sel > made;
  g.replace.disabled = busy || !total || made < total || sel < 2 || sel > total;   // window 1 sets the keystone
  g.blend.disabled = busy || !total || made < total;           // greyed out until every window is made
  const bypass = !!W(node, "bypass_blend")?.value;
  g.blend.textContent = bypass ? "Join all" : "Blend all";
  g.blend.title = bypass ? "Once every window is made: join them as approved, no blend steps."
                         : "Once every window is made: the blended last steps over the whole video.";
  g.reset.disabled = busy;
  g.branch.disabled = busy || !total;
  if (g.takesOpen) paintTakes(node);
  // Stop always gives the buttons back, even when a run never reports back (say it was deleted from the queue)
  const stop = !!(g.directing || busy);
  g.direct.textContent = stop ? "Stop" : "Direct";
  const blendNext = blendWhenDone(node) && !s.blended;
  g.direct.title = stop ? "Stop directing and free the buttons. A run already queued still finishes (ComfyUI's Cancel stops it)."
                        : (blendNext ? DIRECT_BLEND_TIP : DIRECT_TIP);
  g.direct.classList.toggle("on", stop);
  g.direct.disabled = !stop && !!(total && made >= total) && !blendNext;
  fit(node);
}

// the height the buttons, status line and strip need. Measured from the pieces themselves, not from the
// box around them: that box is stretched to the node's size, so measuring it made the node grow on every reload.
// null while the page is still laying it out.
function contentHeight(root) {
  const kids = [...root.children];
  if (!root.isConnected || !root.offsetWidth || !kids.length) return null;
  const h = kids.reduce((a, k) => a + k.offsetHeight, 0);
  return h ? h + 6 * (kids.length - 1) + 6 + 6 : null;   // gaps, padding, a little room
}

// keep the node at least as tall as its buttons and strip, so nothing spills out of it
function fit(node) {
  requestAnimationFrame(() => {
    if (contentHeight(node._gwd?.root ?? document.createElement("div")) == null) return;
    const min = node.computeSize?.();
    if (!min) return;
    if (node.size[1] < min[1] || node.size[0] < min[0]) {
      node.setSize([Math.max(node.size[0], min[0]), Math.max(node.size[1], min[1])]);
      node.setDirtyCanvas?.(true, true);
    }
  });
}

async function refresh(node) {
  try {
    const r = await api.fetchApi(`/geiru_window_director/status?run=${encodeURIComponent(runName(node))}`);
    if (r.ok) node._gwd.status = await r.json();
  } catch (e) { /* server not ready */ }
  paint(node);
}

async function press(node, action) {
  const g = node._gwd;
  if (g.awaiting) return;
  const a = W(node, "action");
  if (a) a.value = action;
  // show it straight away: Approve turns the current window green, and the window being made pulses blue
  const s = g.status ? { ...g.status } : null;
  if (s && s.total) {
    let target;
    if (action === "approve") {
      if (s.pending) { s.approved = Math.max(s.approved | 0, s.pending); s.pending = 0; }
      target = (s.approved | 0) + 1;
    } else if (action === "rewind") {
      target = Math.max(1, Math.min(W(node, "rewind_to_window")?.value | 0, s.total));
      s.approved = Math.min(s.approved | 0, target - 1); s.pending = 0;
    } else if (action === "replace") {
      target = Math.max(2, Math.min(W(node, "rewind_to_window")?.value | 0, s.total));
    } else if (action === "reroll") {
      target = s.pending || Math.min((s.approved | 0) + 1, s.total);
    }
    g.rendering = target && target <= s.total ? target : 0;
    s.msg = g.rendering ? `rendering window ${g.rendering}` : s.msg;
    g.status = s;
  } else {
    g.rendering = 0;
  }
  g.awaiting = true;
  g.progress = null;
  g.promptId = undefined;               // not known yet: its finishing is checked once it is
  const run = (g.run = (g.run | 0) + 1);
  live = node;
  paint(node);
  let res;
  try {
    res = await queueRun();
  } finally {
    if (a) a.value = "reroll";          // a plain Run afterwards only re-rolls the current window
  }
  if (!g.awaiting || g.run !== run) return;          // stopped meanwhile
  if (!res.queued) { rejected(node); return; }
  g.promptId = res.promptId;
  if (res.ended !== undefined) done(res.ended, { detail: { prompt_id: res.promptId } });   // a quick (cached) run
}

// Stop: give the buttons back. A run already queued still finishes; its result just isn't waited for.
function stop(node) {
  const g = node._gwd;
  const waiting = g.awaiting;
  g.awaiting = false;
  g.directing = false;
  g.rendering = 0;
  if (live === node) live = null;
  refresh(node).then(() => {
    if (waiting && g.status) g.status.msg = "stopped - the run already queued still finishes";
    paint(node);
  });
}

// the run was turned down before it started: give the buttons back and say so
function rejected(node) {
  const g = node._gwd;
  g.awaiting = false;
  g.directing = false;
  g.rendering = 0;
  if (live === node) live = null;
  refresh(node).then(() => {
    if (g.status) g.status.msg = "ComfyUI didn't run it - check its error message";
    paint(node);
  });
}

// a run finished (ok) or failed / was cancelled. Only this node's own run counts.
function done(ok, e) {
  const node = live;
  if (!node?._gwd?.awaiting || node._gwd.promptId === undefined || !isRun(e, node._gwd.promptId)) return;
  const g = node._gwd;
  g.awaiting = false;
  g.rendering = 0;
  live = null;
  if (!ok) { g.directing = false; refresh(node); }
  takesChanged(node);
  const s = g.status || {};
  if (g.directing) {
    const made = Math.max(s.approved | 0, s.pending | 0);
    if (g.directing === "blend") g.directing = false;              // the blend at the end of a directed take
    else if (s.total && made >= s.total) {
      g.directing = false;
      if (blendWhenDone(node) && !s.blended) { g.directing = "blend"; paint(node); press(node, "blend"); return; }
    } else { paint(node); press(node, "approve"); return; }
  }
  paint(node);
}

api.addEventListener(EVENT, (e) => {
  const s = e.detail || {};
  for (const n of app.graph?._nodes || app.graph?.nodes || []) {
    if (n.comfyClass === NODE && n._gwd && safe(runName(n)) === s.run) {
      n._gwd.status = s;
      paint(n);
    }
  }
});
// a step of the press that's rendering: only the status line changes (the strip stays, so a hover keeps playing)
api.addEventListener(PROGRESS, (e) => {
  const p = e.detail || {};
  for (const n of app.graph?._nodes || app.graph?.nodes || []) {
    if (n.comfyClass === NODE && n._gwd?.awaiting && safe(runName(n)) === p.run) {
      n._gwd.progress = p;
      n._gwd.meta.textContent = statusLine(n);
    }
  }
});
api.addEventListener("execution_success", (e) => done(true, e));
api.addEventListener("execution_error", (e) => done(false, e));
api.addEventListener("execution_interrupted", (e) => done(false, e));

app.registerExtension({
  name: "geiru.context.suite.window_director",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      injectCss();
      this.color = TITLE_PINK;
      this.bgcolor = BODY_PINK;
      hideWidget(W(this, "action"));
      hideWidget(W(this, "rewind_to_window"));
      { const kls = W(this, "keep_late_steps"); if (kls) kls.label = "\u{1F388} keep_late_steps"; }   // 🎈 = same for the whole take
      const root = document.createElement("div");
      root.className = "gwd";
      const mk = (label, tip) => { const b = document.createElement("button"); b.textContent = label; b.title = tip; return b; };
      const approve = mk("Approve", "Keep this window and make the next one.");
      const reroll = mk("Run/Re-roll", "Make the current window again. Use this instead of ComfyUI's Run button.");
      const rewind = mk("Rewind to selected", "Click a window in the strip, then press this to go back to it and make it again. The windows after it are dropped.");
      const replace = mk("Replace selected", "Once every window is made: click a window in the strip (2 or later), then press this to make only that window again, between its neighbours. The windows after it are kept, and so are the frames it hands to the next window.");
      const direct = mk("Direct", DIRECT_TIP);
      const blend = mk("Blend all", "Once every window is made: the blended last steps over the whole video.");
      const branchB = mk("Branch", "Copy this take to a new run name and carry on in the copy: Rewind or Replace there "
                                   + "to try another way, and this take stays as it is. The copy shares the window "
                                   + "files on disk until a window is made again. Doesn't queue anything.");
      const takesB = mk("Takes", "List the saved takes with their size on disk and last change: switch this node to "
                                 + "one, or delete old ones. Doesn't queue anything.");
      const reset = mk("Reset", "Clear this run's saved windows. Doesn't queue anything.");
      const rows = [[approve, reroll], [rewind, replace], [direct, blend], [branchB, takesB, reset]].map((bs) => {
        const row = document.createElement("div");
        row.className = "gwd-row";
        row.append(...bs);
        return row;
      });
      const meta = document.createElement("div");
      meta.className = "gwd-meta";
      const strip = document.createElement("div");
      strip.className = "gwd-strip";
      const vers = document.createElement("div");
      vers.className = "gwd-vers";
      const list = document.createElement("div");
      list.className = "gwd-takes";
      root.append(...rows, meta, strip, vers, list);
      swallow(root);
      const dom = this.addDOMWidget("window_director", "GEIRU_WINDOW_DIRECTOR", root, {
        serialize: false,
        getMinHeight: () => contentHeight(root) ?? 150,
      });
      dom.computeSize = (width) => [width, contentHeight(root) ?? 150];
      this._gwd = { root, status: null, awaiting: false, directing: false, meta, strip, vers, list, takesB, takesOpen: false, takes: null, approve, reroll, rewind, replace, direct, blend, branch: branchB, reset };
      approve.onclick = (e) => { e.stopPropagation(); this._gwd.directing = false; press(this, "approve"); };
      reroll.onclick = (e) => { e.stopPropagation(); this._gwd.directing = false; press(this, "reroll"); };
      rewind.onclick = (e) => { e.stopPropagation(); this._gwd.directing = false; press(this, "rewind"); };
      replace.onclick = (e) => { e.stopPropagation(); this._gwd.directing = false; press(this, "replace"); };
      blend.onclick = (e) => { e.stopPropagation(); this._gwd.directing = false; press(this, "blend"); };
      branchB.onclick = (e) => { e.stopPropagation(); branch(this); };
      takesB.onclick = (e) => {
        e.stopPropagation();
        const g = this._gwd;
        g.takesOpen = !g.takesOpen;
        g.takes = null;
        paintTakes(this);
        if (g.takesOpen) loadTakes(this);
        else shrink(this);
      };
      direct.onclick = (e) => {
        e.stopPropagation();
        if (this._gwd.awaiting) { stop(this); return; }
        if (this._gwd.directing) { this._gwd.directing = false; paint(this); return; }
        const s = this._gwd.status || {};
        if (s.total && Math.max(s.approved | 0, s.pending | 0) >= s.total) {   // every window made: just the blend
          this._gwd.directing = "blend";
          press(this, "blend");
          return;
        }
        this._gwd.directing = true;
        press(this, "approve");
      };
      reset.onclick = async (e) => {
        e.stopPropagation();
        if (this._gwd.awaiting) return;
        if (!confirm(`Clear every saved window of run '${runName(this)}'?`)) return;
        this._gwd.directing = false;
        try {
          const r = await api.fetchApi("/geiru_window_director/reset", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ run: runName(this) }),
          });
          if (r.ok) this._gwd.status = await r.json();
        } catch (err) { /* ignore */ }
        paint(this);
        takesChanged(this);
      };
      for (const name of ["run_name", "rewind_to_window", "bypass_blend", "blend_when_done"]) {
        const w = W(this, name);
        if (!w) continue;
        const prev = w.callback;
        w.callback = (...args) => { const out = prev?.apply(w, args); refresh(this); return out; };
      }
      this.setSize?.([360, 300]);
      refresh(this);
      return r;
    };
    const onResize = nodeType.prototype.onResize;
    nodeType.prototype.onResize = function (size) {
      const r = onResize?.apply(this, arguments);
      const min = this.computeSize?.();
      if (min && size) { size[0] = Math.max(size[0], min[0]); size[1] = Math.max(size[1], min[1]); }
      return r;
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      // a node saved by an older version can have its values one slot off: put back any that don't fit
      for (const w of this.widgets || []) {
        const vals = w.options?.values;
        if (Array.isArray(vals) && !vals.includes(w.value)) w.value = vals.includes("reroll") ? "reroll" : vals[0];
        if (["new_seed_on_reroll", "keep_late_steps", "bypass_blend", "blend_when_done"].includes(w.name) && typeof w.value !== "boolean") w.value = false;
        if (w.name === "rewind_to_window" && !(Number.isInteger(w.value) && w.value >= 1)) w.value = 1;
        if (w.name === "run_name" && typeof w.value !== "string") w.value = "take1";
      }
      hideWidget(W(this, "action"));
      hideWidget(W(this, "rewind_to_window"));
      { const kls = W(this, "keep_late_steps"); if (kls) kls.label = "\u{1F388} keep_late_steps"; }   // 🎈 = same for the whole take
      if (this._gwd) { this._gwd.awaiting = false; refresh(this); }
      shrink(this);            // a node saved while it was growing
      return r;
    };
  },
});
