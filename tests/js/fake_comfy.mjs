// A tiny stand-in for the ComfyUI frontend, enough to load this pack's web/*.js and press its buttons.
// web/x.js imports "../../scripts/app.js": the files are copied to <tmp>/extensions/pack/ next to fake
// <tmp>/scripts/{app,api}.js, which hand out the objects below.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const WEB = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "web");

// ---------------------------------------------------------------- DOM

class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.className = "";
    this.textContent = "";
    this.title = "";
    this.style = {};
    this.disabled = false;
    this.isConnected = false;       // never laid out: sizes read as 0
    this.offsetWidth = 0;
    this.offsetHeight = 0;
    this.listeners = {};
    const cls = new Set();
    this.classList = {
      add: (c) => cls.add(c), remove: (c) => cls.delete(c), contains: (c) => cls.has(c),
      toggle: (c, on) => { if (on ?? !cls.has(c)) cls.add(c); else cls.delete(c); },
    };
  }
  set innerHTML(v) { if (v === "") this.children = []; }
  get innerHTML() { return ""; }
  remove() {}
  append(...els) { this.children.push(...els); }
  appendChild(el) { this.children.push(el); return el; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  setAttribute() {}
  *walk() { yield this; for (const c of this.children) if (c instanceof El) yield* c.walk(); }
}

globalThis.document = {
  createElement: (tag) => new El(tag),
  head: new El("head"),
  body: new El("body"),
};
globalThis.window ||= globalThis;
globalThis.requestAnimationFrame ||= (fn) => setTimeout(fn, 0);
export const dialogs = { confirm: [], answer: true,       // what confirm() was asked, and what it answers
                         prompt: [], text: null };         // what prompt() was asked, and what it answers (null: Cancel)
globalThis.confirm = (msg) => { dialogs.confirm.push(msg); return dialogs.answer; };
globalThis.prompt = (msg, value) => { dialogs.prompt.push([msg, value]); return dialogs.text; };

// ---------------------------------------------------------------- api

export class FakeApi {
  constructor() { this.listeners = {}; this.reset(); }
  // between tests: forget routes, calls and the queue (the pack's event listeners stay, as they were registered once)
  reset() {
    this.routes = {};          // path -> (body) => [status, json]
    this.posted = [];          // [path, body]
    this.prompts = [];         // prompt ids handed out
    this.rejectNext = 0;       // how many queuePrompt calls ComfyUI turns down (400, node errors)
    if (this.__geiruQueue) {          // web/geiru_queue.js's state: ids restart at p1 in every test
      this.__geiruQueue.waiters.length = 0;
      this.__geiruQueue.finished.clear();
    }
    this.queue = { queue_running: [], queue_pending: [] };
    this.nextId = 1;
  }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  removeEventListener(type, fn) { this.listeners[type] = (this.listeners[type] || []).filter((f) => f !== fn); }
  emit(type, detail) { for (const fn of this.listeners[type] || []) fn({ detail }); }
  apiURL(p) { return `/api${p}`; }
  async fetchApi(p, opts = {}) {
    if (p === "/queue") return response(200, this.queue);
    const [route, qs] = p.split("?");
    const body = opts.body ? JSON.parse(opts.body) : null;
    this.posted.push([route, body]);
    const h = this.routes[route];
    if (!h) return response(404, { error: "no route" });
    const [status, json] = await h(body, new URLSearchParams(qs || ""));
    return response(status, json);
  }
  // like ComfyUI_frontend's api.queuePrompt: the /prompt response, or throws when the prompt is turned down
  async queuePrompt(number, p) {
    if (this.rejectNext > 0) {
      this.rejectNext--;
      const err = new Error("Prompt outputs failed validation");
      err.status = 400;
      throw err;
    }
    const id = `p${this.nextId++}`;
    this.prompts.push(id);
    return { prompt_id: id, number: this.prompts.length, node_errors: {} };
  }
}

function response(status, json) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 403 ? "Forbidden" : "",
    json: async () => json,
  };
}

// ---------------------------------------------------------------- app

export class FakeApp {
  constructor(api) {
    this.api = api;
    this.extensions = [];
    this.graph = { _nodes: [], _groups: [], setDirtyCanvas() {} };
    this.queued = 0;           // app.queuePrompt calls
  }
  registerExtension(ext) { this.extensions.push(ext); }
  // like ComfyUI_frontend's app.queuePrompt: errors are shown in a dialog and turned into `false`
  async queuePrompt(number, batchCount) {
    this.queued++;
    try {
      await this.api.queuePrompt(number, { output: {}, workflow: {} });
      return true;
    } catch (e) {
      return false;
    }
  }
  // make a node of a type some extension registered, the way LiteGraph does
  async addNode(comfyClass, widgets = {}) {
    const nodeType = function () {};
    nodeType.prototype = {};
    for (const ext of this.extensions) await ext.beforeRegisterNodeDef?.(nodeType, { name: comfyClass });
    const node = new nodeType();
    node.id = this.graph._nodes.length + 1;
    node.comfyClass = comfyClass;
    node.graph = this.graph;
    node.pos = [0, 0];
    node.size = [200, 100];
    node.widgets = Object.entries(widgets).map(([name, value]) => ({ name, value }));
    node.dom = [];
    node.addWidget = (type, name, value) => { const w = { type, name, value }; node.widgets.push(w); return w; };
    node.addDOMWidget = (name, type, el) => { node.dom.push(el); return { name, type, element: el }; };
    node.setSize = (s) => { node.size = s; };
    node.setDirtyCanvas = () => {};
    this.graph._nodes.push(node);
    node.onNodeCreated?.();
    return node;
  }
}

export function widget(node, name) {
  return node.widgets.find((w) => w.name === name);
}

export function button(node, label) {
  for (const root of node.dom) {
    for (const el of root.walk()) if (el.tagName === "BUTTON" && el.textContent === label) return el;
  }
  throw new Error(`no button ${label}`);
}

export function text(node) {
  return node.dom.flatMap((root) => [...root.walk()]).map((el) => el.textContent).filter(Boolean).join(" | ");
}

export async function click(el) {
  await el.onclick?.({ stopPropagation() {}, preventDefault() {} });
  await settle();
}

export async function settle(ms = 0) {
  for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r));
  if (ms) await new Promise((r) => setTimeout(r, ms));
}

// ---------------------------------------------------------------- loading the pack's scripts

export const api = new FakeApi();
export const app = new FakeApp(api);
globalThis.__fakeComfy = { app, api };

let root = null;
export async function loadWeb(name) {
  if (!root) {
    root = fs.mkdtempSync(path.join(os.tmpdir(), "geiru-web-"));
    fs.mkdirSync(path.join(root, "scripts"));
    fs.writeFileSync(path.join(root, "scripts", "app.js"), "export const app = globalThis.__fakeComfy.app;\n");
    fs.writeFileSync(path.join(root, "scripts", "api.js"), "export const api = globalThis.__fakeComfy.api;\n");
    fs.mkdirSync(path.join(root, "extensions", "pack"), { recursive: true });
    for (const f of fs.readdirSync(WEB)) {
      if (f.endsWith(".js")) fs.copyFileSync(path.join(WEB, f), path.join(root, "extensions", "pack", f));
    }
  }
  return import(pathToFileURL(path.join(root, "extensions", "pack", name)).href);
}
