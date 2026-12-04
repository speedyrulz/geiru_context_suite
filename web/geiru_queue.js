// Shared by Clown Chain and Geiru Window Director: queue the workflow once, like pressing Run, and find out
// whether ComfyUI took it. ComfyUI can turn a run down before it starts (a missing input, a bad value). Then no
// "finished" or "failed" message ever comes, and a node waiting for one would keep its buttons locked.
// It also learns the run's prompt id, so a node only reacts to its own run finishing: not to another queued
// workflow, or another tab's Cancel (ComfyUI sends execution_interrupted to every tab).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// one copy of the state, kept on the api object, however many times this file is loaded
const S = (api.__geiruQueue ||= {
  waiters: [], starts: 0, wrapped: false,
  finished: new Map(),        // prompt id -> true (succeeded) / false (failed or cancelled), the last few runs
  ends: 0, lastOk: undefined, // runs seen ending, and how the latest one ended
});

function ended(e, ok) {
  S.ends++;
  S.lastOk = ok;
  const id = e?.detail?.prompt_id;
  if (!id) return;
  S.finished.set(id, ok);
  while (S.finished.size > 64) S.finished.delete(S.finished.keys().next().value);
}

if (!S.wrapped && typeof api.queuePrompt === "function") {
  S.wrapped = true;
  const queuePrompt = api.queuePrompt;
  // app.queuePrompt sends the workflow with api.queuePrompt, which answers with the new prompt's id, or throws when
  // ComfyUI turns it down. Hand that answer to the run waiting for it; change nothing else.
  api.queuePrompt = async function (...args) {
    let res;
    try {
      res = await queuePrompt.apply(this, args);
    } catch (err) {
      S.waiters.shift()?.(null);
      throw err;
    }
    S.waiters.shift()?.(res?.prompt_id ?? null);
    return res;
  };
  api.addEventListener("execution_start", () => { S.starts++; });
  api.addEventListener("execution_success", (e) => ended(e, true));
  api.addEventListener("execution_error", (e) => ended(e, false));
  api.addEventListener("execution_interrupted", (e) => ended(e, false));
}

/** Is this execution_* event about the run with this prompt id? An unknown id (null) or event id matches any. */
export function isRun(e, promptId) {
  const id = e?.detail?.prompt_id;
  return !promptId || !id || id === promptId;
}

// how long to wait for the answer when ComfyUI was still busy sending another run
export const QUEUE_CHECK = { ms: 1500 };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * Queue the workflow once. Resolves to { queued, promptId, ended }:
 *   queued    false when ComfyUI turned the run down (its own error message says why)
 *   promptId  the queued prompt's id, or null when it couldn't be found out
 *   ended     true / false if the run already finished / failed while this waited (a quick, cached run), else
 *             undefined: then its execution_* event is still to come
 */
export async function queueRun() {
  let answered = false;
  let promptId = null;
  let wake;
  const answer = new Promise((r) => { wake = r; });
  const waiter = (id) => { answered = true; promptId = id; wake(); };
  S.waiters.push(waiter);
  const forget = () => { const i = S.waiters.indexOf(waiter); if (i >= 0) S.waiters.splice(i, 1); };
  const starts = S.starts, ends = S.ends;
  try {
    await app.queuePrompt(0, 1);
  } catch (err) {
    if (!answered) { forget(); return { queued: false, promptId: null, ended: undefined }; }
  }
  // app.queuePrompt returns early when it is still sending an earlier run: ours goes out right after that one
  if (!answered) await Promise.race([answer, sleep(QUEUE_CHECK.ms)]);
  if (answered) {
    return { queued: promptId !== null, promptId, ended: promptId === null ? undefined : S.finished.get(promptId) };
  }
  forget();       // never sent this way: don't hand someone else's run to this one later
  // no answer to go by: it's queued if a run started or ended meanwhile, or ComfyUI has one running or waiting
  if (S.ends > ends) return { queued: true, promptId: null, ended: S.lastOk };
  if (S.starts > starts) return { queued: true, promptId: null, ended: undefined };
  try {
    const q = await (await api.fetchApi("/queue")).json();
    return { queued: !!(q.queue_running?.length || q.queue_pending?.length), promptId: null, ended: undefined };
  } catch (err) {
    return { queued: true, promptId: null, ended: undefined };     // can't tell: keep waiting for it
  }
}
