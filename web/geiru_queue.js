// Shared by Clown Chain and Geiru Window Director: queue the workflow once, like pressing Run, and find out
// whether ComfyUI took it. ComfyUI can turn a run down before it starts (a missing input, a bad value). Then no
// "finished" or "failed" message ever comes, and a node waiting for one would keep its buttons locked.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// one copy of the state, kept on the api object, however many times this file is loaded
const S = (api.__geiruQueue ||= { waiters: [], starts: 0, wrapped: false });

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
}

// how long to wait for the answer when ComfyUI was still busy sending another run
export const QUEUE_CHECK = { ms: 1500 };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * Queue the workflow once. Resolves to { queued, promptId }:
 *   queued    false when ComfyUI turned the run down (its own error message says why)
 *   promptId  the queued prompt's id, or null when it couldn't be found out
 */
export async function queueRun() {
  let answered = false;
  let promptId = null;
  let wake;
  const answer = new Promise((r) => { wake = r; });
  const waiter = (id) => { answered = true; promptId = id; wake(); };
  S.waiters.push(waiter);
  const forget = () => { const i = S.waiters.indexOf(waiter); if (i >= 0) S.waiters.splice(i, 1); };
  const starts = S.starts;
  try {
    await app.queuePrompt(0, 1);
  } catch (err) {
    if (!answered) { forget(); return { queued: false, promptId: null }; }
  }
  // app.queuePrompt returns early when it is still sending an earlier run: ours goes out right after that one
  if (!answered) await Promise.race([answer, sleep(QUEUE_CHECK.ms)]);
  if (answered) return { queued: promptId !== null, promptId };
  forget();       // never sent this way: don't hand someone else's run to this one later
  // no answer to go by: it's queued if a run started meanwhile, or ComfyUI has one running or waiting
  if (S.starts > starts) return { queued: true, promptId: null };
  try {
    const q = await (await api.fetchApi("/queue")).json();
    return { queued: !!(q.queue_running?.length || q.queue_pending?.length), promptId: null };
  } catch (err) {
    return { queued: true, promptId: null };     // can't tell: keep waiting for it
  }
}
