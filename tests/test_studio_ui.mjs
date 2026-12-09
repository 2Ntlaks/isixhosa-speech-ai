/**
 * Automated UI state-machine acceptance tests for src/studio.html.
 * Executes the exact <script> block from src/studio.html in Node's vm module
 * and verifies Astra's client-delivery acceptance scenario:
 *   edit A -> fail B -> stale request ignored -> reload -> reopen A -> export -> Delete draft.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";

const HTML_PATH = path.resolve("src/studio.html");
const html = fs.readFileSync(HTML_PATH, "utf8");
const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(scriptMatch, "expected inline <script> in src/studio.html");
const SCRIPT_SRC = scriptMatch[1];

function makeStorage() {
  const store = new Map();
  return {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: k => store.delete(k),
    _raw: store,
  };
}

function makeEl(id = "") {
  const listeners = new Map();
  const classes = new Set();
  const el = {
    id,
    value: "",
    textContent: "",
    innerHTML: "",
    disabled: false,
    hidden: false,
    src: "",
    currentTime: 0,
    dataset: {},
    files: [],
    className: "",
    classList: {
      add: c => classes.add(c),
      remove: c => classes.delete(c),
      toggle: (c, f) => (f ? classes.add(c) : classes.delete(c)),
      contains: c => classes.has(c),
    },
    addEventListener: (ev, fn) => {
      if (!listeners.has(ev)) listeners.set(ev, []);
      listeners.get(ev).push(fn);
    },
    dispatch: ev => (listeners.get(ev) || []).forEach(fn => fn()),
    play: () => {},
    pause: () => {},
    removeAttribute: attr => { if (attr === "src") el.src = ""; },
    click: () => { if (el._onClick) el._onClick(); },
    querySelectorAll: () => [],
  };
  return el;
}

function mountStudio({ storage, fetchImpl }) {
  const els = {};
  const ids = [
    "model", "mode", "lang", "drop", "file", "rec", "recLabel", "status",
    "playerWrap", "vid", "aud", "mAudio", "mComp", "mCues",
    "reRun", "delDraft", "copyTxt", "dlTxt", "dlVtt", "dlSrt",
    "viewCues", "viewFull", "viewSrt", "fullText", "srtPreview",
  ];
  for (const id of ids) els[id] = makeEl(id);
  els.model.value = "R-0044-int8";
  els.mode.value = "segments";
  els.lang.value = "sw";

  // Keep lightweight cue nodes parsed whenever renderCues sets viewCues.innerHTML
  let cueTextNodes = [];
  let cueTimeButtons = [];
  let cueDivs = [];
  let innerVal = "";
  Object.defineProperty(els.viewCues, "innerHTML", {
    get: () => innerVal,
    set: v => {
      innerVal = v;
      cueTextNodes = [];
      cueTimeButtons = [];
      cueDivs = [];
      const matches = [...v.matchAll(/data-idx="(\d+)"/g)];
      const seen = new Set();
      for (const m of matches) {
        const idx = m[1];
        if (seen.has(idx)) continue;
        seen.add(idx);
        const div = makeEl(); div.dataset.idx = idx; cueDivs.push(div);
        const txt = makeEl(); txt.dataset.idx = idx; cueTextNodes.push(txt);
        const btn = makeEl(); btn.dataset.t = "0"; cueTimeButtons.push(btn);
      }
    },
  });
  els.viewCues.querySelectorAll = sel => {
    if (sel === ".cue-text") return cueTextNodes;
    if (sel === ".time-btn") return cueTimeButtons;
    if (sel === ".cue") return cueDivs;
    return [];
  };

  const downloads = [];
  let blobCounter = 0;
  const blobContents = new Map();
  const revoked = [];

  class FakeBlob {
    constructor(parts, opts = {}) {
      this.parts = parts;
      this.type = opts.type || "";
      this.text = parts.map(p => String(p)).join("");
      this.size = this.text.length;
    }
  }

  const sandbox = {
    localStorage: storage,
    URLSearchParams,
    Blob: FakeBlob,
    URL: {
      createObjectURL: b => {
        const u = `blob:mock/${++blobCounter}`;
        blobContents.set(u, b);
        return u;
      },
      revokeObjectURL: u => revoked.push(u),
    },
    document: {
      getElementById: id => els[id],
      querySelectorAll: () => [],
      createElement: tag => {
        const a = { tag, href: "", download: "", click: () => downloads.push({ name: a.download, content: blobContents.get(a.href)?.text }) };
        return a;
      },
    },
    navigator: { clipboard: { writeText: async () => {} } },
    fetch: fetchImpl,
    setInterval,
    clearInterval,
    Date,
    Number,
    String,
    Array,
    Object,
    JSON,
    Error,
    console,
  };

  vm.createContext(sandbox);
  vm.runInContext(SCRIPT_SRC + "\n;globalThis.__test = { runFile, getState: () => ({ baseName, activeDraftKey, segments, mediaEl }) };", sandbox);
  return {
    els,
    downloads,
    revoked,
    getCueTextNodes: () => cueTextNodes,
    api: sandbox.__test,
  };
}

const flush = () => new Promise(r => setTimeout(r, 15));

test("edit A -> fail B -> reload -> reopen A -> export preserves A; Delete draft clears it", async () => {
  const storage = makeStorage();
  let transcribeCalls = 0;

  const makeFetch = () => async (url, opts) => {
    if (url === "/api/v1/models") {
      return { ok: true, status: 200, json: async () => ["R-0044-int8"] };
    }
    if (url.startsWith("/api/v1/transcribe")) {
      transcribeCalls += 1;
      const body = opts.body;
      if (body.name === "corrupt_b.mp4") {
        return { ok: false, status: 500, json: async () => ({ error: "ffmpeg decode failed" }) };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          audio_seconds: 12.5,
          compute_seconds: 3.1,
          total_seconds: 4.2,
          segments: [
            { index: 1, start: 0.5, end: 5.2, text: "molo cape town raw" },
            { index: 2, start: 6.0, end: 11.8, text: "enkosi kakhulu" },
          ],
        }),
      };
    }
    throw new Error("unexpected fetch: " + url);
  };

  const fileA = { name: "client_a_interview.mp3", size: 42000, lastModified: 1700000001, type: "audio/mpeg" };
  const fileB = { name: "corrupt_b.mp4", size: 99000, lastModified: 1700000002, type: "video/mp4" };

  // Session 1: upload A, edit cue 0, then fail B
  const s1 = mountStudio({ storage, fetchImpl: makeFetch() });
  await flush();
  await s1.api.runFile(fileA, fileA.name);
  assert.equal(transcribeCalls, 1);
  assert.equal(s1.api.getState().baseName, "client_a_interview");
  const mediaSrcA = s1.els.aud.src;
  assert.ok(mediaSrcA.startsWith("blob:mock/"));
  assert.equal(s1.els.mComp.textContent, "4.2s");

  // Human edits cue 0
  const cue0 = s1.getCueTextNodes()[0];
  cue0.textContent = "molo cape town edited by founder";
  cue0.dispatch("input");

  // Upload B fails -> A MUST remain completely intact (media, edits, filename)
  await s1.api.runFile(fileB, fileB.name);
  assert.equal(transcribeCalls, 2);
  assert.equal(s1.api.getState().baseName, "client_a_interview");
  assert.equal(s1.els.aud.src, mediaSrcA);
  assert.equal(s1.api.getState().segments[0].text, "molo cape town edited by founder");
  assert.match(s1.els.status.textContent, /kept client_a_interview\.mp3/);

  // Session 2 (simulated page reload): auto-restores A's draft, then reopening A binds media without wiping edits
  const s2 = mountStudio({ storage, fetchImpl: makeFetch() });
  await flush();
  assert.equal(s2.api.getState().baseName, "client_a_interview");
  assert.equal(s2.api.getState().segments[0].text, "molo cape town edited by founder");

  const callsBeforeReopen = transcribeCalls;
  await s2.api.runFile(fileA, fileA.name);
  assert.equal(transcribeCalls, callsBeforeReopen, "reopening A must restore saved draft, not overwrite edits");
  assert.ok(s2.els.aud.src.startsWith("blob:mock/"));

  // Export SRT -> filename, text, and timestamps must ALL belong to A
  s2.els.dlSrt.onclick();
  assert.equal(s2.downloads.length, 1);
  assert.equal(s2.downloads[0].name, "client_a_interview.srt");
  assert.match(s2.downloads[0].content, /00:00:00,500 --> 00:00:05,200\nmolo cape town edited by founder/);
  assert.match(s2.downloads[0].content, /00:00:06,000 --> 00:00:11,800\nenkosi kakhulu/);

  // Delete draft clears localStorage and UI cleanly
  s2.els.delDraft.onclick();
  assert.equal(s2.api.getState().segments.length, 0);
  assert.equal(s2.api.getState().activeDraftKey, null);
  assert.equal(s2.els.dlSrt.disabled, true);
  assert.equal(storage.getItem("thetha.studio.active.v1"), null);
});

test("stale transcription response is ignored when superseded by a newer file", async () => {
  const storage = makeStorage();
  let resolveSlow;
  const slowPromise = new Promise(r => { resolveSlow = r; });

  const fetchImpl = async (url, opts) => {
    if (url === "/api/v1/models") return { ok: true, status: 200, json: async () => ["R-0044-int8"] };
    if (opts.body.name === "slow_old.wav") {
      await slowPromise;
      return {
        ok: true, status: 200,
        json: async () => ({ audio_seconds: 5, compute_seconds: 2, total_seconds: 2, segments: [{ index: 1, start: 0, end: 5, text: "stale old text" }] }),
      };
    }
    return {
      ok: true, status: 200,
      json: async () => ({ audio_seconds: 4, compute_seconds: 1, total_seconds: 1, segments: [{ index: 1, start: 0, end: 4, text: "fresh new text" }] }),
    };
  };

  const s = mountStudio({ storage, fetchImpl });
  await flush();
  const pOld = s.api.runFile({ name: "slow_old.wav", size: 10, lastModified: 1, type: "audio/wav" }, "slow_old.wav");
  await s.api.runFile({ name: "fast_new.wav", size: 20, lastModified: 2, type: "audio/wav" }, "fast_new.wav");
  resolveSlow();
  await pOld;

  assert.equal(s.api.getState().baseName, "fast_new");
  assert.equal(s.api.getState().segments[0].text, "fresh new text");
});
