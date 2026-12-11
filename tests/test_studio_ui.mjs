/**
 * Automated UI state-machine acceptance tests for src/studio.html.
 * Executes the exact <script> block from src/studio.html in Node's vm module
 * and verifies Astra's client-delivery acceptance scenario:
 *   edit A -> fail B -> stale request ignored -> reload -> reopen A -> export -> Delete draft.
 */
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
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
    "model", "mode", "lang", "fmt", "drop", "file", "rec", "recLabel", "status",
    "playerWrap", "vid", "aud", "mAudio", "mComp", "mCues",
    "reRun", "delDraft", "copyTxt", "dlTxt", "dlVtt", "dlSrt",
    "viewCues", "viewFull", "viewSrt", "fullText", "srtPreview",
  ];
  for (const id of ids) els[id] = makeEl(id);
  els.model.value = "R-0044-int8";
  els.mode.value = "segments";
  els.lang.value = "sw";
  els.fmt.value = "captions";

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
  const copied = [];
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
    navigator: { clipboard: { writeText: async txt => { copied.push(txt); } } },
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
  vm.runInContext(SCRIPT_SRC + "\n;globalThis.__test = { runFile, wrapLine, getState: () => ({ baseName, activeDraftKey, segments, mediaEl }) };", sandbox);
  return {
    els,
    downloads,
    copied,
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

test("Caption style toggle switches Formatted <-> Raw without re-decoding and preserves manual edits", async () => {
  const storage = makeStorage();
  const seenUrls = [];

  const fetchImpl = async (url) => {
    seenUrls.push(url);
    if (url === "/api/v1/models") return { ok: true, status: 200, json: async () => ["R-0044-int8"] };
    return {
      ok: true,
      status: 200,
      json: async () => ({
        format: "captions",
        audio_seconds: 8.0,
        compute_seconds: 1.5,
        total_seconds: 2.0,
        text: "Molweni, ndithetha isiXhosa eKapa. Hello there, I am ready.",
        raw_text: "molweni ndithetha isixhosa ekapa hello there i am ready",
        segments: [
          { index: 1, start: 0.2, end: 4.0, text: "Molweni, ndithetha isiXhosa eKapa.", raw_text: "molweni ndithetha isixhosa ekapa" },
          { index: 2, start: 5.0, end: 8.0, text: "Hello there, I am ready.", raw_text: "hello there i am ready" },
        ],
      }),
    };
  };

  const s1 = mountStudio({ storage, fetchImpl });
  await flush();
  await s1.api.runFile({ name: "clip.wav", size: 1234, lastModified: 100, type: "audio/wav" }, "clip.wav");
  const transcribeUrls = seenUrls.filter(u => u.startsWith("/api/v1/transcribe"));
  assert.equal(transcribeUrls.length, 1);
  assert.match(transcribeUrls[0], /format=captions/);
  assert.equal(s1.api.getState().segments[0].text, "Molweni, ndithetha isiXhosa eKapa.");

  // Manually edit cue 0, leave cue 1 unedited
  const cue0 = s1.getCueTextNodes()[0];
  cue0.textContent = "Molweni bahlobo, ndithetha isiXhosa eKapa!";
  cue0.dispatch("input");

  // Toggle to Raw lowercase -> cue 1 switches to raw_text without re-decoding, cue 0 keeps human edit
  s1.els.fmt.value = "raw";
  s1.els.fmt.onchange();
  assert.equal(seenUrls.filter(u => u.startsWith("/api/v1/transcribe")).length, 1, "toggle must not re-decode");
  assert.equal(s1.api.getState().segments[0].text, "Molweni bahlobo, ndithetha isiXhosa eKapa!");
  assert.equal(s1.api.getState().segments[1].text, "hello there i am ready");
  assert.match(s1.els.srtPreview.value, /hello there i am ready/);

  // Toggle back to Formatted captions -> cue 1 restores formatted_text cleanly
  s1.els.fmt.value = "captions";
  s1.els.fmt.onchange();
  assert.equal(s1.api.getState().segments[1].text, "Hello there, I am ready.");

  // Simulated reload preserves raw_text/formatted_text so toggling still works after reload
  const s2 = mountStudio({ storage, fetchImpl });
  await flush();
  assert.equal(s2.api.getState().segments[0].text, "Molweni bahlobo, ndithetha isiXhosa eKapa!");
  assert.equal(s2.api.getState().segments[1].text, "Hello there, I am ready.");
  s2.els.fmt.value = "raw";
  s2.els.fmt.onchange();
  assert.equal(s2.api.getState().segments[1].text, "hello there i am ready");
});

test("Astra editor-safety checks: #fullText is readonly, cue edits flow to Copy + all exports, raw-first switches to Formatted without re-decode, legacy v1 drafts stay protected, and quota errors surface", async () => {
  // 1. #fullText must be readonly in HTML so editors never type into an unbound preview box
  assert.match(html, /<textarea[^>]*id="fullText"[^>]*\breadonly\b/i);

  const storage = makeStorage();
  let transcribeCount = 0;
  let resolveInFlight;
  const gate = new Promise(r => { resolveInFlight = r; });

  const fetchImpl = async (url) => {
    if (url === "/api/v1/models") return { ok: true, status: 200, json: async () => ["R-0044-int8"] };
    transcribeCount += 1;
    if (transcribeCount === 2) await gate;
    return {
      ok: true,
      status: 200,
      json: async () => ({
        format: url.includes("format=raw") ? "raw" : "captions",
        audio_seconds: 6.0,
        compute_seconds: 1.0,
        total_seconds: 1.2,
        text: url.includes("format=raw") ? "molweni ekapa" : "Molweni, eKapa.",
        raw_text: "molweni ekapa",
        formatted_text: "Molweni, eKapa.",
        segments: [
          {
            index: 1,
            start: 0.0,
            end: 3.0,
            text: url.includes("format=raw") ? "molweni ekapa" : "Molweni, eKapa.",
            raw_text: "molweni ekapa",
            formatted_text: "Molweni, eKapa.",
          },
          {
            index: 2,
            start: 3.5,
            end: 6.0,
            text: url.includes("format=raw") ? "unjani namhlanje" : "Unjani namhlanje?",
            raw_text: "unjani namhlanje",
            formatted_text: "Unjani namhlanje?",
          },
        ],
      }),
    };
  };

  // 2. Raw-first upload -> edit cue 0 -> toggle to Formatted captions works immediately without re-decoding
  const s = mountStudio({ storage, fetchImpl });
  await flush();
  s.els.fmt.value = "raw";
  await s.api.runFile({ name: "raw_first.wav", size: 500, lastModified: 10, type: "audio/wav" }, "raw_first.wav");
  assert.equal(transcribeCount, 1);
  assert.equal(s.api.getState().segments[0].text, "molweni ekapa");
  assert.equal(s.api.getState().segments[1].text, "unjani namhlanje");

  // Editor revises cue 0
  const cue0 = s.getCueTextNodes()[0];
  cue0.textContent = "Molweni nonke eKapa!";
  cue0.dispatch("input");

  // Switch Raw -> Formatted: cue 1 becomes formatted immediately (no re-transcribe prompt!), cue 0 keeps human edit
  s.els.fmt.value = "captions";
  s.els.fmt.onchange();
  assert.equal(transcribeCount, 1);
  assert.equal(s.api.getState().segments[0].text, "Molweni nonke eKapa!");
  assert.equal(s.api.getState().segments[1].text, "Unjani namhlanje?");

  // Copy + SRT + VTT + TXT all include the human correction
  await s.els.copyTxt.onclick();
  assert.equal(s.copied.at(-1), "Molweni nonke eKapa! Unjani namhlanje?");
  s.els.dlSrt.onclick();
  s.els.dlVtt.onclick();
  s.els.dlTxt.onclick();
  for (const dl of s.downloads) {
    assert.match(dl.content, /Molweni nonke eKapa!/);
    assert.match(dl.content, /Unjani namhlanje\?/);
  }

  // 3. Changing style while a transcription is in flight applies the newly selected style upon completion
  s.els.fmt.value = "captions";
  const inFlight = s.api.runFile({ name: "inflight.wav", size: 600, lastModified: 20, type: "audio/wav" }, "inflight.wav");
  s.els.fmt.value = "raw";
  resolveInFlight();
  await inFlight;
  assert.equal(s.api.getState().segments[0].text, "molweni ekapa");

  // 4. Legacy v1 draft (segments have only `text`) preserves text as editor-owned across style switches
  const legacyStorage = makeStorage();
  legacyStorage.setItem("thetha.studio.active.v1", "file:legacy.wav:100:1");
  legacyStorage.setItem("thetha.studio.drafts.v1", JSON.stringify({
    "file:legacy.wav:100:1": {
      key: "file:legacy.wav:100:1",
      baseName: "legacy",
      fileName: "legacy.wav",
      audio_seconds: 4.0,
      segments: [{ index: 1, start: 0, end: 4, text: "Human edited v1 legacy line" }],
      savedAt: 1000,
    },
  }));
  const sLegacy = mountStudio({ storage: legacyStorage, fetchImpl });
  await flush();
  assert.equal(sLegacy.api.getState().segments[0].text, "Human edited v1 legacy line");
  assert.equal(sLegacy.api.getState().segments[0].edited, true);
  sLegacy.els.fmt.value = "raw";
  sLegacy.els.fmt.onchange();
  assert.equal(sLegacy.api.getState().segments[0].text, "Human edited v1 legacy line");

  // 5. Storage quota failure surfaces an explicit error status instead of failing silently
  const fullStorage = {
    getItem: () => null,
    setItem: () => { throw new Error("QuotaExceededError"); },
    removeItem: () => {},
  };
  const sQuota = mountStudio({ storage: fullStorage, fetchImpl });
  await flush();
  await sQuota.api.runFile({ name: "quota.wav", size: 700, lastModified: 30, type: "audio/wav" }, "quota.wav");
  assert.equal(sQuota.els.status.className.includes("err"), true);
  assert.match(sQuota.els.status.textContent, /storage full/i);
});

test("Python studio.wrap_caption and browser studio.html wrapLine have byte-for-byte wrapping parity", () => {
  const s = mountStudio({
    storage: makeStorage(),
    fetchImpl: async () => ({ ok: true, status: 200, json: async () => ["R-0044-int8"] }),
  });
  const cases = [
    "",
    "   ",
    // (a) Restored Nguni hyphens never break mid-token
    "Izaziso zenziwa ngenqwaba yamalwimi njenge-Spanish, isiNgesi, isi-French.",
    "Siya kwi-ANC ngo-2026 e-Kapa ne-Afrika njenge-Spanish.",
    // (b) Punctuation landing at EXACTLY column 42 stays on line 1; column 43 wraps whole word+punct
    "a".repeat(35) + " ekapa.",
    "a".repeat(36) + " ekapa.",
    "a".repeat(41) + ".",
    "a".repeat(42) + ".",
    // (c) Overlong single tokens (> 42 chars) stay intact on their own line
    "Molo " + "ngokungathandabuzekiyo-ngokugqibeleleyo-eKapa." + " enkosi kakhulu.",
    "https://ntlakanipho-thetha.static.hf.space/showcase.html?ref=pilot",
    // Multi-whitespace and tabs
    "Molweni   bahlobo,\tndithetha  isiXhosa   eMzantsi   Afrika.",
  ];

  const pyCode = [
    "import json, os, sys",
    "os.environ['USE_TF'] = '0'",
    "sys.path.insert(0, 'src')",
    "import studio",
    "cases = json.loads(sys.argv[1])",
    "print(json.dumps([studio.wrap_caption(c, width=42) for c in cases]))",
  ].join("; ");

  const pyOut = execFileSync("python", ["-c", pyCode, JSON.stringify(cases)], { encoding: "utf8" });
  const pyWrapped = JSON.parse(pyOut);

  assert.equal(pyWrapped.length, cases.length);
  for (let i = 0; i < cases.length; i++) {
    const jsWrapped = s.api.wrapLine(cases[i], 42);
    assert.equal(jsWrapped, pyWrapped[i], `Python/JS wrap parity mismatch on case ${i}: ${JSON.stringify(cases[i])}`);
    assert.doesNotMatch(jsWrapped, /njenge-\nSpanish/);
  }
  // Explicit assertions on exact col-42 and overlong token behavior
  assert.equal(s.api.wrapLine("a".repeat(35) + " ekapa.", 42), "a".repeat(35) + " ekapa.");
  assert.equal(s.api.wrapLine("a".repeat(36) + " ekapa.", 42), "a".repeat(36) + "\nekapa.");
  assert.equal(
    s.api.wrapLine("Molo " + "x".repeat(50) + " enkosi", 42),
    "Molo\n" + "x".repeat(50) + "\nenkosi",
  );
});
