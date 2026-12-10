// Thetha Nguni v2 (R-0044) + Thetha Studio Launch Demo Video (Vertical 9:16 + Wide 16:9).
// Uses founder's uncut real voice (nguni_v2_voice.wav) and verbatim R-0046 CT2 int8 beam-5 outputs.
import React from "react";
import {
  AbsoluteFill, Audio, Easing, Sequence, interpolate, staticFile, useCurrentFrame,
} from "remotion";
import { Backdrop, C, Center, clamp, FPS, grot, mono, Mono, Orb, pop, serif, Sfx, useL, b } from "./Video";
import nguni from "./nguni_v2.json";

export const NGUNI_BEATS = 62;
export const NGUNI_TOTAL = b(NGUNI_BEATS); // 37.2 s @ 30 fps

const VOICE_START = b(10); // 6.0 s
const VOICE_END = VOICE_START + Math.ceil(nguni.voice_seconds * FPS); // ~26.26 s (~beat 43.8)

const fmtClock = (s: number) => {
  const t = Math.max(0, Math.round(s));
  return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(t % 60).padStart(2, "0")}`;
};

const fmtSrtTime = (s: number) => {
  const ms = Math.max(0, Math.round(s * 1000));
  const m = Math.floor(ms / 60000);
  const sec = Math.floor((ms % 60000) / 1000);
  const rem = ms % 1000;
  return `00:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")},${String(rem).padStart(3, "0")}`;
};

/* ---------- 1 · Cold Hook (Beats 0-4, 0.0-2.4 s) ---------- */
const HookScene: React.FC = () => {
  const f = useCurrentFrame();
  const { tall, u } = useL();
  const fadeOut = interpolate(f, [b(3.6), b(4)], [1, 0], clamp);
  const lines = [
    { text: "3 SA LANGUAGES.", at: 0, color: C.ink },
    { text: "1 OFFLINE MODEL.", at: b(1.1), color: C.ink },
    { text: "ZERO TOGGLES.", at: b(2.2), color: C.glow },
  ];
  const merged = pop(f, b(2.9), 11);
  return (
    <Center style={{ opacity: fadeOut, padding: tall ? `${200 * u}px ${72 * u}px ${320 * u}px` : `${80 * u}px ${110 * u}px` }}>
      <div style={{ display: "flex", flexDirection: tall ? "column" : "row", alignItems: "center", gap: (tall ? 48 : 80) * u }}>
        <Orb size={(tall ? 220 : 280) * u} />
        <div style={{ display: "flex", flexDirection: "column", alignItems: tall ? "center" : "flex-start", gap: 14 * u }}>
          {lines.map((ln, i) => {
            const p = pop(f, ln.at, 10);
            return (
              <div key={i} style={{
                fontFamily: grot, fontSize: (tall ? 82 : 96) * u, lineHeight: 1.02, letterSpacing: "-0.02em",
                color: ln.color, textAlign: tall ? "center" : "left",
                opacity: f >= ln.at ? 1 : 0,
                transform: `scale(${1.24 - 0.24 * p}) translateY(${(1 - p) * 26 * u}px)`,
              }}>
                {ln.text}
              </div>
            );
          })}
          <div style={{ display: "flex", gap: 12 * u, marginTop: 22 * u, alignItems: "center", flexWrap: "wrap", justifyContent: tall ? "center" : "flex-start" }}>
            {["isiXhosa", "isiZulu", "SA English"].map((lang, idx) => {
              const p = pop(f, b(0.4 + idx * 0.4), 12);
              return (
                <div key={lang} style={{
                  fontFamily: mono, fontSize: 22 * u, fontWeight: 600,
                  padding: `${8 * u}px ${18 * u}px`, borderRadius: 999,
                  border: `1.5px solid ${merged > 0.5 ? C.ok : C.line}`,
                  background: merged > 0.5 ? "#6fd0a61c" : "#17130f",
                  color: merged > 0.5 ? C.ok : C.soft,
                  opacity: p, transform: `scale(${0.85 + 0.15 * p})`,
                }}>
                  {lang}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </Center>
  );
};

/* ---------- Shared Studio Chrome Frame ---------- */
const StudioWindow: React.FC<{
  children: React.ReactNode;
  activeTab?: "cues" | "srt";
  statusText: string;
  statusOk?: boolean;
  dlHighlight?: boolean;
  toastText?: string;
}> = ({ children, activeTab = "cues", statusText, statusOk = true, dlHighlight = false, toastText }) => {
  const { tall, u } = useL();
  return (
    <div style={{
      width: "100%", height: "100%",
      background: "#15120e", border: `1.5px solid #2b241c`, borderRadius: 24 * u,
      boxShadow: `0 ${28 * u}px ${80 * u}px #00000099`,
      display: "flex", flexDirection: "column", overflow: "hidden", position: "relative",
    }}>
      {/* Single-line simplified Studio header */}
      <div style={{
        display: "flex", justifyContent: "space-between", alignItems: "center",
        padding: `${16 * u}px ${24 * u}px`, borderBottom: "1px solid #27211a", background: "#110e0b",
      }}>
        <div style={{ display: "flex", alignItems: "baseline", gap: 10 * u }}>
          <span style={{ fontFamily: serif, fontStyle: "italic", fontSize: 38 * u, color: C.ink }}>
            Thetha<span style={{ fontStyle: "normal", color: C.ember }}>.</span>
          </span>
          <span style={{ fontFamily: mono, fontSize: 16 * u, color: C.faint, letterSpacing: "0.08em" }}>Studio</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 10 * u }}>
          <div style={{
            fontFamily: mono, fontSize: 16 * u, fontWeight: 600, color: C.ok,
            padding: `${6 * u}px ${14 * u}px`, borderRadius: 999,
            border: "1px solid #6fd0a644", background: "#6fd0a614",
          }}>
            Thetha Nguni v2 · Offline CPU
          </div>
          {!tall && (
            <div style={{
              fontFamily: mono, fontSize: 15 * u, color: C.soft,
              padding: `${6 * u}px ${14 * u}px`, borderRadius: 999, border: "1px solid #27211a",
            }}>
              Options
            </div>
          )}
        </div>
      </div>

      {/* Main content */}
      <div style={{ flex: 1, display: "flex", flexDirection: "column", padding: `${20 * u}px ${24 * u}px`, gap: 16 * u }}>
        {children}
      </div>

      {/* Clean status & export footer */}
      <div style={{
        display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 * u,
        padding: `${14 * u}px ${24 * u}px`, borderTop: "1px solid #27211a", background: "#110e0b",
      }}>
        <div style={{ fontFamily: mono, fontSize: 15 * u, color: statusOk ? C.ok : C.glow, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
          {statusText}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 * u }}>
          <div style={{
            fontFamily: mono, fontSize: 14 * u, padding: `${6 * u}px ${12 * u}px`, borderRadius: 999,
            border: "1px solid #27211a", color: activeTab === "srt" ? C.ink : C.soft,
            background: activeTab === "srt" ? "#e2732b2a" : "transparent",
          }}>
            {activeTab === "srt" ? "SRT" : "Cues"}
          </div>
          <div style={{
            fontFamily: mono, fontSize: 15 * u, fontWeight: 700,
            padding: `${8 * u}px ${18 * u}px`, borderRadius: 999,
            background: dlHighlight ? C.glow : C.ember, color: "#140b04",
            transform: dlHighlight ? "scale(0.95)" : "scale(1)",
            boxShadow: dlHighlight ? `0 0 ${24 * u}px #ffb06788` : "none",
          }}>
            Download .srt
          </div>
        </div>
      </div>

      {toastText && (
        <div style={{
          position: "absolute", right: 24 * u, bottom: 76 * u,
          display: "inline-flex", alignItems: "center", gap: 8 * u,
          fontFamily: mono, fontSize: 16 * u, fontWeight: 700, color: "#0b1a13",
          background: C.ok, padding: `${10 * u}px ${18 * u}px`, borderRadius: 12 * u,
          boxShadow: `0 ${12 * u}px ${30 * u}px #00000088`,
        }}>
          <svg width={16 * u} height={16 * u} viewBox="0 0 16 16" fill="none">
            <path d="M3 8.5L6.5 12L13 4.5" stroke="#0b1a13" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <span>{toastText}</span>
        </div>
      )}
    </div>
  );
};

/* ---------- 2 · Upload & Process in Studio (Beats 4-10, 2.4-6.0 s) ---------- */
const UploadScene: React.FC = () => {
  const f = useCurrentFrame(); // local 0..108
  const { tall, u } = useL();
  const winIn = pop(f, 0, 13);
  const dropProgress = interpolate(f, [10, 34], [0, 1], { ...clamp, easing: Easing.out(Easing.cubic) });
  const dropped = f >= 34;
  const procPct = interpolate(f, [38, 94], [0, 100], { ...clamp, easing: Easing.inOut(Easing.quad) });
  const done = f >= 94;

  const pad = tall ? `${180 * u}px ${56 * u}px ${300 * u}px` : `${64 * u}px ${120 * u}px ${74 * u}px`;
  return (
    <AbsoluteFill style={{ padding: pad, opacity: winIn, transform: `scale(${0.95 + 0.05 * winIn})` }}>
      <StudioWindow
        statusText={done ? "Done · 21.5s audio · 3 timestamped cues" : dropped ? `Transcribing Recording_thetha.m4a · ${Math.round(procPct)}%` : "Ready · R-0044-int8 loaded"}
        statusOk={done}
      >
        <div style={{ flex: 1, display: "flex", flexDirection: "column", justifyContent: "center", alignItems: "center", gap: 22 * u }}>
          <div style={{
            width: "100%", maxWidth: 680 * u, padding: `${38 * u}px ${28 * u}px`,
            borderRadius: 18 * u,
            border: `2px dashed ${dropped ? C.ember : "#e2732b55"}`,
            background: dropped ? "#e2732b16" : "#e2732b08",
            textAlign: "center", position: "relative",
          }}>
            <div style={{ fontFamily: serif, fontStyle: "italic", fontSize: (tall ? 46 : 50) * u, color: C.ink }}>
              {done ? "3 timestamped cues ready" : dropped ? "Processing offline on CPU…" : "Drop audio or video"}
            </div>
            <div style={{ fontFamily: mono, fontSize: 17 * u, color: C.soft, marginTop: 8 * u }}>
              WhatsApp · MP4 · MP3 · M4A · WAV
            </div>

            {/* Flying file pill */}
            <div style={{
              margin: `${24 * u}px auto 0`, display: "inline-flex", alignItems: "center", gap: 12 * u,
              padding: `${12 * u}px ${22 * u}px`, borderRadius: 14 * u,
              background: "#211c16", border: `1.5px solid ${done ? C.ok : C.glow}`,
              fontFamily: mono, fontSize: 19 * u, color: C.ink,
              transform: `translate(${(1 - dropProgress) * 180 * u}px, ${(1 - dropProgress) * -140 * u}px) scale(${1.08 - 0.08 * dropProgress})`,
              boxShadow: `0 ${14 * u}px ${32 * u}px #00000080`,
            }}>
              <span style={{ width: 10 * u, height: 10 * u, borderRadius: "50%", background: done ? C.ok : C.glow, display: "inline-block" }} />
              <span>Recording_thetha.m4a</span>
              <span style={{ color: C.soft }}>21.5s</span>
            </div>

            {/* Progress bar */}
            {dropped && (
              <div style={{ marginTop: 26 * u, width: "100%", textAlign: "left" }}>
                <div style={{ height: 10 * u, borderRadius: 999, background: "#0d0b09", overflow: "hidden" }}>
                  <div style={{
                    height: "100%", width: `${procPct}%`, borderRadius: 999,
                    background: done ? C.ok : `linear-gradient(90deg, ${C.ember}, ${C.glow})`,
                  }} />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", gap: 16 * u, fontFamily: mono, fontSize: 14 * u, color: C.soft, marginTop: 10 * u }}>
                  <span style={{ whiteSpace: "nowrap" }}>{done ? "Silero VAD + R-0044 int8 (beam 5)" : "ffmpeg · VAD · R-0044 int8"}</span>
                  <span style={{ whiteSpace: "nowrap" }}>wait shortened · actual 20.3s</span>
                </div>
              </div>
            )}
          </div>

          <div style={{ fontFamily: mono, fontSize: 16 * u, color: C.faint, textAlign: "center" }}>
            100% offline on laptop CPU · ~775 MB int8 · zero cloud upload
          </div>
        </div>
      </StudioWindow>
    </AbsoluteFill>
  );
};

/* ---------- 3 · Live Studio Playback & Timestamped Captions (Beats 10-44, 6.0-26.4 s) ---------- */
const PlaybackScene: React.FC = () => {
  const f = useCurrentFrame(); // local 0..612
  const { tall, u } = useL();
  const tSec = f / FPS;
  const pct = Math.min(1, Math.max(0, tSec / nguni.voice_seconds));
  const envIdx = Math.min(nguni.level.length - 1, Math.floor(f));
  const vol = nguni.level[envIdx] ?? 0.1;

  // Which cue is active or most recently spoken?
  let activeCueIdx = 0;
  for (let i = 0; i < nguni.cues.length; i++) {
    if (tSec >= nguni.cues[i].start - 0.15) activeCueIdx = i;
  }
  const activeCue = nguni.cues[activeCueIdx];
  const pad = tall ? `${168 * u}px ${52 * u}px ${290 * u}px` : `${56 * u}px ${100 * u}px ${66 * u}px`;

  return (
    <AbsoluteFill style={{ padding: pad }}>
      <StudioWindow
        statusText={`Playing · Audio 21.5s · Compute 20.3s · 3 cues`}
        statusOk
      >
        {/* Top live player + 120-bar waveform */}
        <div style={{
          background: "#1c1712", border: "1px solid #2b241c", borderRadius: 16 * u,
          padding: `${14 * u}px ${18 * u}px`, display: "flex", flexDirection: "column", gap: 10 * u,
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 * u }}>
            <div style={{ display: "flex", alignItems: "center", gap: 12 * u }}>
              <div style={{
                width: 34 * u, height: 34 * u, borderRadius: "50%", background: C.ember, color: "#140b04",
                display: "flex", alignItems: "center", justifyContent: "center",
                boxShadow: `0 0 ${(10 + vol * 18) * u}px #e2732b99`,
              }}>
                <svg width={13 * u} height={14 * u} viewBox="0 0 13 14" fill="none">
                  <rect x="1.5" y="1" width="3.5" height="12" rx="1" fill="#140b04" />
                  <rect x="8" y="1" width="3.5" height="12" rx="1" fill="#140b04" />
                </svg>
              </div>
              <div style={{ fontFamily: mono, fontSize: 17 * u, color: C.ink, fontWeight: 600 }}>
                {fmtClock(tSec + nguni.trim_start)} <span style={{ color: C.faint }}>/ {fmtClock(nguni.orig_seconds)}</span>
              </div>
            </div>
            <div style={{
              fontFamily: mono, fontSize: 16 * u, fontWeight: 700,
              padding: `${5 * u}px ${14 * u}px`, borderRadius: 999,
              background: "#e2732b26", border: `1px solid ${C.ember}`, color: C.glow,
            }}>
              Speaking: {activeCue.lang} · 1 unified tag
            </div>
          </div>

          {/* 120-bar real waveform */}
          <div style={{ display: "flex", alignItems: "center", gap: 2.5 * u, height: (tall ? 68 : 48) * u }}>
            {nguni.bars.map((v, i) => {
              const barPct = i / nguni.bars.length;
              const played = barPct <= pct;
              return (
                <div key={i} style={{
                  flex: 1, height: `${Math.max(12, v * 100)}%`, borderRadius: 999,
                  background: played ? (barPct > pct - 0.03 ? C.glow : C.ember) : "#342c22",
                }} />
              );
            })}
          </div>
        </div>

        {/* 3 Real Timestamped Studio Cue Cards */}
        <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: (tall ? 20 : 12) * u, justifyContent: "center" }}>
          {nguni.cues.map((cue, idx) => {
            const isSpeaking = tSec >= cue.start - 0.1 && tSec <= cue.end + 0.35;
            const isRevealed = tSec >= cue.start - 0.2;
            const isPast = tSec > cue.end + 0.35;
            return (
              <div key={cue.index} style={{
                display: "grid", gridTemplateColumns: `${(tall ? 136 : 148) * u}px 1fr`,
                gap: 16 * u, alignItems: "start",
                padding: `${(tall ? 24 : 16) * u}px ${22 * u}px`, borderRadius: 16 * u,
                background: isSpeaking ? "#241c14" : "#1b1611",
                border: `1.5px solid ${isSpeaking ? C.ember : isPast ? "#6fd0a644" : "#27211a"}`,
                opacity: isRevealed ? 1 : 0.35,
                transform: isSpeaking ? "scale(1.01)" : "scale(1)",
                transition: "transform 0.1s",
              }}>
                <div>
                  <div style={{ fontFamily: mono, fontSize: (tall ? 17 : 18) * u, fontWeight: 700, color: isSpeaking ? C.glow : C.soft }}>
                    {fmtClock(cue.orig_start)}–{fmtClock(cue.orig_end)}
                  </div>
                  <div style={{
                    display: "inline-block", marginTop: 6 * u,
                    fontFamily: mono, fontSize: 13 * u, fontWeight: 600,
                    padding: `${2 * u}px ${9 * u}px`, borderRadius: 999,
                    background: isSpeaking ? "#e2732b24" : "#27211a",
                    color: isSpeaking ? C.glow : C.soft,
                  }}>
                    {cue.lang}
                  </div>
                </div>
                <div style={{ fontFamily: serif, fontSize: (tall ? 46 : 40) * u, lineHeight: 1.25, color: C.ink }}>
                  {!isRevealed ? (
                    <span style={{ fontFamily: mono, fontSize: 18 * u, color: C.faint }}>waiting…</span>
                  ) : (
                    cue.words.map((w, wi) => {
                      const shown = tSec >= w.t0;
                      const lit = tSec >= w.t0 && tSec <= w.t1 + 0.18;
                      return (
                        <span key={wi} style={{
                          display: "inline-block", marginRight: 10 * u,
                          opacity: shown ? 1 : 0.18,
                          color: lit ? C.glow : C.ink,
                          transform: shown ? "translateY(0)" : `translateY(${6 * u}px)`,
                        }}>
                          {w.w}
                        </span>
                      );
                    })
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Compact, honest Stock Whisper contrast strip underneath */}
        <div style={{
          padding: `${12 * u}px ${18 * u}px`, borderRadius: 14 * u,
          background: "#1a1110", border: "1px solid #ff6b5744",
          display: "flex", flexDirection: tall ? "column" : "row",
          justifyContent: "space-between", alignItems: tall ? "flex-start" : "center", gap: 8 * u,
        }}>
          <div style={{ fontFamily: mono, fontSize: 14 * u, color: C.err, fontWeight: 600, whiteSpace: "nowrap" }}>
            Stock Whisper Medium (auto → sw) heard:
          </div>
          <div style={{ fontFamily: mono, fontSize: (tall ? 20 : 19) * u, color: "#f3c7c0", textDecoration: activeCueIdx < 2 ? "underline wavy #ff6b57" : "none", textUnderlineOffset: 4 * u }}>
            “{activeCue.stock_auto}”
          </div>
        </div>

        <div style={{ fontFamily: mono, fontSize: 13.5 * u, color: C.faint, textAlign: "center" }}>
          Ntlakanipho’s voice · one take · same audio &amp; VAD cues · raw CT2 int8 beam-5 outputs · 1 speaker, 1 example
        </div>
      </StudioWindow>
    </AbsoluteFill>
  );
};

/* ---------- 4 · 2-Second Inline Studio Edit & .srt Export (Beats 44-52, 26.4-31.2 s) ---------- */
const EditAndExportScene: React.FC = () => {
  const f = useCurrentFrame(); // local 0..144
  const { tall, u } = useL();
  // 0..76: inline edit Cue 2 ("sandibona ndisathesta" -> "sanibona ngisatesta")
  // 76..118: flip tab to SRT preview
  // 118..144: click Download .srt -> toast
  const showSrt = f >= 78;
  const clicked = f >= 108;

  const oldPrefix = "sandibona ndisathesta";
  const newPrefix = "sanibona ngisatesta";
  const editText = f < 14 ? oldPrefix
    : f < 36 ? oldPrefix.slice(0, Math.max(0, Math.round(interpolate(f, [14, 36], [oldPrefix.length, 0], clamp))))
    : newPrefix.slice(0, Math.min(newPrefix.length, Math.round(interpolate(f, [36, 66], [0, newPrefix.length], clamp))));
  const editDone = f >= 66;

  const srtPreview = nguni.cues.map((c, i) =>
    `${i + 1}\n${fmtSrtTime(c.orig_start)} --> ${fmtSrtTime(c.orig_end)}\n${c.thetha_edited}`
  ).join("\n\n");

  const pad = tall ? `${180 * u}px ${54 * u}px ${300 * u}px` : `${64 * u}px ${110 * u}px ${72 * u}px`;
  return (
    <AbsoluteFill style={{ padding: pad }}>
      <StudioWindow
        activeTab={showSrt ? "srt" : "cues"}
        statusText={clicked ? "Exported offline · 775 MB CPU · 0.85× RT (R-0045)" : showSrt ? "SRT timed subtitles ready for CapCut / YouTube / Premiere" : "Click any line to fix a word inline before exporting"}
        statusOk={clicked || editDone}
        dlHighlight={f >= 106 && f <= 122}
        toastText={clicked ? "Recording_thetha.srt saved offline" : undefined}
      >
        {!showSrt ? (
          <div style={{ flex: 1, display: "flex", flexDirection: "column", justifyContent: "center", gap: 18 * u }}>
            <div style={{ fontFamily: mono, fontSize: 16 * u, color: C.glow, letterSpacing: "0.08em", textTransform: "uppercase" }}>
              2-second human polish · Cue 2 (isiZulu)
            </div>
            <div style={{
              padding: `${26 * u}px ${24 * u}px`, borderRadius: 18 * u,
              background: "#231c15", border: `2px solid ${editDone ? C.ok : C.ember}`,
              display: "flex", flexDirection: "column", gap: 12 * u,
            }}>
              <div style={{ fontFamily: mono, fontSize: 18 * u, fontWeight: 700, color: C.glow }}>00:08 – 00:14 · isiZulu</div>
              <div style={{ fontFamily: serif, fontSize: (tall ? 54 : 52) * u, lineHeight: 1.25, color: C.ink }}>
                <span style={{ color: editDone ? C.ok : C.glow }}>{editText}</span>
                {!editDone && <span style={{ display: "inline-block", width: 3 * u, height: 46 * u, background: C.glow, verticalAlign: "middle", marginLeft: 3 * u, opacity: f % 10 < 6 ? 1 : 0 }} />}
                <span> le model</span>
              </div>
              <div style={{ fontFamily: mono, fontSize: 16 * u, color: editDone ? C.ok : C.soft }}>
                {editDone ? "Saved locally · 2 letters fixed inline" : "Fixing sandibona ndisathesta -> sanibona ngisatesta…"}
              </div>
            </div>
          </div>
        ) : (
          <div style={{ flex: 1, display: "flex", flexDirection: "column", justifyContent: "center", gap: 14 * u }}>
            <div style={{ fontFamily: mono, fontSize: 16 * u, color: C.ok, letterSpacing: "0.08em", textTransform: "uppercase" }}>
              SRT Export · Ready for CapCut, Premiere &amp; Broadcast
            </div>
            <pre style={{
              margin: 0, padding: `${22 * u}px ${24 * u}px`, borderRadius: 16 * u,
              background: "#1c1712", border: "1px solid #2b241c",
              fontFamily: mono, fontSize: (tall ? 21 : 22) * u, lineHeight: 1.55,
              color: C.ink, whiteSpace: "pre-wrap",
            }}>
              {srtPreview}
            </pre>
            <div style={{ fontFamily: mono, fontSize: 16 * u, color: C.soft }}>
              Verified on laptop CPU: 15-min audio → 143 timed cues in 12m 48s (0.85× RT · R-0045)
            </div>
          </div>
        )}
      </StudioWindow>
    </AbsoluteFill>
  );
};

/* ---------- 5 · Verified Scoreboard Slam + End Card (Beats 52-62, 31.2-37.2 s) ---------- */
const ScoreboardAndOutro: React.FC = () => {
  const f = useCurrentFrame(); // local 0..180
  const { tall, u } = useL();
  const showOutro = f >= b(5); // beat 57

  if (!showOutro) {
    const p1 = pop(f, 0, 12);
    const p2 = pop(f, b(1.5), 12);
    const fadeOut = interpolate(f, [b(4.6), b(5)], [1, 0], clamp);
    const cards = [
      {
        title: "FLEURS isiZulu · 822 unseen clips (WER)",
        oursLabel: "Thetha Nguni v2 (769M)", oursVal: "23.57%", oursPct: 78,
        metaLabel: "Meta Omnilingual 1B", metaVal: "28.71%", metaPct: 96,
        note: "5.14 WER pts lower (95% CI: 4.12–6.26 · R-0044 vs R-0042)", p: p1,
      },
      {
        title: "Swivuriso isiXhosa · 2,145 clips (CER)",
        oursLabel: "Thetha Nguni v2 (769M)", oursVal: "2.95%", oursPct: 58,
        metaLabel: "Meta Omnilingual 1B", metaVal: "4.74%", metaPct: 94,
        note: "First < 3% CER in project (unscripted 2.7% · R-0044 vs R-0034)", p: p2,
      },
    ];
    return (
      <Center style={{ opacity: fadeOut, padding: tall ? `${180 * u}px ${62 * u}px ${300 * u}px` : `${70 * u}px ${110 * u}px` }}>
        <div style={{ width: "100%", display: "flex", flexDirection: "column", gap: 22 * u }}>
          <Mono u={u} size={20} color={C.glow} style={{ textAlign: "center" }}>
            Verified Held-Out Benchmarks · Run R-0044 · Lower Is Better
          </Mono>
          <div style={{ display: "grid", gridTemplateColumns: tall ? "1fr" : "1fr 1fr", gap: 22 * u }}>
            {cards.map((c, idx) => (
              <div key={idx} style={{
                background: "#17130f", border: "1.5px solid #2b241c", borderRadius: 20 * u,
                padding: `${26 * u}px ${26 * u}px`, opacity: c.p, transform: `translateY(${(1 - c.p) * 24 * u}px)`,
              }}>
                <div style={{ fontFamily: mono, fontSize: 18 * u, color: C.soft, marginBottom: 18 * u }}>{c.title}</div>
                <div style={{ display: "flex", justifyContent: "space-between", fontFamily: mono, fontSize: 22 * u, fontWeight: 700, color: C.ok, marginBottom: 8 * u }}>
                  <span>{c.oursLabel}</span><span>{c.oursVal}</span>
                </div>
                <div style={{ height: 14 * u, borderRadius: 999, background: "#0d0b09", overflow: "hidden", marginBottom: 18 * u }}>
                  <div style={{ height: "100%", width: `${c.oursPct * c.p}%`, background: C.ok, borderRadius: 999 }} />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontFamily: mono, fontSize: 20 * u, color: C.soft, marginBottom: 8 * u }}>
                  <span>{c.metaLabel}</span><span>{c.metaVal}</span>
                </div>
                <div style={{ height: 14 * u, borderRadius: 999, background: "#0d0b09", overflow: "hidden", marginBottom: 16 * u }}>
                  <div style={{ height: "100%", width: `${c.metaPct * c.p}%`, background: "#6db2ff", borderRadius: 999 }} />
                </div>
                <div style={{ fontFamily: mono, fontSize: 15 * u, color: C.faint }}>{c.note}</div>
              </div>
            ))}
          </div>
          <div style={{ fontFamily: mono, fontSize: 16 * u, color: C.soft, textAlign: "center" }}>
            Open CC BY 4.0 weights (ASR-only) · Honest mixed-TV gap: Soapies 61.45% WER (Meta 77.67%)
          </div>
        </div>
      </Center>
    );
  }

  // Final End Card (Beats 57-62)
  const fEnd = f - b(5);
  const p = pop(fEnd, 0, 11);
  const burst = interpolate(fEnd, [0, 24], [0, 1], clamp);
  return (
    <Center style={{ padding: tall ? `${180 * u}px ${62 * u}px ${320 * u}px` : `${80 * u}px ${100 * u}px` }}>
      <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 20 * u, opacity: p, transform: `scale(${0.92 + 0.08 * p})` }}>
        <Orb size={(tall ? 210 : 220) * u} burst={burst} />
        <div style={{ fontFamily: serif, fontStyle: "italic", fontSize: (tall ? 124 : 132) * u, lineHeight: 0.95, color: C.ink }}>
          Thetha<span style={{ fontStyle: "normal", color: C.ember }}>.</span>
        </div>
        <div style={{ fontFamily: mono, fontSize: (tall ? 24 : 26) * u, color: C.soft, letterSpacing: "0.14em", textTransform: "uppercase" }}>
          isiXhosa · isiZulu · SA English
        </div>
        <div style={{
          marginTop: 10 * u, padding: `${14 * u}px ${26 * u}px`, borderRadius: 999,
          background: "#e2732b24", border: `1.5px solid ${C.glow}`,
          fontFamily: mono, fontSize: (tall ? 22 : 25) * u, fontWeight: 700, color: C.glow,
          textAlign: "center",
        }}>
          ntlakanipho-thetha.static.hf.space/showcase.html
        </div>
        <div style={{ fontFamily: mono, fontSize: 17 * u, color: C.faint, textAlign: "center", marginTop: 6 * u }}>
          Hear 10s on your phone · Built at CPUT · HF: Ntlakanipho/thetha-nguni-medium
        </div>
      </div>
    </Center>
  );
};

/* ---------- Master Composition ---------- */
export const NguniV2: React.FC<{ music?: boolean }> = ({ music = true }) => {
  const f = useCurrentFrame();
  const inVoice = f >= VOICE_START && f <= VOICE_END;
  const musicVol = (frame: number) => {
    if (frame >= VOICE_START - 6 && frame <= VOICE_END + 6) return 0.16; // duck clean under founder's voice
    return 0.78;
  };
  const heat = inVoice ? 0.85 : 1.0;

  return (
    <AbsoluteFill>
      <Backdrop heat={heat} />
      {music && <Audio src={staticFile("music_nguni_v2.wav")} volume={musicVol} />}

      {/* Founder's uncut voice plays cleanly during Scene 3 */}
      <Sequence from={VOICE_START} durationInFrames={VOICE_END - VOICE_START + 6}>
        <Audio src={staticFile("nguni_v2_voice.wav")} volume={1.0} />
      </Sequence>

      {/* Subtle word-reveal ticks on Cue starts + mechanical typing SFX during Scene 4 edit */}
      {nguni.cues.map((c, idx) => (
        <Sfx key={idx} at={VOICE_START + Math.round(c.start * FPS)} src="tick.wav" v={0.18} />
      ))}
      {[16, 21, 26, 31].map((df, i) => (
        <Sfx key={`b${i}`} at={b(44) + df} src="key_back.wav" v={0.35} />
      ))}
      {[38, 42, 46, 50, 54, 58, 62, 66].map((df, i) => (
        <Sfx key={`k${i}`} at={b(44) + df} src={`key${i % 4}.wav`} v={0.38} />
      ))}
      <Sfx at={b(44) + 108} src="tick.wav" v={0.45} />

      <Sequence from={0} durationInFrames={b(4)}><HookScene /></Sequence>
      <Sequence from={b(4)} durationInFrames={b(6)}><UploadScene /></Sequence>
      <Sequence from={b(10)} durationInFrames={b(34)}><PlaybackScene /></Sequence>
      <Sequence from={b(44)} durationInFrames={b(8)}><EditAndExportScene /></Sequence>
      <Sequence from={b(52)} durationInFrames={b(10)}><ScoreboardAndOutro /></Sequence>
    </AbsoluteFill>
  );
};
