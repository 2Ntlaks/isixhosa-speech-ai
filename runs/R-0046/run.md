# R-0046 · Founder Launch Take Comparison (`R-0044-int8` vs Stock `openai/whisper-medium`)

Pre-registered launch-day comparison (2026-12-10, following Astra's fair-comparison protocol):

- **Input:** Founder's single uncut mixed `isiXhosa + isiZulu + SA English` voice recording (`Recording thetha.m4a`, decoded to 16 kHz mono WAV).
- **Exact matched conditions:** Same audio, identical Silero VAD cue boundaries (`max_segment_s=8.0`, `max_gap_s=1.2`), same laptop CPU (`CT2_USE_MKL=0`, 8 threads), CTranslate2 `int8`, `beam_size=5`, `temperature=[0.0, 0.2, 0.4, 0.6]`, `compression_ratio_threshold=2.4`, `condition_on_previous_text=False`, no hints.
- **Arms:**
  1. **Thetha Nguni v2 (`R-0044-int8`)**: exact **Thetha Studio** pipeline (`unified <|sw|>`).
  2. **Stock `openai/whisper-medium` (`auto` — headline baseline)**: detect language once on full audio, decode every cue with detected language.
  3. **Stock `openai/whisper-medium` (`<|sw|>` — same-prompt control)**: forced Swahili tag matching Thetha's prompt.
- **Rule:** Preserve raw transcripts honestly (zero cherry-picking; founder provides verbatim ground-truth reference).

## Outcome (2026-12-10)

- **Source audio:** `Recording thetha.m4a` (`21.46 s`, `SHA256: eb0e4b8263e7a149b593826dee47d731323bb534aa708721568f766f6af648d3`), decoded after fixing non-faststart `.m4a`/`.mp4` temp-file seeking in `src/live.py:decode()`.
- **Identical Silero VAD cues (`3` cues):**
  - Cue 1 (`00:01.71 – 00:06.03`, isiXhosa)
  - Cue 2 (`00:08.05 – 00:13.58`, isiZulu)
  - Cue 3 (`00:15.50 – 00:21.46`, SA English)

| Cue | Founder Reference | Thetha Nguni v2 (`R-0044-int8`, `20.08 s` compute / `20.31 s` total, `0` fallbacks) | Stock `openai/whisper-medium` (`auto -> sw`, `p=0.634`, `22.10 s`; identical under forced `<\|sw\|>`) |
|---|---|---|---|
| 1 (`isiXhosa`) | `Molweni ndisa testa le model` | `molweni ndisathesta le model` | `mulueni disatesta le modelo.` |
| 2 (`isiZulu`) | `Sanibona ngisa testa le model` | `sandibona ndisathesta le model` *(2-letter Studio inline edit -> `sanibona ngisatesta le model`)* | `Sanbona Nisatesta Lemodene` |
| 3 (`SA English`) | `Hello there, I am still trying to test this model` | `hello there i am still trying to test this model` | `Hello there, I am still trying to test this model.` |

## AWS Launch Video Render (`cloud/render_video.sh`)

- **Creative spec:** Option A (Thetha Nguni v2 + Thetha Studio upload -> offline processing -> live playback with 120-bar waveform & 3 timestamped cues + compact Stock Whisper contrast strip underneath -> 2-second inline edit & `.srt` export -> verified `R-0044` Scoreboard vs Meta 1B & `showcase.html` end card), `37.2 s` (`62` beats @ `100 BPM`, `30 fps`).
- **Pass 1 (`render-nguni-v2`, `i-04abeff2907160303`, `c7i.4xlarge`, Ubuntu 24.04 AMI `ami-0f3cf53976cd62294`, `~2.5 min`, `~$0.04`):** Rendered cleanly, but visual PNG QA caught Linux JetBrains Mono missing-glyph boxes on `✓` and `❚❚` plus a 2-line wrap on the upload progress bar caption.
- **Final Pass (`render-nguni-v2-final`, `i-053fbab29d174d0c6`, `c7i.4xlarge`, Ubuntu 24.04, `~2.5 min`, `~$0.04`):** Fixed with inline SVGs + tightened single-line progress label + larger Vertical cues. Visually verified 6 updated PNG check frames across both orientations (`0` missing glyphs, `0` clipping).
- **Verified final outputs (`release/video/out/`, gitignored):**
  - `thetha-nguni-v2-vertical.mp4`: `1080x1920`, `30 fps`, `h264`, `aac` `48 kHz`, `37.21 s`, `13 MB` (TikTok / Reels / WhatsApp Status).
  - `thetha-nguni-v2-wide.mp4`: `1920x1080`, `30 fps`, `h264`, `aac` `48 kHz`, `37.21 s`, `12 MB` (X / LinkedIn).
- **Total AWS spend:** `~$0.08` across both `c7i.4xlarge` passes (`0` EC2 instances running after completion).
