<!-- Ready-to-send outreach templates and launch copy for Ntlakanipho Mgaguli.
     Attach or link docs/founding-pilot-brief.md when sending the institutional emails. -->

# Thetha (`R-0044`) — Institutional Outreach & Public Launch Kit

**Sender:** Ntlakanipho Mgaguli (Final-Year Computer Engineering, CPUT Bellville · `ntlakaniphomgaguli210@gmail.com`)  
**Attachment for institutional emails:** `docs/founding-pilot-brief.md` (*Proposed R100,000 Six-Week Founding Pilot*)

---

## Email 1: Bush Radio (Cape Town) — Producer / Programme Manager

**Subject:** Offline isiXhosa + English caption test for Bush Radio (+ station-led MDDA pilot idea)

Good day [Name / Bush Radio Programme Team],

My name is Ntlakanipho Mgaguli. I am a final-year Computer Engineering student at CPUT Bellville, and over the past two months I have been training an open speech-to-text system called **Thetha** for South African speech.

Our latest model (`R-0044`, **Thetha Nguni Medium**) transcribes **isiXhosa, isiZulu, and South African English together** without needing a language switch, and runs offline on an ordinary laptop CPU inside a local caption editor (**Thetha Studio**) that exports timed `.srt` and `.txt` files—so audio never has to be uploaded to a foreign cloud service.

I want to be straightforward about both what works today and what still breaks:
- **Clean everyday speech works well:** On 2,145 held-out everyday isiXhosa clips (`Swivuriso`), Thetha gets **2.95% character error rate (CER) / 14.20% word error rate (WER)**, and on 822 unseen isiZulu clips (`FLEURS zu_za`) **4.93% CER / 23.57% WER** (ahead of Meta's 1B model at `5.22% / 28.71%`).
- **Fast, noisy code-switching is still hard:** On 391 code-switched South African TV dialogue clips (`Soapies`, never trained on), word error rate is still **61.45%** (`25.84%` CER, vs Meta 1B at `77.67% / 40.79%`).

Closing that broadcast gap requires paying local bilingual editors to work on real Cape Town radio speech rather than clean studio read-speech.

**Two practical steps I would love to explore with Bush Radio:**
1. **Free offline test first:** Send me one 5–10 minute aired isiXhosa or mixed isiXhosa–English talk segment. I will process it locally offline (nothing stored, shared, or trained on) and return the timed `.srt` and `.txt` draft so a producer can judge whether editing it is faster than typing from scratch.
2. **Co-build a station-led MDDA founding pilot:** If the workflow helps, I am proposing a **six-week founding pilot (indicative R100,000 budget, subject to costing with Bush Radio and CPUT)** around **1 nominated recurring segment + 1 paid bilingual editor**. It uses three separate written permissions (captioning, optional ASR training, and optional public release—strictly speech-to-text only, never voice cloning or TTS) and tracks one practical number: **editor minutes per finished broadcast minute** compared to your normal workflow.

I have attached the 1-page pilot brief. You can also hear and inspect the work in 10 seconds here:
- 10-second Showcase: https://ntlakanipho-thetha.static.hf.space/showcase.html
- SA Speech Scoreboard: https://ntlakanipho-thetha.static.hf.space/scoreboard.html
- Phone Browser Demo (`R-0039` isiXhosa small): https://ntlakanipho-thetha.static.hf.space/index.html

Would you have 15 minutes next week—or a short aired clip you would like me to test first?

Kind regards,  
**Ntlakanipho Mgaguli**  
Final-Year Computer Engineering, CPUT Bellville  
`ntlakaniphomgaguli210@gmail.com` · https://github.com/2Ntlaks/isixhosa-speech-ai

---

## Email 2: CPUT Supervisor & Technology Transfer Office (TTO)

**Subject:** CPUT Computer Engineering project milestone (`Thetha R-0044`) — TIA Seed Fund & CHPC compute enquiry

Dear [Supervisor Name] and the CPUT Technology Transfer Office team,

I am writing to share a verified technical milestone on **Thetha**, my open South African speech recognition project at CPUT Bellville, and to ask for your guidance on two practical next steps: **TIA University Seed Fund** alignment and **CHPC** GPU access.

**What is verified and live today (`R-0044`, "Thetha Nguni v2"):**
- **Single 769M checkpoint for isiXhosa, isiZulu & SA English:** Fine-tuned from `openai/whisper-medium` across 44 logged, reproducible runs (full code, run configs, and offline **Thetha Studio** caption editor at https://github.com/2Ntlaks/isixhosa-speech-ai; CC BY 4.0 weights at https://huggingface.co/Ntlakanipho/thetha-nguni-medium).
- **Benchmark proof (GPU `fp16`, beam 5 + loop guard, unified `<|sw|>`):**
  - `FLEURS zu_za` (822 eligible `<= 30 s` unseen isiZulu clips): **23.57% WER / 4.93% CER** vs **28.71% / 5.22%** for Meta Omnilingual CTC 1B v2 (`bf16` greedy, `R-0042`) — **5.14 WER points lower** (`95% CI: 4.12–6.26`, 5,000-resample paired bootstrap over 342 sentence IDs, `seed=1`) and **0.29 CER points lower** (`95% CI: 0.05–0.54`).
  - `Swivuriso xho` (2,145 clips): **2.95% CER / 14.20% WER**; `FLEURS xh_za` (1,034 clips): **5.11% / 25.75%**; `Swivuriso zul` (1,628 clips): **3.80% / 18.25%**.
  - **Capital efficiency:** Achieved with about **$29.33 in AWS spend** for this experimental campaign (`R-0041`–`R-0044`), building on pretrained Whisper, earlier Thetha runs, and open corpora (CSIR Meraka/NWU NCHLT via SADiLaR, UP DSFSI African Next Voices, and Google FLEURS).
- **Applied R&D & commercialisation thesis:** While clean single-speaker Nguni speech is now down to `~3%–5%` CER and runs offline in 8-bit CPU mode (`~775 MB`), noisy code-switched broadcast dialogue (`Soapies` test set, 391 clips, never trained on) still sits at **61.45% WER / 25.84% CER** (vs Meta 1B `77.67% / 40.79%`).

I have drafted the attached 1-page brief for a **Proposed R100,000 Six-Week Founding Pilot** (1 recurring broadcast/civic programme + 1 paid bilingual editor, measuring **editor minutes per finished broadcast minute** under strict separate permissions for captioning, training, and public release, and honouring upstream African Next Voices ASR-only / no-TTS rules).

**Three questions I would appreciate 15 minutes to review with you:**
1. **TIA University Seed Fund:** Does this six-week validation pilot fit CPUT's TIA Seed Fund pipeline, and how should we structure formal CPUT costing, contributor stipends, and ethics/governance review alongside our open-weight CC BY 4.0 commitments?
2. **CHPC GPU Allocation:** Could [Supervisor Name / Department] endorse a student/research CHPC GPU allocation for follow-on domain adaptation runs, so any seed funding stays focused on paying bilingual editors and local speakers rather than cloud GPUs?
3. **Host Partner Contracting:** What standard agreement template does TTO recommend before approaching a local broadcast or civic partner (such as Bush Radio or PMG)?

Live verification links:
- 10-second Showcase: https://ntlakanipho-thetha.static.hf.space/showcase.html
- Full Scoreboard: https://ntlakanipho-thetha.static.hf.space/scoreboard.html

Thank you for your time and guidance.

Kind regards,  
**Ntlakanipho Mgaguli**  
Final-Year Computer Engineering (Student No. [Insert Student Number]), CPUT Bellville  
`ntlakaniphomgaguli210@gmail.com`

---

## Email 3: SADiLaR & Masakhane African Languages Hub

**Subject:** Open Nguni + SA English Whisper results (`R-0044`) & consented SA code-switching corpus/pilot enquiry

Dear SADiLaR and Masakhane African Languages Hub colleagues,

First, thank you for distributing and stewarding the open datasets that made this work possible. I am a final-year Computer Engineering student at CPUT Bellville, and I wanted to share reproducible results from **Thetha** (`R-0044`), built directly on SADiLaR-hosted **NCHLT** (`xho`, `zul`, `eng`, CSIR Meraka & NWU), **South Africa African Next Voices / Swivuriso** (UP DSFSI), and **Google FLEURS**, with **Soapies** (van der Westhuizen & Niesler, 2018) held strictly as a never-trained-on evaluation set.

**What we verified in `R-0044` ("Thetha Nguni Medium", 769M parameters, CC BY 4.0):**
- One unified `<|sw|>` checkpoint (`CTranslate2 fp16`, `beam_size=5` + loop guard, `0 / 14,824` fallbacks) transcribes **isiXhosa, isiZulu, and South African English** without a language switcher:
  - **FLEURS `zu_za` (822 eligible `<= 30 s` clips):** **4.93% CER / 23.57% WER** vs Meta Omnilingual CTC 1B v2 (`bf16` greedy, `R-0042`) at **5.22% / 28.71%** — **5.14 WER points lower** (`95% CI: 4.12–6.26`, 5,000-resample paired bootstrap over 342 sentence IDs, `seed=1`) and **0.29 CER points lower** (`95% CI: 0.05–0.54`).
  - **Swivuriso `xho` (2,145 clips, 24 held-out speakers):** **2.95% CER / 14.20% WER** (unscripted `2.7% / 12.9%`).
  - **Swivuriso `zul` (1,628 clips, 25 held-out speakers):** **3.80% CER / 18.25% WER** (unscripted `3.1% / 15.8%`).
  - **FLEURS `xh_za` (1,034 clips):** **5.11% CER / 25.75% WER** (vs Meta 1B `6.57% / 36.05%`, `R-0034`).
  - Strict text-leakage filtering dropped every `Swivuriso` training clip matching any `xho`/`zul` dev or test prompt, and both full-set and unseen-prompt `NCHLT` breakdowns are reported openly on our Scoreboard.

**The negative result that points to the real community data need:**
In `R-0041`–`R-0044` (~$29.33 AWS campaign spend on top of Whisper, earlier Thetha runs, and open corpora), adding 20,000–35,000 RMS-matched stitched Nguni+English clips unlocked clean single-mode bilingual switching, **but real conversational code-switching on `Soapies` (391 clips) remained at 61.45% WER / 25.84% CER** (`59.49% / 25.08%` in `R-0041`, vs Meta 1B `77.67% / 40.79%`). Synthetic sentence stitching cannot represent intra-word Nguni–English morphology or real broadcast overlap.

**Why I am reaching out (1-page brief attached):**
1. **Protocol & benchmark advice:** I am proposing a **six-week founding pilot (indicative R100,000 budget, subject to CPUT & partner costing)** pairing 1 recurring local broadcast/civic programme with 1 paid bilingual editor and paid contributors, using **separate written consent tiers** for (a) operational captioning, (b) ASR training, and (c) optional CC BY 4.0 public release—strictly ASR-only (no TTS, voice cloning, or synthesis, aligned with African Next Voices terms). We would value your critique on our consent tiers and held-out benchmark design before collection begins.
2. **Grant / Hub alignment:** Could this paid-contributor South African code-switching benchmark and workflow study align with upcoming SADiLaR or Masakhane African Languages Hub calls?

All artifacts are open for inspection:
- Model card & weights: https://huggingface.co/Ntlakanipho/thetha-nguni-medium
- Scoreboard: https://ntlakanipho-thetha.static.hf.space/scoreboard.html
- 10-second Showcase: https://ntlakanipho-thetha.static.hf.space/showcase.html
- Full repository & run logs: https://github.com/2Ntlaks/isixhosa-speech-ai

Warm regards,  
**Ntlakanipho Mgaguli**  
Final-Year Computer Engineering, CPUT Bellville  
`ntlakaniphomgaguli210@gmail.com`

---

## Email 4: Parliamentary Monitoring Group (`PMG.org.za`)

**Subject:** Testing offline timestamped quote lookup on 1 multilingual committee excerpt (isiXhosa / isiZulu / English)

Good day PMG team,

My name is Ntlakanipho Mgaguli, a final-year Computer Engineering student at CPUT Bellville. I admire PMG's work documenting parliamentary committee proceedings, and I am writing to offer a small, zero-cost technical test on **one rights-cleared multilingual committee audio excerpt**.

I built **Thetha** (`R-0044`), an open speech-to-text model and local audio player/editor (**Thetha Studio**) that transcribes **isiXhosa, isiZulu, and South African English in a single mode** offline on a laptop CPU (`~775 MB`), generating VAD-timed cues linked directly to audio timestamps (`.srt` / `.txt`).

To set completely honest expectations before you consider testing it:
- **Where it is strong:** On clean single-speaker speech, it reaches **0.69% CER / 2.54% WER** on NCHLT SA English (`6.7% / 21.4%` on unseen English prompts), **2.95% CER / 14.20% WER** on everyday `Swivuriso` isiXhosa, and **3.80% CER / 18.25% WER** on everyday `Swivuriso` isiZulu (and **23.57% WER / 4.93% CER** on unseen `FLEURS zu_za` isiZulu).
- **Where it still struggles:** Output is lowercase without punctuation, and on rapid, noisy code-switched TV speech (`Soapies`, 391 clips, never trained on) it still scores **61.45% WER / 25.84% CER**. It will **not** replace a PMG monitor—the practical question is whether searchable, timestamped draft cues cut the time a monitor spends scrubbing audio to locate and verify an isiXhosa, isiZulu, or code-switched quote.

**Low-friction 15-minute excerpt test:**
If you share **one 10–15 minute already-public, rights-cleared committee excerpt** containing isiXhosa, isiZulu, or mixed English + Nguni contributions:
1. I will run it **locally offline** (no third-party cloud API, no data retention, and zero training on PMG audio).
2. Within 48 hours, I will return the timestamped `.srt` and `.txt` draft so a monitor can tell me bluntly whether it sped up quote lookup or got in the way.
3. If it saves real monitor time, I have attached a 1-page brief for a structured **six-week founding pilot** (measuring **editor minutes per finished audio minute** under explicit separate permissions).

Quick links to verify the project first:
- 10-second Showcase: https://ntlakanipho-thetha.static.hf.space/showcase.html
- SA Speech Scoreboard: https://ntlakanipho-thetha.static.hf.space/scoreboard.html
- Code & Studio: https://github.com/2Ntlaks/isixhosa-speech-ai

Would a single 10–15 minute public committee excerpt be practical to test?

Kind regards,  
**Ntlakanipho Mgaguli**  
Final-Year Computer Engineering, CPUT Bellville  
`ntlakaniphomgaguli210@gmail.com`

---

## Public Launch Kit

### 1. LinkedIn Post

Two months ago, stock OpenAI Whisper couldn't transcribe isiXhosa—it got 45.86% of letters wrong on unseen sentences.

Today, one open 769M-parameter model (**Thetha Nguni Medium**, run `R-0044`) transcribes **isiXhosa, isiZulu, and South African English together** under a single mode, with no language switcher.

Where the verified numbers landed (`R-0044`, GPU `fp16` beam 5 + loop guard):
• **Unseen isiZulu (`FLEURS zu_za`, 822 clips `<= 30 s`):** **23.57% WER / 4.93% CER** vs Meta's 1B Omnilingual CTC at **28.71% / 5.22%** (`R-0042`, `bf16` greedy) — **5.14 WER points lower** (`95% CI: 4.12–6.26`, paired bootstrap).
• **Everyday isiXhosa (`Swivuriso`, 2,145 clips):** **2.95% CER / 14.20% WER** (our first `< 3%` character error rate).
• **Everyday isiZulu (`Swivuriso`, 1,628 clips):** **3.80% CER / 18.25% WER**, and **5.11% CER / 25.75% WER** on unseen `FLEURS` isiXhosa.
• **Offline on a laptop:** An 8-bit CPU copy (`~775 MB`) runs locally inside **Thetha Studio** to turn interviews and voice notes into timed `.srt`, `.vtt`, and `.txt` captions.
• **Cloud spend:** About **$29.33 in AWS spend** for this experimental campaign (`R-0041`–`R-0044`), building on pretrained Whisper, earlier Thetha runs, and open South African speech corpora.

Where it still breaks—and why I'm looking for a founding partner:
On 391 noisy, rapid isiXhosa–English code-switched TV clips (`Soapies`, never trained on), Thetha still gets **61.45% WER / 25.84% CER** (vs Meta 1B at `77.67% / 40.79%`).

Synthetic audio stitching got three languages working in one model, but GPUs alone cannot solve real South African code-switching. That takes paying local speakers and bilingual editors to review real, consented radio and civic audio. I'm opening conversations with Cape Town community radio, CPUT, language researchers, and civic archives for a six-week founding caption pilot measured on one honest metric: **editor minutes per finished broadcast minute**.

⚡ 10-second Showcase: https://ntlakanipho-thetha.static.hf.space/showcase.html
📊 SA Speech Scoreboard: https://ntlakanipho-thetha.static.hf.space/scoreboard.html
🤗 Weights (`CC BY 4.0`, ASR-only — no TTS/voice cloning): https://huggingface.co/Ntlakanipho/thetha-nguni-medium
🎙️ Phone Browser Demo (`R-0039` isiXhosa small): https://ntlakanipho-thetha.static.hf.space/index.html
💻 Code, all 44 run logs & Thetha Studio: https://github.com/2Ntlaks/isixhosa-speech-ai

Grateful to SADiLaR, CSIR Meraka Institute, North-West University, the South Africa NextVoices team (UP DSFSI), and Google for the open speech datasets that made this possible.

#isiXhosa #isiZulu #SouthAfrica #SpeechRecognition #OpenSource #AfricanLanguages #CPUT

---

### 2. Crisp 4-Post X Thread

*(Every post is verified under X's 280-character limit with 23-character `t.co` link wrapping.)*

**Post 1/4**
> Stock Whisper doesn't support isiXhosa.
>
> Thetha Nguni v2 (R-0044) transcribes isiXhosa, isiZulu & SA English in one 769M model—no language switch.
>
> 822 unseen FLEURS zu_za clips: 23.57% WER / 4.93% CER vs Meta 1B's 28.71% / 5.22% (5.14 pts lower).
>
> https://ntlakanipho-thetha.static.hf.space/showcase.html

**Post 2/4**
> Other held-out tests (R-0044, GPU fp16 beam 5):
> • Swivuriso xho: 2.95% CER / 14.20% WER
> • Swivuriso zul: 3.80% / 18.25%
> • FLEURS xh: 5.11% / 25.75%
>
> ~$29.33 AWS spend for R-0041–R-0044 (on top of Whisper, earlier runs & open data).
>
> https://ntlakanipho-thetha.static.hf.space/scoreboard.html

**Post 3/4**
> Where it still breaks: fast, noisy SA code-switching.
>
> On 391 Soapies TV clips (never trained on), Thetha is still at 61.45% WER / 25.84% CER (Meta 1B: 77.67% / 40.79%).
>
> Closing that gap needs paid local speakers & bilingual editors on real radio and civic audio.

**Post 4/4**
> Open weights (CC BY 4.0, ASR-only—no TTS/cloning): https://huggingface.co/Ntlakanipho/thetha-nguni-medium
> Phone demo (R-0039 xh): https://ntlakanipho-thetha.static.hf.space/index.html
> Code & offline Studio: https://github.com/2Ntlaks/isixhosa-speech-ai
>
> Credits: SADiLaR, CSIR/NWU, UP DSFSI NextVoices & Google. Radio/civic pilot partners: DM open.

---

### 3. 30-Second Phone Camera Script (WhatsApp Status / TikTok / LinkedIn)

**Setup:** Vertical phone video (`9:16`), natural desk light, laptop screen running **Thetha Studio** (`http://127.0.0.1:7861`, `R-0044-int8` offline). No background music needed—real room audio makes the mic test believable.

| Time | Camera / Visual | Spoken / Action Cue | On-Screen Caption |
|---|---|---|---|
| **0:00–0:06** | Front camera on Ntlakanipho, then flip/pan to laptop screen showing Thetha Studio open offline. | *"Stock Whisper doesn't know isiXhosa. Watch one offline model handle isiXhosa, isiZulu, and English together."* | `1 offline model: isiXhosa + isiZulu + SA English` |
| **0:06–0:14** | Close-up on Studio's **Record** button as Ntlakanipho speaks naturally into the mic. | **[Speak your own natural mixed isiXhosa + English sentence including a real name or project word like "Thetha"—do not read a stiff script.]** Stop recording; timed caption cue appears on CPU. | `Running locally on laptop CPU (~775 MB)` |
| **0:14–0:23** | Tight shot on the generated cue line. Almost every word is right, except one real proper noun / code-switched word (e.g. `"tether"` instead of `"Thetha"`). Click inline, fix that one word, click **Export `.srt`**. | *"It nails the sentence—and where a name or mixed word slips, I fix one word in two seconds instead of typing the whole clip, and export `.srt`."* | `2.95% CER isiXhosa · 4.93% CER unseen isiZulu (R-0044)` |
| **0:23–0:30** | Quick cut to phone screen showing `showcase.html`, back to Ntlakanipho speaking directly to camera. | *"Fast TV code-switching is still 61% word error—so if you run a Cape Town radio show or archive, let's test a clip. Check the 10-second showcase."* | `Hear it in 10s:` `ntlakanipho-thetha.static.hf.space/showcase.html` |
