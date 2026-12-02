---
language:
- xh
license: cc-by-4.0
base_model: openai/whisper-small
pipeline_tag: automatic-speech-recognition
library_name: transformers
datasets:
- google/fleurs
- dsfsi-anv/za-african-next-voices
tags:
- whisper
- isixhosa
- xhosa
- speech-recognition
- african-languages
- low-resource
model-index:
- name: whisper-small-isixhosa
  results:
  - task:
      type: automatic-speech-recognition
    dataset:
      name: FLEURS xh_za (test)
      type: google/fleurs
      config: xh_za
      split: test
    metrics:
    - type: cer
      value: 6.99
    - type: wer
      value: 32.14
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Swivuriso isiXhosa (dev_test, clips 1-30 s without [?])
      type: dsfsi-anv/za-african-next-voices
      config: xho
      split: dev_test
    metrics:
    - type: cer
      value: 4.11
    - type: wer
      value: 18.79
  - task:
      type: automatic-speech-recognition
    dataset:
      name: NCHLT isiXhosa Speech Corpus (test)
      type: nchlt-isixhosa
      split: test
    metrics:
    - type: cer
      value: 2.56
    - type: wer
      value: 15.55
---

# whisper-small-isixhosa

OpenAI's **whisper-small** fine-tuned to transcribe **isiXhosa** (run **R-0039** of
**https://github.com/2Ntlaks/isixhosa-speech-ai**). It is about 3× smaller and faster than
[whisper-medium-isixhosa](https://huggingface.co/{HF_USER}/whisper-medium-isixhosa), and the model behind the free browser demo.

> **Updated 2 December 2026 (R-0039):** retrained on the same 309.7 h dataset with the fixed recipe from
> [whisper-medium-isixhosa](https://huggingface.co/{HF_USER}/whisper-medium-isixhosa) (`9 000` steps, SpecAugment with
> attention masks, checkpoint selection on natural Swivuriso + FLEURS dev speech, and 225-token dev generation).
> Earlier versions stay available via `revision="R-0027"` and `revision="R-0007"`.

**Try it in your browser:** {SPACE_URL} (this model, paired with client-side Silero VAD and a repetition loop guard, running on your own device; nothing is uploaded)

**Read how it was made:** [I taught an AI to understand isiXhosa](https://ntlaks.dev/writing/teaching-whisper-isixhosa/), an interactive write-up with the real recordings, training curves and every stage of the project.

Lower is better. CER = share of letters wrong, WER = share of words wrong. Standard decoding is CTranslate2 `float16`, **beam 5 + gzip repetition loop guard**:

| Test set | R-0039 CER % | R-0039 WER % | Previous (R-0027, same decoding) |
|---|---:|---:|---|
| **Swivuriso test, unscripted speech** (723 clips) | **3.8** | **17.6** | 4.7 / 21.7 |
| **Swivuriso test, all** (2 145 clips of 1–30 s, 24 speakers) | **4.11** | **18.79** | 4.92 / 22.63 |
| **FLEURS `xh_za` test** (1 034 clips, unseen sentences) | **6.99** | **32.14** | 8.25 / 37.16 |
| **NCHLT isiXhosa test** (2 770 clips) | **2.56** | **15.55** | 3.29 / 21.30 |
| NCHLT test, unseen sentences only (511 clips) | **4.7** | **30.0** | 5.0 / 32.2 |
| Soapies code-switched TV speech (391 clips, out-of-domain) | 32.30 | 70.80 | **30.78 / 69.03** |

Under greedy decoding (`transformers` fp16, matching the browser's greedy decoder and R-0027's original table), R-0039 also beats R-0027 on every core benchmark: Swivuriso `4.83 / 20.04` (vs `5.25 / 24.03`), FLEURS `7.53 / 33.47` (vs `8.89 / 38.18`), and NCHLT `2.63 / 15.75` (vs `3.37 / 21.56`). On out-of-domain isiXhosa–English TV dialogue (Soapies), deeper isiXhosa training raised isiXhosa word hits (`27.2% → 28.8%`) while untouched English dropped (`42.7% → 36.6%`).

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="{HF_USER}/whisper-small-isixhosa")
print(asr("clip.wav", generate_kwargs={"language": "sw", "task": "transcribe"})["text"])
```

Always pass `language="sw"`: the model borrows Whisper's Swahili tag for isiXhosa. Two 8-bit copies are included (`R-0040` verification):
- `ct2-int8/` (CTranslate2 `248 MB`, for CPUs): with beam 5 + loop guard on laptop CPU, scores CER **2.55 / WER 14.19** on 100 NCHLT clips (vs GPU fp16 `2.51 / 14.19`, +0.04 CER) and **7.89 / 34.81** on 100 FLEURS clips (vs GPU fp16 `7.79 / 35.06`, +0.10 CER).
- `onnx/` (8-bit `q8` ONNX `295 MB`, for [transformers.js](https://github.com/huggingface/transformers.js), what the browser demo runs): on laptop CPU, scores CER **5.45 / WER 32.59** on 200 unseen NCHLT sentences (vs GPU greedy `5.19 / 30.38`, `R-0027` ONNX `6.07`) and **8.91 / 37.14** on 100 FLEURS clips (vs GPU greedy `8.51 / 36.13`, `R-0027` ONNX `10.31`).

**Training:** `openai/whisper-small`, `9 000` steps (`batch 16 × 2 = 32`, `checkpoint-8000` kept on combined Swivuriso + FLEURS dev CER at 225 max tokens), SpecAugment with attention masks (`mask_time_prob=0.05`, `mask_feature_prob=0.10`), learning rate `1e-5` (500 warm-up steps, linear decay). Data, `309.68 h` (`98 663` clips, `603` speakers): NCHLT isiXhosa train (`51 h`, read prompts), FLEURS `xh_za` train (`13 h`), and Swivuriso isiXhosa train (`245.4 h`, `407` speakers: `146.6 h` of 1–30 s clips plus `98.9 h` cut from long recordings at word pauses). Clips with `[?]` and any sentence appearing in test or dev were left out. NVIDIA L4 (`6.0 h`, training + initial scoring) + NVIDIA L40S (`0.5 h` resume scoring), about `$5.95` total.

**Limitations:** no punctuation or capitals; roughly one word in five (natural isiXhosa speech) to one in three (news sentences / unseen prompts) has a slip, and code-switched isiXhosa–English TV dialogue remains hard (`70.8%` WER). English words inside isiXhosa can sometimes be over- or under-guessed. Recordings longer than 30 s are split at speech pauses via Silero VAD in the browser demo. Not evaluated for high-stakes use; do not use it to identify speakers.

**Credits:** NCHLT isiXhosa Speech Corpus (CSIR Meraka Institute and North-West University, via SADiLaR, CC BY 3.0); Google FLEURS (CC BY 4.0); **Swivuriso, South Africa African Next Voices** ([dsfsi-anv/za-african-next-voices](https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices)), isiXhosa part, by the South Africa NextVoices team (Data Science for Social Impact, University of Pretoria), CC BY 4.0. The dataset's terms allow speech recognition and prohibit text-to-speech, voice cloning and voice synthesis; respect them when you use this model. Base model `openai/whisper-small` (MIT). Weights released under **CC BY 4.0**.
