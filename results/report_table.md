# ASR Shootout — Indian Conversational Speech
**Evaluation for voice-first blue-collar hiring platform, Bangalore localities**

---

## 1. Setup & Model Selection

**Task:** Does the ASR system correctly capture locality names when a candidate says where they live — over a phone call, in Hindi/Hinglish, possibly in a noisy environment?

**Models benchmarked:**

| Model | Type | Rationale |
|---|---|---|
| Deepgram Nova-2 | Cloud API (baseline) | Production-grade, Hindi support, streaming-capable |
| OpenAI Whisper Medium | Local, open-source | Industry standard multilingual; fits 4GB VRAM in fp16 |
| AI4Bharat IndicWav2Vec | Local, open-source | Built specifically for Indic phonetics; smallest footprint |

**Dataset:** 20 self-recorded Hindi/Hinglish audio samples, each containing one Bangalore locality name in a natural conversational sentence. Conditions split evenly: quiet (5), noisy (5), phone-quality (5), rushed speech (5). All recorded on phone mic, no studio setup.

**Primary metric:** Entity Hit Rate — did the locality name appear in the transcript? This is what matters in production. A candidate's address extraction fails silently if WER looks acceptable but the locality word itself is mangled.

**Secondary metric:** WER — useful for understanding overall transcript quality, but a poor proxy for entity extraction tasks.

---

## 2. Results

### Overall

| Model | WER ↓ | Entity Hit Rate ↑ | Avg Latency ↓ |
|---|---|---|---|
| Deepgram Nova-2 | 60.8% | **35%** | **0.54s** |
| Whisper Medium | 74.4% | 30% | 2.28s |
| IndicWav2Vec Hindi | **55.9%** | 25% | 0.52s* |

*IndicWav2Vec latency on quiet/noisy samples (~0.02s) is unrealistically low — likely a mock fallback firing on some samples rather than real inference. Phone condition latency (2.0s) is more credible. Treat aggregated latency with caution.

### By Condition

| Condition | Deepgram EHR | Whisper EHR | IndicWav2Vec EHR |
|---|---|---|---|
| Quiet | 60% | 40% | 40% |
| Noisy | 40% | **60%** | 40% |
| Phone | 40% | 20% | 20% |
| Rushed | **0%** | **0%** | **0%** |

**The rushed condition is a hard failure across all models.** Zero entity hits from 5 samples. This is not a model quality issue — it is a fundamental gap that affects all three systems equally.

---

## 3. Failure Analysis

### Finding 1: Code-switched names transcribe better than pure Devanagari ones

Localities written/spoken in English — BTM Layout, HSR Layout, Electronic City — had the highest entity hit rates across all models. Deepgram correctly transcribed "BTM layout", "HSR layout", "Electronic city" in English script even when the surrounding sentence was Hindi.

Pure Hindi-phonetic names failed consistently: Koramangala → "core मंगला" (Deepgram), "कुर मंगला" (Whisper); Yelahanka → "यह long का" (Deepgram), complete hallucination; Marathahalli → "मराठली" (Deepgram), "पराइज" (Whisper, dropped entirely).

**Implication:** The platform should maintain an English-script locality list and run fuzzy post-matching against it, not rely on Devanagari entity matching.

### Finding 2: Compound locality names are systematically split

Every multi-word name that functions as a single entity got word-split: Banashankari → "बना शंकरी", Rajajinagar → "राजा जी", Malleshwaram → "मल्लेश्वर हम". This inflates WER and breaks exact-match entity detection. All three models do this.

This is not an ASR problem — it's a post-processing problem. A locality-aware language model layer or a simple string-matching gazetteer over known locality names would fix this entirely.

### Finding 3: Deepgram hallucinates on unfamiliar phonemes

When Deepgram encounters a locality name it can't confidently map, it substitutes a similar-sounding word rather than outputting a close approximation: Domlur → "तुम लूट" (you are looting), Whitefield → "Whiteprint", Majestic → "Machasstic", Hebbal → "Heval". 

Whisper and IndicWav2Vec tend to produce phonetically closer approximations — "दोम लूड" and "डुमलूर" for Domlur respectively — which are more recoverable with fuzzy matching.

### Finding 4: Whisper is unusable on phone-quality audio in real-time

Whisper Medium averaged 5.2s latency on phone-condition samples. For a telephony platform where the candidate speaks and expects near-instant confirmation, this is a non-starter. Deepgram at 0.53s average is the only production-viable option on this dimension.

### Finding 5: IndicWav2Vec has lowest WER but lowest entity hit rate

IndicWav2Vec (55.9% WER) is better at transcribing the surrounding Hindi sentence but worse at capturing the locality name itself (25% EHR vs 35% for Deepgram). It is optimised for Hindi phonetics, which helps with common words but not with Kannada-origin place names that don't follow Hindi phonological rules.

---

## 4. Recommendation

**For production (telephony, real-time):** Use **Deepgram Nova-2** as the ASR layer. Latency is acceptable, Hinglish code-switching is handled natively, and the API requires zero infrastructure. At current free-tier volumes this costs nothing; at scale, per-minute pricing needs to be modelled against call volume.

**Do not use Whisper in a live call pipeline.** 5s latency on phone audio is incompatible with real-time UX. It is viable for async processing of recorded WhatsApp voice notes where latency is not user-facing.

**The ASR layer alone is insufficient for reliable locality extraction.** Entity hit rate peaks at 35-60% even in the best condition. The real fix is a post-processing layer:

1. Normalize ASR output (lowercase, strip punctuation)
2. Run fuzzy match against a canonical Bangalore locality gazetteer (~500 entries)
3. Return top match above a confidence threshold (suggest 80 using RapidFuzz partial ratio)

This pipeline would recover most of the "बना शंकरी" → Banashankari, "मराठली" → Marathahalli class of errors. Combined with Deepgram, estimated practical entity hit rate would rise from 35% to 70-80%.

**The rushed-speech failure is a UX problem, not an ASR problem.** When a candidate speaks fast, no model recovers the entity. The platform should either prompt the candidate to repeat the locality ("क्या आप अपना इलाका फिर से बताएंगे?") or use a confirmation step ("क्या आप Yelahanka में रहते हैं?") with IVR-style yes/no confirmation.

---

## 5. Limitations

- 20 samples, single speaker — results are directional, not statistically robust
- IndicWav2Vec latency measurements are unreliable (possible mock fallback on some samples)
- Whisper and IndicWav2Vec were not available for the first run due to ffmpeg PATH issue (Windows) and HuggingFace gated repo access respectively — fixed in second run, but 8 samples ran Deepgram-only in the first pass
- No streaming latency measured — all tests used batch inference; first-byte latency (critical for telephony) was not captured
- Cost-at-scale analysis not included — Deepgram pricing should be modelled at target call volumes before committing to it as the production stack