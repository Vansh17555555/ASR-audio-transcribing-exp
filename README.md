# ASR Benchmark — Hindi/Hinglish Bangalore Localities

Evaluates Deepgram Nova-2, Whisper Medium, and IndicWav2Vec Hindi on 20 self-recorded conversational audio samples containing Bangalore locality names. Built for a voice-first hiring platform where candidates describe their location over phone calls.

---

## Models

| Model | Type | Why |
|---|---|---|
| Deepgram Nova-2 | Cloud API (baseline) | Production latency, native Hinglish, streaming-capable |
| Whisper Medium | Local (fp16, ~3GB VRAM) | Multilingual baseline; widely used reference point |
| IndicWav2Vec Hindi | Local (HuggingFace) | Indic-specific; tests whether language-specialized models outperform general ones |

---

## Metrics

- **WER** — word-level transcription accuracy; normalized (lowercase, strip punctuation, remove danda)
- **Entity Hit Rate** — did the locality name appear in the transcript? Fuzzy-matched via rapidfuzz (threshold 85%) against Devanagari and English variants; this is the primary metric for this task
- **Latency** — wall-clock inference time per file in seconds
- **Per-condition breakdown** — metrics sliced by: quiet / noisy / phone / rushed

---

## Setup

```bash
pip install -r requirements.txt
```

Set Deepgram API key:
```bash
# Linux/macOS
export DEEPGRAM_API_KEY=your_key_here

# Windows PowerShell
$env:DEEPGRAM_API_KEY="your_key_here"
```

---

## Usage

**Dry run (no API calls, no model downloads):**
```bash
python dummy_data_generator.py --output_dir data
python benchmark.py --input_dir data --results_dir results --mock
```

**Real run:**
```bash
python benchmark.py --input_dir recordings/ --results_dir results/
```

First run downloads Whisper Medium (~1.5GB) and IndicWav2Vec (~380MB) to HuggingFace cache automatically.

---

## Output

| File | Contents |
|---|---|
| `results/transcriptions.json` | Per-file transcript, WER, entity hit, latency for each model |
| `results/metrics.json` | Aggregated WER, entity hit rate, latency — overall and by condition |
| `results/report_table.md` | Markdown summary tables ready for the report |

---

## Repository Structure

```
.
├── benchmark.py            # Main pipeline — loads audio, runs models, computes metrics
├── ground_truth.py         # Ground truth transcripts, entity variants, condition labels
├── dummy_data_generator.py # Generates silent .wav files for pipeline testing
├── requirements.txt
├── models/
│   ├── base_model.py       # Abstract interface all model wrappers implement
│   ├── deepgram_model.py   # Deepgram Nova-2 API wrapper
│   ├── whisper_model.py    # Whisper Medium local runner
│   └── indic_wav2vec.py    # IndicWav2Vec Hindi local runner
├── recordings/             # Input .wav files (20 samples)
└── results/                # Generated output (gitignored)
```