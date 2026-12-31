<p align="center">
  <img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0E1B26,50:1E66D8,100:13283A&height=190&section=header&text=BuilderHelmAudio&fontSize=52&fontColor=FEFEFF&animation=fadeIn&fontAlignY=36&desc=On-device%20speech%20recognition%2C%20VAD%2C%20diarization%20and%20live%20captions%20for%20iOS%20and%20macOS&descAlignY=60&descSize=16" alt="BuilderHelmAudio — on-device speech recognition, VAD, diarization and live captions for iOS and macOS" />
</p>

<p align="center">
  <img src="Resources/Brand/BuilderHelmLogo.png" width="120" alt="BuilderHelm logo">
</p>

<p align="center">
  <a href="https://git.io/typing-svg">
    <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=20&duration=3200&pause=900&color=8C8CFF&center=true&vCenter=true&width=820&lines=Speech+recognition%2C+VAD%2C+diarization+and+live+captions+on+ANE.;One+call+to+load.+One+call+to+run.;Pinned+SHA-256+downloads.+No+audio+leaves+the+device." alt="Speech recognition, VAD, diarization and live captions on ANE." />
  </a>
</p>

<p align="center">
  <img alt="iOS 18+" src="https://img.shields.io/badge/iOS-18%2B-1E66D8?style=for-the-badge&logo=apple&logoColor=white">
  <img alt="macOS 15+" src="https://img.shields.io/badge/macOS-15%2B-1E66D8?style=for-the-badge&logo=apple&logoColor=white">
  <img alt="Swift 6" src="https://img.shields.io/badge/Swift-6-F05138?style=for-the-badge&logo=swift&logoColor=white">
  <img alt="Swift Package Manager" src="https://img.shields.io/badge/SPM-Compatible-111111?style=for-the-badge&logo=swift&logoColor=white">
</p>

<p align="center">
  <img alt="On-device" src="https://img.shields.io/badge/Privacy-On--device-0D855E?style=for-the-badge">
  <img alt="MIT" src="https://img.shields.io/badge/License-MIT-0D855E?style=for-the-badge">
  <img src="https://img.shields.io/badge/ASR-Parakeet%20%7C%20Cadence%20%7C%20Cohere%202%20%7C%20Indic%20Flex-1E66D8?style=for-the-badge" alt="Supported ASR models">
  <img src="https://img.shields.io/badge/Pipeline-Silero%20VAD%20%7C%20Community--1%20%7C%20Nemotron%203%20%7C%20EOU-1E66D8?style=for-the-badge" alt="Supported audio pipeline models">
</p>

<p align="center">
  <a href="https://github.com/BuilderHelm/BuilderHelmAudio/releases/latest">
    <img src="https://img.shields.io/github/v/release/BuilderHelm/BuilderHelmAudio?style=for-the-badge&logo=github&logoColor=white&color=1E66D8&label=Release" alt="Latest release" />
  </a>
  <a href="https://huggingface.co/BuilderHelm">
    <img src="https://img.shields.io/badge/Models-Hugging%20Face-111111?style=for-the-badge&logo=huggingface&logoColor=FFD21E" alt="BuilderHelm models on Hugging Face" />
  </a>
</p>

<p align="center">
  <a href="#features">Features</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#api-reference">API</a> ·
  <a href="#command-line">Command line</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#privacy">Privacy</a> ·
  <a href="#development">Development</a> ·
  <a href="#status">Status</a>
</p>

BuilderHelmAudio is an on-device Swift 6 audio & speech SDK for iPhone, iPad and Mac. It runs Core ML models locally on the Apple Neural Engine for **offline speech recognition** (Parakeet, Cadence, Cohere Transcribe 2, Indic-Transcribe Flex), **voice activity detection** (Silero VAD), **offline & streaming speaker diarization** (pyannote Community-1 and NVIDIA Nemotron 3), and **real-time meeting captions** (Parakeet Realtime EOU 120M).

Every published model downloads from [BuilderHelm on Hugging Face](https://huggingface.co/BuilderHelm) at a pinned commit, verifies each file's SHA-256 digest before use, caches compiled Core ML graphs on device, and runs completely offline thereafter. No audio leaves the device.

```swift
import BuilderHelmAudio

let recognizer = try await SpeechRecognizer.load(.cadenceMasubiV2Multilingual)
let transcript = try await recognizer.transcribe(file: audioURL)
print(transcript.text)
```

---

## Features

- **15 pinned Core ML ASR models** — English 110M TDT/CTC, 25-language Parakeet V3 / Parakeet Ultra / Cadence Masubi V2 (658 MB INT8), accented-English Cadence Sae (542 MB 6-bit), punctuated Parakeet Unified EN, and 14-language Cohere Transcribe 2 (Nano 450M & 2.0 2.15B).
- **Indic-Transcribe Flex runtime** — whole-clip Core ML runtime for 27 Indian languages + English (`native`, `mixed`, and `romanized` script outputs, automatic language detection with speaker hints, KV-cached decoder, and compiled-model caching).
- **TDT PhraseBoost & ranked alternatives** — request-local phrase credit in TDT beam search (`boostedTranscript`) and N-best alternatives (`alternatives`) for custom dictionaries and domain terms.
- **Speech detection (Silero VAD v6.2.1)** — 1.0 MB Core ML model running at 1,423× real time on Apple M5 (`11.2 MB` peak footprint) for both O(1)-memory file scans and stateful 256 ms live streaming.
- **Speaker diarization & voiceprints** — offline diarization with 256-dim WeSpeaker embeddings and persistent cross-meeting `SpeakerManager` (pyannote Community-1, 334× RT), plus multi-track saved & streaming meeting diarization up to 8 speakers per track (NVIDIA Nemotron 3, 7 FP16 and W8A8 ANE presets).
- **Live meeting captions** — low-latency English streaming captions via Parakeet Realtime EOU 120M (`.ms160`, `.ms320`, `.ms1280`) with isolated per-track sessions, `.partial`/`.final` updates, EOU debouncing, and capture-restart recovery.
- **Token times, word times & keyword spotting** — NeMo-compatible token/word timestamps and confidences across V3/Cadence/Unified transducers, plus tokenizer-free CTC keyword spotting on 110M models.
- **Verified offline storage** — every remote file is pinned to an immutable Hugging Face commit and checked by SHA-256; interrupted downloads resume file by file, and verified files are not re-hashed until they change.
- **Any audio, any length** — reads any format AVFoundation supports or 16 kHz mono `Float` PCM, splitting long recordings into quiet-boundary windows without repeating words.
- **Command line** — `bhaudio` lists, downloads, transcribes, spots keywords, runs Indic-Transcribe Flex, and benchmarks on macOS.

---

## Supported models

### Speech recognition (`AsrModel.all`)

| Model | Languages | Best for | Output | Download | Model card |
|---|---|---|---|---:|---|
| **`.parakeetTdtCtc110M`** | English | Ultra-fast English + token times | TDT text + token times, CTC text | 144 MB | [Parakeet-TDT-CTC-110M-CoreML](https://huggingface.co/BuilderHelm/Parakeet-TDT-CTC-110M-CoreML) |
| **`.parakeetCtc110M`** | English | Fastest transcription & keyword spotting | CTC text | 124 MB | [Parakeet-CTC-110M-CoreML](https://huggingface.co/BuilderHelm/Parakeet-CTC-110M-CoreML) |
| **`.cadenceMasubiV2Multilingual`** | 25 European | Recommended multilingual dictation (INT8 encoder) | TDT text + token/word times, alternatives, PhraseBoost | 658 MB | [Cadence-Masubi-V2-Multilingual-CoreML](https://huggingface.co/BuilderHelm/Cadence-Masubi-V2-Multilingual-CoreML) |
| **`.cadenceMasubiV2MultilingualFp16`** | 25 European | Cadence Masubi V2 FP16 reference | TDT text + token/word times, alternatives, PhraseBoost | 1.27 GB | [Cadence-Masubi-V2-Multilingual-CoreML](https://huggingface.co/BuilderHelm/Cadence-Masubi-V2-Multilingual-CoreML) |
| **`.parakeetUltra`** | 25 European | Fast multilingual transcription (Moondream INT8 encoder) | TDT text + token/word times, alternatives, PhraseBoost | 658 MB | [Parakeet-Ultra-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Ultra-CoreML) |
| **`.parakeetUltraFp16`** | 25 European | Parakeet Ultra FP16 reference | TDT text + token/word times, alternatives, PhraseBoost | 1.27 GB | [Parakeet-Ultra-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Ultra-CoreML) |
| **`.parakeetTdtV3`** | 25 European | NVIDIA Parakeet TDT 0.6B v3 FP16 baseline | TDT text + token/word times, alternatives, PhraseBoost | 1.27 GB | [Parakeet-TDT-0.6B-V3-CoreML](https://huggingface.co/BuilderHelm/Parakeet-TDT-0.6B-V3-CoreML) |
| **`.cadenceSaeEn`** | English | Accented & Indian English, meeting speech (6-bit encoder) | TDT text + token/word times, alternatives, PhraseBoost | 542 MB | [Cadence-Sae-EN](https://huggingface.co/BuilderHelm/Cadence-Sae-EN) |
| **`.cadenceMasubiMultilingual`** | 25 European | First-generation Cadence Masubi (FP16) | TDT text + token/word times, alternatives, PhraseBoost | 1.27 GB | [Cadence-Masubi-Multilingual-CoreML](https://huggingface.co/BuilderHelm/Cadence-Masubi-Multilingual-CoreML) |
| **`.parakeetUnifiedEnInt8`** | English | Punctuated English dictation (INT8 encoder, 5-window ladder) | RNN-T text + token/word times | 705 MB | [Parakeet-Unified-EN-0.6B-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Unified-EN-0.6B-CoreML) |
| **`.parakeetUnifiedEn`** | English | Parakeet Unified EN FP16 reference | RNN-T text + token/word times | 1.34 GB | [Parakeet-Unified-EN-0.6B-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Unified-EN-0.6B-CoreML) |
| **`.cohereTranscribe2Nano`** | 14 global | Compact multilingual + Japanese/Arabic/CJK (`verbatim` / `clean`, INT8) | Encoder-decoder text | 432 MB | [Cohere-Transcribe-2-Nano-CoreML](https://huggingface.co/BuilderHelm/Cohere-Transcribe-2-Nano-CoreML) |
| **`.cohereTranscribe2NanoFp16`** | 14 global | Cohere Transcribe 2 Nano FP16 reference | Encoder-decoder text | 889 MB | [Cohere-Transcribe-2-Nano-CoreML](https://huggingface.co/BuilderHelm/Cohere-Transcribe-2-Nano-CoreML) |
| **`.cohereTranscribe2`** | 14 global | Flagship 2.15B multilingual (`verbatim` / `clean`, INT8 encoder) | Encoder-decoder text | 2.11 GB | [Cohere-Transcribe-2-CoreML](https://huggingface.co/BuilderHelm/Cohere-Transcribe-2-CoreML) |
| **`.cohereTranscribe2Fp16`** | 14 global | Cohere Transcribe 2 (2.15B) FP16 reference | Encoder-decoder text | 4.26 GB | [Cohere-Transcribe-2-CoreML](https://huggingface.co/BuilderHelm/Cohere-Transcribe-2-CoreML) |

- **Parakeet 110M** converts NVIDIA's [Parakeet-TDT-CTC-110M](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) with INT8 encoders.
- **Parakeet V3 / Ultra / Cadence** share the 0.6B TDT runtime (`15 s` and `30 s` windows, NeMo-compatible word timestamps, ranked alternatives, and `PhraseBoost`). **Cadence Masubi V2** (`658 MB` per-channel INT8) is BuilderHelm's second-generation multilingual fine-tune continuing from Moondream's Parakeet Ultra; **Cadence Sae** (`542 MB` 6-bit) is BuilderHelm's English fine-tune for accented English and meetings.
- **Parakeet Unified EN** converts NVIDIA's [parakeet-unified-en-0.6b](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) offline RNN-T model with five shared-weight windows (5–30 s) and punctuation/capitalization.
- **Cohere Transcribe 2 (Nano 450M & 2.0 2.15B)** supports 14 languages (`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`) with auto-detection and two modes, `verbatim` and `clean`. The default builds run each clip in the smallest of three shared-weight windows (10, 20 or 35 s) with a stateful 6-bit decoder. The FP16 builds keep one 35 s window and a 512-slot external-KV decoder.
- **Local-only runtimes:** `IndicTranscribeFlex` loads locally exported 27-language Indian speech packages (see [`Scripts/IndicTranscribeFlex`](Scripts/IndicTranscribeFlex/README.md)); `AsrModel.local` also exposes `.experimentalParakeetV3`, `.experimentalParakeetUnifiedEn`, and `.experimentalCohereTranscribe2` for custom local folders.

### Audio pipeline models (VAD, diarization & live captions)

| Capability | Entry point | Model & presets | Download | Model card |
|---|---|---|---:|---|
| **Speech detection** | `SpeechDetector` | Silero VAD v6.2.1 (256 ms unified Core ML) | 1.0 MB | [Silero-VAD-CoreML](https://huggingface.co/BuilderHelm/Silero-VAD-CoreML) |
| **Offline diarization** | `OfflineDiarizer` + `SpeakerManager` | pyannote Community-1 (Segmentation, FBank, WeSpeaker Embedding, PLDA) | 20.8 MB | [Speaker-Diarization-Community-1-CoreML](https://huggingface.co/BuilderHelm/Speaker-Diarization-Community-1-CoreML) |
| **Meeting diarization** | `MeetingDiarizer` | NVIDIA Nemotron 3 Diarization (5 FP16 presets + 2 split W8A8 ANE presets, up to 8 speakers/track) | 95.5 MB (W8A8) / 190 MB (FP16) | [Nemotron-3-Diarization-CoreML](https://huggingface.co/BuilderHelm/Nemotron-3-Diarization-CoreML) |
| **Live English captions** | `LiveCaptioner` | NVIDIA Parakeet Realtime EOU 120M (`.ms160`, `.ms320`, `.ms1280`) | ~214 MB / profile | [Parakeet-Realtime-EOU-120M-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Realtime-EOU-120M-CoreML) |

See [Audio Pipeline Release](Documentation/AudioPipelineRelease.md) for pinned revisions, upstream weight checksums, and full Apple M5 benchmarks across all four pipeline capabilities.

---

## Installation

**Xcode:** choose **File → Add Package Dependencies…** and enter:

```text
https://github.com/BuilderHelm/BuilderHelmAudio
```

**Swift Package Manager:** add it to `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/BuilderHelm/BuilderHelmAudio", from: "0.10.0"),
],
targets: [
    .target(name: "MyApp", dependencies: ["BuilderHelmAudio"]),
]
```

Upgrading from 0.1.1: see [0.2 migration notes](Documentation/Migration-0.2.md).

---

## Usage

### Transcribe a file (110M English)

```swift
import BuilderHelmAudio

// Downloads the model on first use (144 MB), then loads it from the device
let recognizer = try await SpeechRecognizer.load(.parakeetTdtCtc110M) { progress in
    print("Downloading \(Int(progress.fraction * 100))%")
}

let transcript = try await recognizer.transcribe(file: audioURL)
print(transcript.text)                       // TDT transcript
print(transcript.ctcText)                    // CTC transcript from the same pass
print(transcript.tokens.first?.time ?? 0)    // token times in seconds
print(transcript.realTimeFactor)             // audio seconds per processing second
```

Any format AVFoundation reads works (WAV, M4A, MP3, CAF and more). Long files are read in blocks so they don't need to fit in memory. Load a recognizer once and reuse it — calls are queued off the caller's thread one at a time, so one instance can be safely shared.

### Recognize 25 languages (Cadence Masubi V2, Parakeet Ultra & V3)

```swift
let recognizer = try await SpeechRecognizer.load(.cadenceMasubiV2Multilingual)
try await recognizer.prepare()
let transcript = try await recognizer.transcribe(file: audioURL)
print(transcript.text)
```

All V3-architecture multilingual descriptors (`.cadenceMasubiV2Multilingual`, `.parakeetUltra`, `.parakeetTdtV3`, and their FP16 builds) automatically recognize Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian.

Offline recordings have no fixed duration limit. Short requests use a 15-second function; longer requests use a shared-weight 30-second function with quiet-pause cuts and overlap token matching. They return text, token times, `words` (start, end, and NeMo-compatible confidence), and support `alternatives(samples:beamSize:nbest:)` and `boostedTranscript(samples:phrases:strength:)` for clips up to 30 s. Call `prepare()` once after loading so first-time Neural Engine compilation happens during setup; later loads reuse the cached compiled graphs in ~0.1 s. See [V3 validation and limitations](Documentation/ParakeetV3.md).

### Boost custom dictionary phrases (TDT PhraseBoost)

```swift
let recognizer = try await SpeechRecognizer.load(.cadenceMasubiV2Multilingual)
let samples = try SpeechRecognizer.loadAudio(audioURL)
if let boosted = try await recognizer.boostedTranscript(
    samples: samples,
    phrases: ["BuilderHelm", "ZenVoice", "FastConformer"],
    strength: 2.0
) {
    print(boosted)
}
```

`boostedTranscript(samples:phrases:strength:)` applies request-local phrase credit during TDT beam search across any V3-family model (`.cadenceMasubiV2Multilingual`, `.parakeetUltra`, `.cadenceSaeEn`, `.parakeetTdtV3`) for recordings up to 30 s, crediting each completed phrase at most once and dropping abandoned prefixes.

### English in a smaller download: Cadence Sae

```swift
let recognizer = try await SpeechRecognizer.load(.cadenceSaeEn)
try await recognizer.prepare()
let transcript = try await recognizer.transcribe(file: audioURL)
print(transcript.text)
```

Cadence Sae uses the V3 runtime, windows, and API (text, token times, `words`, ranked alternatives, and PhraseBoost). It is English-only in a 542 MB 6-bit download — 43% of V3's size — scoring 7.5% WER at 147× real time on Apple M5 (ZenVoice Speech Bench v1) and ~40× real time on iPhone 13. See [Cadence Sae](Documentation/CadenceSae.md).

### English with punctuation: Parakeet Unified

```swift
let recognizer = try await SpeechRecognizer.load(.parakeetUnifiedEnInt8)
try await recognizer.prepare()
let transcript = try await recognizer.transcribe(file: audioURL)
print(transcript.text)   // "Hi Kabir, I am out of office until the 15th."
```

Each request uses the smallest of five shared-weight windows (5, 10, 15, 20 or 30 s), and on macOS all five stay resident so recordings of different lengths never reload the encoder. Unified returns punctuated/capitalized RNN-T text, token times, and `words` with start, end, and confidence. On Apple M5 (ZenVoice Speech Bench v1) the 705 MB INT8 variant scores 8.0% WER at 219× real time with a typical 0.03 s delay. See [Parakeet Unified](Documentation/ParakeetUnified.md).

### Multilingual encoder-decoder: Cohere Transcribe 2 (Nano & 2.0)

```swift
let cohere = try await CohereTranscribe.load(.cohereTranscribe2Nano) // or .cohereTranscribe2
try await cohere.prepare()

// Explicit language or nil for automatic detection across 14 languages
let verbatim = try await cohere.transcribe(file: audioURL, language: "ja", mode: .verbatim)
let cleaned = try await cohere.transcribe(file: audioURL, language: nil, mode: .clean)
print(verbatim.text, cleaned.text)
```

`CohereTranscribe` supports 14 languages (`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`), both `.verbatim` and `.clean` dictation formatting, energy-based chunk stitching for recordings longer than 35 s, and an n-gram repetition guard. Cohere models can also be loaded directly through `SpeechRecognizer.load(.cohereTranscribe2Nano)` when you only need default auto-language verbatim transcription.

The default builds pick the smallest window (10, 20 or 35 s) that holds each clip, which makes them about 4× faster than before on clips up to 20 seconds. `prepare()` returns once the 35 s window is ready, and the shorter ones finish loading in the background. The first launch after a download has to prepare each window for the Neural Engine. On an M5, the 35 s window took 23 s for Nano and 55 s for 2.0, and the shorter ones another 40 s and 2 minutes. Clips are transcribed meanwhile, just more slowly, and later launches take 1–2 s. Use `prepare(allWindows: true)` to wait for every window, for example before a benchmark. macOS keeps a prepared copy of each one, so check for free space first: about 2 GB in total for Nano and 11 GB for 2.0.

### English dictation: Kanso-Speech-1

```swift
let kanso = try KansoSpeech(directory: folder) // a downloaded Kanso-Speech-1 folder
try await kanso.prepare()

let clean = try await kanso.transcribe(file: audioURL, mode: .clean)       // fillers and restarts removed
let verbatim = try await kanso.transcribe(file: audioURL, mode: .verbatim) // word for word
```

`KansoSpeech` runs one shared encoder with a separate decoder for each mode. Loading fails if either decoder is missing, so Clean never falls back to the Verbatim weights. [Kanso-Speech-1](https://huggingface.co/BuilderHelm/Kanso-Speech-1) is a public beta for English, fine-tuned from Cohere Transcribe 2 Nano. Download it with `hf download BuilderHelm/Kanso-Speech-1 --local-dir Kanso-Speech-1` and pass that folder to `KansoSpeech`. It uses the same three windows as Cohere Transcribe 2, and `prepare(allWindows:)` works the same way.

### Indian languages & code-switching: Indic-Transcribe Flex

```swift
let flex = try IndicTranscribeFlex(
    modelDirectory: localFlexExportURL,
    useCachedDecoder: true,
    compiledModelsDirectory: ModelStore.shared.compiledModelsDirectory
)
let result = try await flex.transcribe(
    file: audioURL,
    language: nil,              // omit for auto-detection across 27 languages
    mode: .mixed                // .native, .mixed (Hinglish/code-switched), or .romanized
)
print(result.language, result.text)
```

`IndicTranscribeFlex` accepts clips up to 30 s (16 kHz mono), supports optional `languageHints` for closely related languages (such as Hindi, Urdu, Bhojpuri, Maithili, and Chhattisgarhi), supports KV-cached decoding (`useCachedDecoder: true`), and caches compiled `.mlpackage` graphs when `compiledModelsDirectory` (and optional SHA-256 `manifest`) is provided. See [`Scripts/IndicTranscribeFlex`](Scripts/IndicTranscribeFlex/README.md).

### Transcribe raw samples

```swift
let transcript = try await recognizer.transcribe(samples: samples16kHzMono)
```

Samples must be 16 kHz mono `Float` in `−1…1`. `SpeechRecognizer.loadAudio(_:)` converts any AVFoundation-supported file to that format.

### Detect speech (Silero VAD)

```swift
let detector = try await SpeechDetector.load()
let speech = try await detector.detectSpeech(file: audioURL)
for range in speech {
    print(range.startSeconds, range.endSeconds)
}
```

`detectSpeech(file:)` scans files in O(1) memory; `detectSpeech(samples:)` accepts mono 16 kHz Float32 PCM. `SpeechDetector.load()` downloads and verifies the pinned [Silero VAD v6.2.1 Core ML model](https://huggingface.co/BuilderHelm/Silero-VAD-CoreML) (1.0 MB, MIT). It also supports stateful 256 ms live chunk streaming via `makeStreamState()` / `processStreamingChunk(_:state:config:)`, raw speech probabilities, and `extractSpeechAudio(samples:config:)`.

### Diarize speakers & voiceprints (pyannote Community-1)

```swift
let config = OfflineDiarizerConfiguration(minSpeakers: 2, maxSpeakers: 6)
let diarizer = try await OfflineDiarizer.load(configuration: config)
let result = try await diarizer.diarizeDetailed(file: audioURL)

// Optional persistent cross-meeting speaker recognition
let speakers = SpeakerManager()
let namedTurns = await speakers.assignSpeakers(to: result)
try await speakers.save(to: voiceprintsJSONURL)
```

`OfflineDiarizer.load()` downloads and verifies the pinned [pyannote Community-1 Core ML snapshot](https://huggingface.co/BuilderHelm/Speaker-Diarization-Community-1-CoreML) (20.8 MB). `diarize(file:)` / `diarize(samples:)` return overlapping speaker turns ordered by first appearance; `diarizeDetailed(...)` also returns 256-dim WeSpeaker embeddings for `SpeakerManager`.

### Diarize saved & live meetings (Nemotron 3)

```swift
// Saved multi-track meeting diarization (handles capture interruptions via segments)
let diarizer = try await MeetingDiarizer.load(preset: .c128SplitW8A8)
let turns = try await diarizer.diarize(tracks: [
    MeetingTrackInput(track: .microphone, file: micURL),
    MeetingTrackInput(track: .callAudio, file: callURL),
])
for turn in turns {
    print(turn.track.rawValue, "Speaker \(turn.speaker):", turn.startSeconds, turn.endSeconds)
}

// Real-time streaming diarization session
let liveDiarizer = try await MeetingDiarizer.load(preset: .fast32SplitW8A8)
let session = try liveDiarizer.makeStreamingSession()
for chunk in liveAudioChunks {
    let updates = try await session.append(samples: chunk)
    if let latest = updates.last { print("Turns:", latest.turns.count) }
}
let finalTurns = try await session.finish()
```

`MeetingDiarizer` supports all 7 pinned presets from [Nemotron-3-Diarization-CoreML](https://huggingface.co/BuilderHelm/Nemotron-3-Diarization-CoreML) — 5 monolithic FP16 presets (`.offline`, `.fast128`, `.fast32`, `.fast`, `.low`) and 2 split-graph W8A8 ANE presets (`.c128SplitW8A8`, `.fast32SplitW8A8`) — with up to 8 speakers per track, independent state per capture track, and ordered `MeetingAudioSegment` recovery across capture interruptions.

### Live meeting captions (Parakeet Realtime EOU 120M)

```swift
let captioner = try await LiveCaptioner.load(profile: .ms320)
let micSession = try captioner.makeSession(track: .microphone)
let callSession = try captioner.makeSession(track: .callAudio)

for update in try await micSession.append(samples: pcmChunk) {
    print(update.kind, update.text)
}
if let finalUtterance = try await micSession.finish() {
    print("Final:", finalUtterance.text)
}
```

`LiveCaptioner` loads any pinned profile (`.ms160`, `.ms320`, `.ms1280`) from [Parakeet-Realtime-EOU-120M-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Realtime-EOU-120M-CoreML) once and spawns isolated `LiveCaptionSession` instances per capture track. Each session emits `.partial` and debounced `.final` English utterances with token & EOU timestamps, flushes trailing speech on `finish()` or `handleCaptureRestart(at:)`, and replays buffered audio across EOU debounce boundaries.

### Keyword spotting

```swift
let recognizer = try await SpeechRecognizer.load(.parakeetCtc110M)
let hits = try await recognizer.spot(["BuilderHelm", "Neural Engine"], inFile: audioURL)
for hit in hits {
    print(hit.keyword, hit.score, hit.start, hit.end)   // score near 0 = confident
}
```

Phrases are case-sensitive (default threshold `−1`; spoken words usually score above `−0.1`). To score many phrase lists against one recording, transcribe once with `includeCtcLogProbabilities: true` and reuse `recognizer.keywordSpotter.detect(_:in:)`.

### Decoding mode, compute units & storage

```swift
// CTC only on the 110M TDT + CTC model: skips the TDT decoder
let fast = try await SpeechRecognizer.load(.parakeetTdtCtc110M, mode: .ctc)

// Run on GPU or CPU instead of the Neural Engine (.neuralEngine is default)
let gpu = try await SpeechRecognizer.load(.parakeetCtc110M, computeUnits: .gpu)

// Manage local downloads (Application Support/BuilderHelmAudio, excluded from iCloud backup on iOS)
let store = ModelStore.shared
store.isDownloaded(.cadenceMasubiV2Multilingual)
try await store.download(.cadenceMasubiV2Multilingual) { print($0.fraction) }
try await store.verify(.cadenceMasubiV2Multilingual)
try await store.remove(.cadenceMasubiV2Multilingual)

// Load a model folder bundled with your app (blocks during Core ML load; call off main thread)
let bundled = try SpeechRecognizer(directory: bundledModelFolder, model: .parakeetCtc110M)
```

Files failing SHA-256 verification are discarded automatically. To download from a mirror with the same `<repo>/resolve/<revision>/<path>` layout, pass `ModelStore(baseURL:)`.

### Errors

| `BuilderHelmAudioError` | When |
|---|---|
| `.downloadFailed(file:status:)` | A model file could not be downloaded |
| `.checksumMismatch(file:)` | A downloaded file did not match its pinned SHA-256; it was discarded |
| `.unsupportedAudio(_:)` | AVFoundation could not read the audio or PCM samples were non-finite |
| `.modelLoadFailed(_:)` | Core ML could not load the model |
| `.unsupportedArchitecture(_:)` | No SDK adapter implements the model's runtime family |
| `.unsupportedOperation(_:)` | The model/mode lacks a requested capability |
| `.invalidModelConfiguration(_:)` | Metadata does not match the selected runtime |
| `.invalidCtcConfiguration(_:)` | Invalid CTC layout, probability dimensions, or vocabulary size |

Cancellation of an async load, download, or transcription throws `CancellationError`. Synchronous Core ML predictions already running finish before cancellation is observed.

---

## API reference

| API | Purpose |
|---|---|
| `SpeechRecognizer.load(_:mode:computeUnits:store:progress:)` | Download if needed, compile/cache, and load any `AsrModel` |
| `SpeechRecognizer(directory:model:mode:computeUnits:compiledModelsDirectory:)` | Load a locally managed model folder |
| `transcribe(file:includeCtcLogProbabilities:)` / `transcribe(samples:...)` | Offline transcription returning `Transcript` |
| `prepare()` | Pre-compile and warm every model window/function up front |
| `alternatives(samples:beamSize:nbest:)` | Ranked TDT beam-search candidates (V3-family models, ≤ 30 s) |
| `boostedTranscript(samples:phrases:strength:)` | Top TDT hypothesis with request-local phrase boost (V3-family models, ≤ 30 s) |
| `spot(_:inFile:threshold:)` / `keywordSpotter.detect(_:in:threshold:)` | CTC keyword spotting (110M models) |
| `capabilities`, `supportedLanguages`, `keywordSpotterIfAvailable` | Inspect runtime outputs and language support |
| `SpeechRecognizer.loadAudio(_:)` | Read any AVFoundation-supported file as 16 kHz mono `Float` samples |
| `CohereTranscribe` | Cohere Transcribe 2 (Nano & 2.0) with `language:` / auto-detect and `.verbatim` / `.clean` modes |
| `KansoSpeech` | Kanso-Speech-1 English dictation from a local folder, with separate `.verbatim` / `.clean` decoders |
| `IndicTranscribeFlex` | Actor for local Indic-Transcribe Flex Core ML packages (27 languages, `.native`/`.mixed`/`.romanized`, `languageHints`) |
| `SpeechDetector` | Silero VAD v6.2.1 offline file/sample detection, 256 ms streaming, probabilities, and speech extraction |
| `OfflineDiarizer` & `SpeakerManager` | pyannote Community-1 offline diarization, 256-dim embeddings, and persistent speaker voiceprints |
| `MeetingDiarizer` | Nemotron 3 saved multi-track & real-time streaming meeting diarization (7 presets) |
| `LiveCaptioner` & `LiveCaptionSession` | Parakeet Realtime EOU 120M streaming English captions with per-track state and capture-restart recovery |
| `ModelStore.shared` | `download`, `isDownloaded`, `verify`, `remove`, `directory(for:)`, `compiledModelsDirectory` |
| `AsrModel.all`, `AsrModel.local`, `AsrModel.named(_:)` | Enumerate published/local descriptors or look up by ID |

| `Transcript` | Description |
|---|---|
| `text` | Primary transcript (TDT, RNN-T, encoder-decoder, or CTC on CTC-only models) |
| `ctcTranscript` / `ctcText` | Optional greedy CTC transcript (`nil` when the runtime has no CTC head) |
| `tokens` | `[TimedToken]` (`text`, `time`) when token timestamps are supported; otherwise empty |
| `words` | `[TimedWord]` (`text`, `start`, `end`, `confidence`) when word timestamps are supported; otherwise empty |
| `duration`, `processingTime`, `realTimeFactor` | Audio length, wall time, and real-time multiple |
| `ctcLogProbabilities` | Per-frame CTC probabilities when requested with `includeCtcLogProbabilities: true` |

---

## Command line

`bhaudio` runs on macOS:

```bash
swift run -c release bhaudio models
swift run -c release bhaudio download cadence-masubi-v2-multilingual
swift run -c release bhaudio transcribe audio.wav
swift run -c release bhaudio transcribe audio.wav --model cadence-masubi-v2-multilingual --json --alternatives
swift run -c release bhaudio transcribe audio.wav --model cohere-transcribe-2-nano --json
swift run -c release bhaudio indic-transcribe audio.wav --model-dir /path/to/flex-export --language auto --mode mixed --cached
swift run -c release bhaudio spot audio.wav "Neural Engine" BuilderHelm
swift run -c release bhaudio benchmark cases.json --model cadence-masubi-v2-multilingual --rounds 3
```

Pass `--model-dir <folder> --model <local-id>` to run `transcribe` or `benchmark` against a locally exported folder. `benchmark` takes a JSON array of `{"path": "...", "text": "optional reference"}` and reports real-time factor, p50/p95 latency, and WER.

---

## Performance

### Parakeet 110M (× real time, higher is faster)

| Model | Mac M5, short clips | Mac M5, long audio | iPhone 13, 6 s clip | iPhone 13, 72 s recording |
|---|---:|---:|---:|---:|
| **`.parakeetTdtCtc110M`** | 860× | 791× | 393× (15 ms) | 308× (233 ms) |
| **`.parakeetCtc110M`** | 1,071× | 998× | 604× (10 ms) | 415× (173 ms) |

### 0.6B Multilingual & English models (Apple M5, Neural Engine, Release)

| Model | Download | FLEURS 25-lang Macro WER | Speech Bench v1 WER | Throughput (M5) |
|---|---:|---:|---:|---:|
| **`.cadenceMasubiV2Multilingual`** | 658 MB | **12.73%** | **7.40%** | 151–180× RT |
| **`.parakeetUltra`** | 658 MB | **12.66%** | **7.40%** | 150–182× RT |
| **`.cadenceMasubiMultilingual`** | 1.27 GB | 14.24% | 7.86% | 141–176× RT |
| **`.cadenceSaeEn`** | 542 MB | — (English) | 7.5% | 147× RT |
| **`.parakeetUnifiedEnInt8`** | 705 MB | — (English) | 8.0% | 219× RT |

### Audio pipeline (Apple M5, 24 GB, Release)

| Capability | Model / Preset | Workload | Throughput | Peak Footprint |
|---|---|---|---:|---:|
| **Speech detection** | `SpeechDetector` (Silero VAD v6.2.1) | 1-hour WAV (file stream) | **1,423× RT** (2.53 s) | **11.2 MB** |
| **Offline diarization** | `OfflineDiarizer` (Community-1) | AMI ES2004a (17.5 min) | **334× RT** (3.14 s) | **110 MB** |
| **Live captions** | `LiveCaptioner` (`.ms320` / `.ms1280`) | 71.8 s audio | **68.6× / 172.0× RT** | **39.7 MB** |
| **Meeting diarization** | `MeetingDiarizer` (`.c128SplitW8A8` ANE) | AMI ES2004a (17.5 min) | **506× RT** (2.07 s) | **43.8 MB** |
| **Meeting diarization** | `MeetingDiarizer` (`.offline` GPU) | 1-hour WAV | **1,150× RT** (3.13 s) | **111.7 MB** |

- Detailed per-language tables, accuracy gates, and iPhone numbers live in each Hugging Face model card and under [`Documentation/`](Documentation/AudioPipelineRelease.md).
- First load on a device compiles Core ML packages and caches them; subsequent loads reuse the compiled cache.

---

## Requirements

- iOS 18+ or macOS 15+
- Swift 6 (Xcode 16 or later)
- A device with a Neural Engine for full speed (`computeUnits: .gpu` or `.cpu` also work)
- Apple Silicon Macs (M1 and later; physical Mac validation uses M5)
- Disk: model download plus Core ML compile cache (1 MB for Silero VAD; 21 MB for Community-1; 96–214 MB for Nemotron 3 / EOU; 124 MB–4.26 GB for ASR models)
- Network on first load only, to download pinned models from Hugging Face (or your own mirror)

---

## How it works

```text
Audio file or 16 kHz mono Float32 PCM
  ├── SpeechDetector       → Silero VAD v6.2.1 (256 ms ANE) → speech ranges / live events
  ├── OfflineDiarizer      → Community-1 Segmentation + WeSpeaker + PLDA/VBx + FastCluster → speaker turns & voiceprints
  ├── MeetingDiarizer      → Nemotron 3 (FP16 monolithic or W8A8 ANE split) → multi-track saved/live turns
  ├── LiveCaptioner        → Parakeet Realtime EOU 120M → per-track partial & final captions
  └── SpeechRecognizer / CohereTranscribe / IndicTranscribeFlex
        ├── Parakeet 110M  → mel features → ANE FastConformer → overlapped CPU TDT + CTC + KeywordSpotter
        ├── Parakeet V3 / Ultra / Cadence → 15/30 s ANE encoder → Core ML predictor/joint → TDT, words, alternatives, PhraseBoost
        ├── Parakeet Unified EN → 5–30 s shared-weight ANE ladder → CPU RNN-T + punctuation & word times
        ├── Cohere Transcribe 2 → Accelerate 128-mel → 35 s ANE encoder → 512-slot external-KV FP16 decoder
        └── Indic-Transcribe Flex → Core ML frontend + encoder → greedy / KV-cached Core ML decoder (27 languages)
```

---

## Privacy

BuilderHelmAudio makes one kind of network request: downloading pinned model files from Hugging Face (or your mirror).

| What | Where it goes |
|---|---|
| Audio | Stays on the device. Never uploaded. |
| Transcripts, diarization & voiceprints | Returned to your app. Never stored or uploaded by the SDK. |
| Model files | Downloaded from `huggingface.co` at a pinned commit, or from your mirror via `ModelStore(baseURL:)` |
| Analytics | None |

The package ships an App Store privacy manifest (`PrivacyInfo.xcprivacy`): no tracking, no data collected. It declares one required-reason API, reading the size of downloaded model files in the app's container (`C617.1`).

---

## Development

### Build

```bash
git clone https://github.com/BuilderHelm/BuilderHelmAudio.git
cd BuilderHelmAudio
swift build -c release
```

### Test

```bash
swift test                                                               # unit tests, no model downloads
BUILDERHELM_INTEGRATION=1 swift test -c release --filter RealModelTests  # pinned ASR download & parity tests
BUILDERHELM_INTEGRATION=1 swift test --filter CombinedOfflineWorkflowTests # VAD + diarization + EOU offline suite
bash Scripts/ci-ios.sh                                                   # iOS Simulator build & unit tests
```

The iOS Simulator has no Neural Engine, so its speed is not representative. For device numbers, use the [demo app](#demo-app). Set `BUILDERHELM_TEST_COMPUTE=cpu` for CPU-only integration runs. See [runtime architecture and CI](Documentation/RuntimeArchitecture.md).

### Architecture

```mermaid
flowchart LR
    App[Your app] --> ASR[SpeechRecognizer / CohereTranscribe / IndicTranscribeFlex]
    App --> Pipeline[SpeechDetector / OfflineDiarizer / MeetingDiarizer / LiveCaptioner]
    ASR --> Store[ModelStore]
    Pipeline --> Store
    Store --> HF[(Hugging Face, pinned + SHA-256)]
    ASR --> Parakeet[ParakeetRuntime]
    ASR --> CoreML[Core ML + Accelerate]
    Pipeline --> CoreML
    Pipeline --> FC[BuilderHelmFastCluster]
```

| Target | Responsibility |
|---|---|
| `BuilderHelmAudio` | Public Swift 6 API: ASR adapters (`SpeechRecognizer`, `CohereTranscribe`, `IndicTranscribeFlex`), VAD (`SpeechDetector`), diarization (`OfflineDiarizer`, `SpeakerManager`, `MeetingDiarizer`), live captions (`LiveCaptioner`), and `ModelStore` |
| `ParakeetRuntime` | Core ML + Accelerate Parakeet TDT/CTC/RNN-T runtime, word timing, audio reading, and `PhraseBoost` |
| `BuilderHelmFastCluster` | C++17 hierarchical clustering wrapper backing Community-1 diarization |
| `bhaudio` | macOS command-line tool |
| `BuilderHelmAudioTests` | Unit, download/cancellation, PhraseBoost, Cohere, VAD, diarization, EOU, and offline workflow tests |

### Project layout

```text
BuilderHelmAudio/
├── Sources/
│   ├── BuilderHelmAudio/          # Public API, adapters, VAD, diarization & EOU
│   ├── ParakeetRuntime/           # Core ML + Accelerate Parakeet runtime & PhraseBoost
│   ├── BuilderHelmFastCluster/    # C++17 fastcluster wrapper
│   └── bhaudio/                   # macOS command-line tool
├── Tests/BuilderHelmAudioTests/   # Unit & integration test suites
├── Documentation/                 # Architecture, benchmarks & release docs
├── Scripts/                       # Core ML conversion & export pipelines
├── Examples/BuilderHelmAudioDemo.swiftpm/
└── Resources/Brand/
```

### Demo app

[`Examples/BuilderHelmAudioDemo.swiftpm`](Examples/BuilderHelmAudioDemo.swiftpm) is an iPhone and iPad app for downloading models, transcribing bundled samples or the microphone, spotting keywords, and benchmarking speed. Open it in Xcode, choose your signing team, and run it on a device. See its [README](Examples/BuilderHelmAudioDemo.swiftpm/README.md).

---

## Status

- **0.10.0** — **Cohere Transcribe 2, 2 Nano and Kanso-Speech-1 are 2–4× faster on short clips.** Median time for a FLEURS English clip on Apple M5: Nano 220 → 53 ms, 2.0 470 → 108 ms, Kanso-Speech-1 119 → 53 ms, with no significant change in English word error rate. The default models now carry 10, 20 and 35 s windows that share one set of weights, and a stateful 6-bit decoder. Downloads are smaller (Nano 531 → 432 MB, 2.0 2.29 → 2.11 GB), but macOS keeps a prepared copy of each window, so 2.0 now takes about 11 GB of disk space in total instead of 4.6 GB. Added `prepare(allWindows:)`. Kanso-Speech-1 users need to download the model folder again.
- **0.9.0** — Added **`KansoSpeech`** for [Kanso-Speech-1](https://huggingface.co/BuilderHelm/Kanso-Speech-1) English dictation from a local folder and a faster stateful decoder for Cohere Nano packages that include one. Fixed `OfflineDiarizer` clustering: distinct speakers could be merged into one, the PLDA scale was applied twice, and overlapped speech shaped the speaker clusters. Cancelling a 110M transcription now stops at the next audio window. Corrected five model names in this README.
- **0.8.0** — Added **Cadence Masubi V2** (`.cadenceMasubiV2Multilingual` INT8 658 MB and `.cadenceMasubiV2MultilingualFp16` 1.27 GB), BuilderHelm's second-generation 25-language fine-tune.
- **0.7.0** — Added **Silero VAD v6.2.1** (`SpeechDetector`), **pyannote Community-1** (`OfflineDiarizer` + `SpeakerManager`), **NVIDIA Nemotron 3 Diarization** (`MeetingDiarizer` saved & streaming across 7 presets), **Parakeet Realtime EOU 120M** (`LiveCaptioner`), **Moondream Parakeet Ultra** (`.parakeetUltra` INT8 & FP16), **TDT PhraseBoost** (`boostedTranscript`), and compiled-model caching for `IndicTranscribeFlex`.
- **0.6.0** — Added **Cohere Transcribe 2** (`.cohereTranscribe2Nano`, `.cohereTranscribe2`, and FP16 builds with `CohereTranscribe`, 14 languages, `verbatim`/`clean` modes) and the **Indic-Transcribe Flex** Core ML runtime (`IndicTranscribeFlex` + `bhaudio indic-transcribe`).
- **0.5.0** — Added downloadable **Cadence Masubi** (`.cadenceMasubiMultilingual`).
- **0.4.1** — Added **Cadence Sae** (`.cadenceSaeEn`, 6-bit English fine-tune).
- **0.4.0** — Added **Parakeet Unified EN 0.6B** (FP16 & INT8, RNN-T, 5-window ladder, resident windows on macOS) and independent model variants.
- **0.3.0** — Added V3 token/word timestamps with confidences, ranked alternatives, `prepare()`, and cached compiled loads.
- **0.2.0** — Added multilingual Parakeet V3 FP16, long-recording joins, runtime selection, cancellation, and capability-aware APIs.

Physical validation uses an Apple M5 Mac and iPhone 13; compatibility targets Apple Silicon Macs (M1+, macOS 15+) and iOS 18+. V3 segment timestamps, subtitle formatting, speech synthesis, noise suppression, and echo cancellation remain separate future work.

[File an issue](https://github.com/BuilderHelm/BuilderHelmAudio/issues/new) if something breaks.

---

## License

BuilderHelmAudio code is licensed under [MIT](LICENSE), except for third-party components, including parts of the speech segmentation, diarization, and live caption code, which remain under their own Apache 2.0 and BSD-2-Clause licenses. Their attribution is in the source file headers, and the license texts are bundled in [`Sources/BuilderHelmAudio`](Sources/BuilderHelmAudio). See each model card and [Audio Pipeline Release](Documentation/AudioPipelineRelease.md) for weight licenses, source attribution, and modification notices.

<p align="center">
  <em>Speak. It transcribes. On the device.</em>
</p>

<p align="center">
  <img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:1E66D8,50:13283A,100:0E1B26&height=120&section=footer" alt="" />
</p>
