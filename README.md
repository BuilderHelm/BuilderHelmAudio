<p align="center">
  <img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0E1B26,50:1E66D8,100:13283A&height=190&section=header&text=BuilderHelmAudio&fontSize=52&fontColor=FEFEFF&animation=fadeIn&fontAlignY=36&desc=On-device%20speech%20recognition%20for%20iOS%20and%20macOS&descAlignY=60&descSize=18" alt="BuilderHelmAudio — on-device speech recognition for iOS and macOS" />
</p>

<p align="center">
  <img src="Resources/Brand/BuilderHelmLogo.png" width="120" alt="BuilderHelm logo">
</p>

<p align="center">
  <a href="https://git.io/typing-svg">
    <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=20&duration=3200&pause=900&color=8C8CFF&center=true&vCenter=true&width=780&lines=Speech+to+text+on+the+Neural+Engine.;One+call+to+load.+One+call+to+transcribe.;No+audio+leaves+the+device." alt="Speech to text on the Neural Engine." />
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
  <img src="https://img.shields.io/badge/Models-Parakeet%20TDT%20%7C%20Parakeet%20CTC-1E66D8?style=for-the-badge" alt="Supported models">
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
  <a href="#development">Development</a>
</p>

BuilderHelmAudio is a Swift package for speech recognition on iPhone, iPad and Mac. Load a model, pass it a recording, and get a transcript. The English TDT + CTC model also returns token times.

It downloads [BuilderHelm's Parakeet models](https://huggingface.co/BuilderHelm) from Hugging Face, checks every file against a pinned SHA-256, keeps them on the device and runs them locally on the Neural Engine. No audio leaves the device.

```swift
let recognizer = try await SpeechRecognizer.load(.parakeetTdtCtc110M)
let transcript = try await recognizer.transcribe(file: audioURL)
print(transcript.text)
```

---

## Features

- **Fast English models** — about 1,000× real time on a Mac (M5), 400–600× on an iPhone 13.
- **Multilingual** — Parakeet V3 recognizes 25 European languages with original FP16 weights.
- **English with punctuation** — Parakeet Unified writes punctuation and capitalization, matches NVIDIA's original model's accuracy, and stays fast while the GPU is busy.
- **English accuracy** — 2.46% WER on LibriSpeech test-clean (110M TDT).
- **Simple** — one call to download and load, one call to transcribe.
- **Token and word times** — the 110M TDT + CTC model returns token times and a CTC transcript from the same pass; V3 returns token times and words with start, end and confidence.
- **Keyword spotting** — find names and terms in audio, with start and end times. No tokenizer needed.
- **Verified downloads** — every file is pinned to a Hugging Face commit and checked by SHA-256. Interrupted downloads resume file by file.
- **Any audio** — any format AVFoundation reads, or raw samples; converted to 16 kHz mono.
- **Any length** — long recordings are split into overlapping windows and joined without repeating words.
- **Command line** — `bhaudio` transcribes, spots keywords and benchmarks on macOS.

---

## Supported models

| Model | Best for | Output | Download | Model card |
|---|---|---|---:|---|
| **`.parakeetTdtCtc110M`** | Transcription with token times | TDT text + token times, CTC text | 144 MB | [Parakeet-TDT-CTC-110M-CoreML](https://huggingface.co/BuilderHelm/Parakeet-TDT-CTC-110M-CoreML) |
| **`.parakeetCtc110M`** | Fastest transcription, keyword spotting | CTC text | 124 MB | [Parakeet-CTC-110M-CoreML](https://huggingface.co/BuilderHelm/Parakeet-CTC-110M-CoreML) |
| **`.parakeetTdtV3`** | Transcription in 25 languages | TDT text | 1.27 GB | [Parakeet-TDT-0.6B-V3-CoreML](https://huggingface.co/BuilderHelm/Parakeet-TDT-0.6B-V3-CoreML) |
| **`.parakeetUltra`** | Fast multilingual transcription in 25 languages (INT8 encoder) | TDT text + token and word times | 658 MB | [Parakeet-Ultra-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Ultra-CoreML) |
| **`.parakeetUltraFp16`** | The same, unquantized FP16 encoder | TDT text + token and word times | 1.27 GB | [Parakeet-Ultra-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Ultra-CoreML) |
| **`.cadenceSaeEn`** | English dictation, accented and Indian English | TDT text + token and word times | 0.54 GB | [Cadence-Sae-EN](https://huggingface.co/BuilderHelm/Cadence-Sae-EN) |
| **`.cadenceMasubiMultilingual`** | Multilingual dictation in 25 languages | TDT text + token and word times | 1.27 GB | [Cadence-Masubi-Multilingual-CoreML](https://huggingface.co/BuilderHelm/Cadence-Masubi-Multilingual-CoreML) |
| **`.cadenceMasubiV2Multilingual`** | Second-generation multilingual dictation in 25 languages (INT8 encoder) | TDT text + token and word times | 658 MB | [Cadence-Masubi-V2-Multilingual-CoreML](https://huggingface.co/BuilderHelm/Cadence-Masubi-V2-Multilingual-CoreML) |
| **`.cadenceMasubiV2MultilingualFp16`** | The same, unquantized FP16 encoder | TDT text + token and word times | 1.27 GB | [Cadence-Masubi-V2-Multilingual-CoreML](https://huggingface.co/BuilderHelm/Cadence-Masubi-V2-Multilingual-CoreML) |
| **`.parakeetUnifiedEnInt8`** | English dictation with punctuation | RNN-T text + token and word times | 0.71 GB | [Parakeet-Unified-EN-0.6B-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Unified-EN-0.6B-CoreML) |
| **`.parakeetUnifiedEn`** | The same, unquantized FP16 encoder | RNN-T text + token and word times | 1.34 GB | [Parakeet-Unified-EN-0.6B-CoreML](https://huggingface.co/BuilderHelm/Parakeet-Unified-EN-0.6B-CoreML) |

The two 110M models are English-only conversions of NVIDIA's [Parakeet-TDT-CTC-110M](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) with INT8 encoders. V3 converts [Parakeet-TDT-0.6B-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) with unquantized FP16 weights; evaluated INT8/INT4 candidates failed the language accuracy gates. Parakeet Unified converts [parakeet-unified-en-0.6b](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) (offline mode) in two downloads from one repository: an unquantized FP16 encoder, and a weight-only INT8 encoder with the same accuracy. Cadence Sae is BuilderHelm's English fine-tune of V3 (top 8 encoder layers, predictor and joint, trained on accented English and meeting speech) with a 6-bit palettized encoder; it runs on the V3 runtime. Each descriptor pins an immutable Hugging Face commit and every file's SHA-256.

---

## Installation

**Xcode:** choose **File → Add Package Dependencies…** and enter:

```text
https://github.com/BuilderHelm/BuilderHelmAudio
```

**Swift Package Manager:** add it to `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/BuilderHelm/BuilderHelmAudio", from: "0.3.0"),
],
targets: [
    .target(name: "MyApp", dependencies: ["BuilderHelmAudio"]),
]
```

---

Upgrading from 0.1.1: see [0.2 migration notes](Documentation/Migration-0.2.md), including added error cases and capability-aware model iteration.

## Usage

### Transcribe a file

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

Any format AVFoundation reads works (WAV, M4A, MP3, CAF and more). Long files are read in blocks, so they don't need to fit in memory.

Load the recognizer once and reuse it. Calls run off the caller's thread, one at a time, so one instance can be shared.

### Recognize 25 languages with V3

```swift
let recognizer = try await SpeechRecognizer.load(.parakeetTdtV3)
let transcript = try await recognizer.transcribe(file: audioURL)
print(transcript.text)
```

V3 automatically recognizes Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian.

Offline recordings have no fixed duration limit. Short requests use a 15-second function; longer requests use a shared-weight 30-second function, with quiet-pause cuts and overlap token matching. Reuse one recognizer: the first request at a different window size may incur preparation cost. V3 returns text, token times and `words` (start, end and confidence, NeMo-compatible), with `ctcTranscript == nil`. `alternatives(samples:beamSize:nbest:)` returns ranked beam-search candidates for recordings of at most 30 s. CTC probabilities, keyword spotting, segment timestamps and live partial results are unavailable.

The Neural Engine compiles each V3 window the first time an app loads it on a macOS build, which takes about 20 s. Call `prepare()` once after loading (for example during setup) so the first recording does not wait for it. Later loads take about 0.1 s: files verified once are not re-hashed until they change. See [V3 validation and limitations](Documentation/ParakeetV3.md).

### English in a smaller download: Cadence Sae

```swift
let recognizer = try await SpeechRecognizer.load(.cadenceSaeEn)
try await recognizer.prepare()
let transcript = try await recognizer.transcribe(file: audioURL)
print(transcript.text)
```

Cadence Sae uses the V3 runtime, windows and API: text, token times, `words` and ranked alternatives, with no CTC. It is English only and a 0.54 GB download, 43% of V3's. On ZenVoice Speech Bench v1 (M5) it scores 7.5% WER at 147× real time with a typical delay of 0.05 s, level with V3 overall and better on meetings. On iPhone 13 it runs about 40× real time. See [Cadence Sae](Documentation/CadenceSae.md).

### English with punctuation: Parakeet Unified

```swift
let recognizer = try await SpeechRecognizer.load(.parakeetUnifiedEnInt8)
try await recognizer.prepare()
let transcript = try await recognizer.transcribe(file: audioURL)
print(transcript.text)   // "Hi Kabir, I am out of office until the 15th."
```

Each request uses the smallest of five shared-weight windows (5, 10, 15, 20 or 30 s), and on the Mac every window stays loaded, so recordings of different lengths never reload the encoder. Longer recordings use 30-second windows with the same quiet-pause cuts and overlap matching as V3. Unified returns text, token times and `words` with start, end and confidence, following NeMo's RNN-T timestamps; CTC, keyword spotting and ranked alternatives are unavailable. The first load after installation or a macOS update compiles the five windows, about 45 s on M5 for INT8; call `prepare()` during setup. On ZenVoice Speech Bench v1 (M5) the INT8 download scores 8.0% WER at 219× real time with a typical delay of 0.03 s. See [Parakeet Unified](Documentation/ParakeetUnified.md).

### Transcribe samples

```swift
let transcript = try await recognizer.transcribe(samples: samples16kHzMono)
```

Samples must be 16 kHz mono `Float`. `SpeechRecognizer.loadAudio(_:)` converts any supported file to that format.

### Detect speech

```swift
import BuilderHelmAudio

let detector = try await SpeechDetector.load()
let speech = try await detector.detectSpeech(file: audioURL)
for range in speech {
    print(range.startSeconds, range.endSeconds)
}
```

`detectSpeech(samples:)` accepts mono 16 kHz Float32 PCM. Both entry points return half-open speech ranges with sample offsets and seconds on the input timeline. The file API reads audio in blocks. `SpeechDetector.load()` downloads the pinned Silero VAD v6.2.1 Core ML model on first use. Detection runs locally. Use `SpeechDetector(modelURL:)` off the main thread to open a local copy of the compiled model.

The detector downloads and verifies the pinned [BuilderHelm Silero VAD v6.2.1 Core ML model](https://huggingface.co/BuilderHelm/Silero-VAD-CoreML/tree/f954392c503c9d9dcc247b6bc68f794696eb61bf) (MIT license) and also supports stateful live chunk streaming via `makeStreamState()` / `processStreamingChunk(_:state:config:)`, raw probabilities, and `extractSpeechAudio(samples:config:)`.

### Diarize speakers

```swift
import BuilderHelmAudio

let diarizer = try await OfflineDiarizer.load()
let turns = try await diarizer.diarize(file: audioURL)
for turn in turns {
    print("Speaker \(turn.speaker):", turn.startSeconds, turn.endSeconds)
}
```

`diarize(samples:)` accepts mono 16 kHz Float32 PCM. Both entry points return speaker turns numbered in order of first appearance on the input timeline, preserving overlapping turns from different speakers. `diarize(file:)` uses a hybrid in-memory / disk-backed audio source (configurable via `OfflineDiarizerConfiguration`). `OfflineDiarizer.load()` downloads and verifies the pinned [BuilderHelm pyannote Community-1 Core ML snapshot](https://huggingface.co/BuilderHelm/Speaker-Diarization-Community-1-CoreML/tree/55b7df6104b2fd2bfd686bd829f060cee4afc62d) on first use and runs locally thereafter.

Use `diarizeDetailed(...)` to retrieve 256-dim WeSpeaker speaker embeddings alongside turns, and pair with `SpeakerManager` for persistent cross-meeting speaker recognition.

### Diarize saved meetings (Nemotron 3)

```swift
import BuilderHelmAudio

let diarizer = try await MeetingDiarizer.load()
let turns = try await diarizer.diarize(tracks: [
    MeetingTrackInput(track: .microphone, file: micURL),
    MeetingTrackInput(track: .callAudio, file: callURL),
])
for turn in turns {
    print(turn.track.rawValue, "Speaker \(turn.speaker):", turn.startSeconds, turn.endSeconds)
}
```

`MeetingDiarizer` uses the pinned [BuilderHelm NVIDIA Nemotron 3 Diarization Core ML repository](https://huggingface.co/BuilderHelm/Nemotron-3-Diarization-CoreML/tree/915680eccdbc294aa7d045e797cfe0857a28edfc) across all 7 monolithic FP16 and split-graph W8A8 ANE presets (`.offline`, `.fast128`, `.fast32`, `.fast`, `.low`, `.c128SplitW8A8`, `.fast32SplitW8A8`; up to 8 speakers per track). It streams audio in bounded blocks, supports real-time streaming sessions via `makeStreamingSession()`, keeps independent model state per capture track, handles capture interruptions via ordered `MeetingAudioSegment` spans, and preserves overlapping turns on the unified meeting timeline. Weights are released under OpenMDW-1.1.

### Live meeting captions (Parakeet EOU 120M)

```swift
import BuilderHelmAudio

let captioner = try await LiveCaptioner.load(profile: .ms160)
let micSession = try captioner.makeSession(track: .microphone)
let callSession = try captioner.makeSession(track: .callAudio)

for update in try await micSession.append(samples: pcmChunk) {
    print(update.kind, update.text)
}
if let finalUtterance = try await micSession.finish() {
    print("Final:", finalUtterance.text)
}
```

`LiveCaptioner` loads any pinned profile (`.ms160`, `.ms320`, `.ms1280`) from [BuilderHelm Parakeet Realtime EOU 120M Core ML](https://huggingface.co/BuilderHelm/Parakeet-Realtime-EOU-120M-CoreML/tree/5645d7f7f87d584a5e0c6431fcf3316a872712d1) once and spawns isolated `LiveCaptionSession` instances per capture track. Each session emits `.partial` and debounced `.final` English utterances with token & EOU timestamps, flushes any in-progress phrase on `finish()` or `handleCaptureRestart(at:)`, and replays audio buffered during the EOU debounce window so following speech is not lost. Weights are released under the NVIDIA Open Model License.

See [Audio Pipeline Release](Documentation/AudioPipelineRelease.md) for the complete pinned revisions, SHA-256 checksums, Apple M5 Release benchmarks, and combined offline workflow examples across all four capabilities.

### Keyword spotting

```swift
let recognizer = try await SpeechRecognizer.load(.parakeetCtc110M)
let hits = try await recognizer.spot(["BuilderHelm", "Neural Engine"], inFile: audioURL)
for hit in hits {
    print(hit.keyword, hit.score, hit.start, hit.end)   // score near 0 = confident
}
```

Phrases are case-sensitive. The default threshold is −1; spoken words usually score above −0.1. To score many phrase lists against one recording, transcribe once and reuse the probabilities:

```swift
let transcript = try await recognizer.transcribe(file: audioURL, includeCtcLogProbabilities: true)
let hits = recognizer.keywordSpotter.detect(["Christmas", "Mediterranean"], in: transcript.ctcLogProbabilities!)
```

### Decoding mode and compute units

```swift
// CTC only on the TDT + CTC model: skips the TDT decoder
let fast = try await SpeechRecognizer.load(.parakeetTdtCtc110M, mode: .ctc)

// Run the encoder on the GPU or CPU instead of the Neural Engine
let gpu = try await SpeechRecognizer.load(.parakeetCtc110M, computeUnits: .gpu)
```

The Neural Engine (`.neuralEngine`, the default) is fastest on iPhone and Mac.

### Model storage

Models are kept in `Application Support/BuilderHelmAudio`, excluded from iCloud backup on iOS:

```swift
let store = ModelStore.shared
store.isDownloaded(.parakeetCtc110M)
try await store.download(.parakeetCtc110M) { print($0.fraction) }
try await store.verify(.parakeetCtc110M)     // re-hash every file
try await store.remove(.parakeetCtc110M)
```

A file that fails its checksum is discarded. To download from a mirror with the same `<repo>/resolve/<revision>/<path>` layout, use `ModelStore(baseURL:)`.

### Ship a model inside your app

Bundle a model folder and load it directly. Nothing is downloaded:

```swift
let recognizer = try SpeechRecognizer(directory: bundledModelFolder, model: .parakeetCtc110M)
```

This initializer blocks while CoreML loads the model; call it off the main thread.

### Errors

| `BuilderHelmAudioError` | When |
|---|---|
| `.downloadFailed(file:status:)` | A model file could not be downloaded |
| `.checksumMismatch(file:)` | A downloaded file did not match its pinned SHA-256; it was discarded |
| `.unsupportedAudio(_:)` | AVFoundation could not read the audio |
| `.modelLoadFailed(_:)` | CoreML could not load the model |
| `.unsupportedArchitecture(_:)` | No SDK adapter implements the model's runtime family |
| `.unsupportedOperation(_:)` | The model/mode lacks a requested capability |
| `.invalidModelConfiguration(_:)` | Metadata does not match the selected runtime |
| `.invalidCtcConfiguration(_:)` | Invalid CTC layout, probability dimensions or vocabulary size |

Cancellation of an async load, download or transcription reports `CancellationError`.
Synchronous CoreML work already running may finish before cancellation is observed.

---

## API reference

| API | Purpose |
|---|---|
| `SpeechRecognizer.load(_:mode:computeUnits:store:progress:)` | Download if needed, then load a model |
| `SpeechRecognizer(directory:model:mode:computeUnits:compiledModelsDirectory:)` | Load a model folder you manage |
| `transcribe(file:includeCtcLogProbabilities:)` | Transcribe an audio file |
| `transcribe(samples:includeCtcLogProbabilities:)` | Transcribe 16 kHz mono samples |
| `spot(_:inFile:threshold:)` | Find keywords in an audio file |
| `keywordSpotter.detect(_:in:threshold:)` | Find keywords in saved CTC probabilities |
| `capabilities`, `keywordSpotterIfAvailable` | Check which outputs/operations the selected runtime supports |
| `prepare()` | Compile and run every model function once, so the first request doesn't pay for it |
| `alternatives(samples:beamSize:nbest:)` | Ranked beam-search candidates (V3, at most 30 s) |
| `SpeechRecognizer.loadAudio(_:)` | Read any supported file as 16 kHz mono samples |
| `ModelStore.shared` | `download`, `isDownloaded`, `verify`, `remove`, `directory(for:)` |
| `AsrModel.all`, `AsrModel.named(_:)` | List models, or look one up by id |

| `Transcript` | |
|---|---|
| `text` | TDT transcript (CTC on CTC-only models) |
| `ctcText` | CTC transcript, kept as a String for compatibility |
| `ctcTranscript` | Optional CTC output; nil means the runtime has no CTC output |
| `tokens` | `[TimedToken]` when the selected model supports token timestamps; otherwise empty |
| `words` | `[TimedWord]` (text, start, end, confidence) when the model supports word timestamps; otherwise empty |
| `duration`, `processingTime`, `realTimeFactor` | Audio length, processing time and speed |
| `ctcLogProbabilities` | Per-frame CTC probabilities, when requested |

---

## Command line

`bhaudio` runs on macOS:

```bash
swift run -c release bhaudio models
swift run -c release bhaudio transcribe audio.wav
swift run -c release bhaudio transcribe audio.wav --model parakeet-ctc-110m --json
swift run -c release bhaudio transcribe multilingual.wav --model parakeet-tdt-0.6b-v3 --json
swift run -c release bhaudio spot audio.wav "Neural Engine" BuilderHelm
swift run -c release bhaudio benchmark cases.json --rounds 3
```

`benchmark` takes a JSON array of `{"path": "...", "text": "optional reference"}` and reports real-time factor, latency percentiles and WER.

---

## Performance

110M speed, × real time (higher is faster):

| Model | Mac M5, short clips | Mac M5, long audio | iPhone 13, 6 s clip | iPhone 13, 72 s recording |
|---|---:|---:|---:|---:|
| **`.parakeetTdtCtc110M`** | 860× | 791× | 393× (15 ms) | 308× (233 ms) |
| **`.parakeetCtc110M`** | 1,071× | 998× | 604× (10 ms) | 415× (173 ms) |

- **Mac** numbers and accuracy are from the model cards: [TDT + CTC](https://huggingface.co/BuilderHelm/Parakeet-TDT-CTC-110M-CoreML), [CTC](https://huggingface.co/BuilderHelm/Parakeet-CTC-110M-CoreML).
- **iPhone 13** numbers are the median of 10 runs of the demo app's samples on iOS 27.2; transcripts match the Mac word for word.
- **First load** on a device also compiles the model for CoreML. Later loads reuse the compiled copy.

---

## Requirements

- iOS 18+ or macOS 15+
- Swift 6 (Xcode 16 or later)
- A device with a Neural Engine for full speed; `computeUnits: .gpu` or `.cpu` also work
- Apple Silicon Macs: M1 and later; physical Mac validation uses M5. Other-chip performance is unmeasured.
- Disk: model download plus additional space for CoreML compilation (124–144 MB downloads for 110M; 1.27 GB for V3; 0.71 or 1.34 GB for Parakeet Unified)
- Network on first load only, to download the model from Hugging Face

---

## How it works

```text
Audio file or samples
  → 16 kHz mono
  → log-mel features (CPU)
  → FastConformer encoder (Neural Engine), in overlapping windows for long audio
  → TDT decoder (CPU, Accelerate) and greedy CTC
  → transcript, token times, keyword hits
```

The 110M pipeline overlaps CPU decoding with the next encoder window. V3 processes bounded windows sequentially, retaining one encoder function and reusable output buffers. Its original LSTM predictor and joint are CoreML models; it returns TDT text without CTC or public token times.

---

## Privacy

BuilderHelmAudio makes one kind of network request: downloading model files from Hugging Face.

| What | Where it goes |
|---|---|
| Audio | Stays on the device. Never uploaded. |
| Transcripts | Returned to your app. Never stored or uploaded by the SDK. |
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
swift test                                   # unit tests, no model downloads
BUILDERHELM_INTEGRATION=1 swift test -c release --filter RealModelTests
bash Scripts/ci-ios.sh                        # selects an installed compatible iPhone simulator
```

The iOS Simulator has no Neural Engine, so its speed is not representative. For device numbers, use the [demo app](#demo-app).

Automatic CI covers macOS/iOS unit tests and a separate real-model integration check for runtime/test changes, including all three published descriptors.
See [runtime architecture and CI](Documentation/RuntimeArchitecture.md) and [milestone 1 validation](Documentation/Milestone1Validation.md).
Real-model tests use pinned files; set `BUILDERHELM_TEST_COMPUTE=cpu` for CPU-only inference.

### Architecture

```mermaid
flowchart LR
    App[Your app] --> Recognizer[SpeechRecognizer]
    Recognizer --> Store[ModelStore]
    Store --> HF[(Hugging Face, pinned + SHA-256)]
    Recognizer --> Factory[Runtime selection from model metadata]
    Factory --> Adapter[110M adapter]
    Adapter --> Runtime[ParakeetRuntime]
    Factory --> V3[V3 adapter]
    V3 --> V3Runtime[ParakeetTdtV3]
    Runtime --> ANE[Encoder on the Neural Engine]
    Runtime --> CPU[TDT + CTC decoding on the CPU]
    Recognizer --> Spotter[KeywordSpotter]
```

| Target | Responsibility |
|---|---|
| `BuilderHelmAudio` | Public API, model capabilities, internal runtime selection and adapters |
| `ParakeetRuntime` | CoreML + Accelerate Parakeet runtime, shared with the BuilderHelm model repositories |
| `bhaudio` | Command-line tool for macOS |
| `BuilderHelmAudioTests` | Unit, download and long-audio pipeline tests |

### Project layout

```text
BuilderHelmAudio/
├── Sources/
│   ├── BuilderHelmAudio/     # Public API
│   ├── ParakeetRuntime/      # CoreML + Accelerate runtime
│   └── bhaudio/              # Command-line tool
├── Tests/BuilderHelmAudioTests/
├── Examples/BuilderHelmAudioDemo.swiftpm/
└── Resources/Brand/
```

### Demo app

[`Examples/BuilderHelmAudioDemo.swiftpm`](Examples/BuilderHelmAudioDemo.swiftpm) is a small iPhone and iPad app: download a model, transcribe the bundled samples or the microphone, spot keywords and benchmark speed. Open it in Xcode, pick your team under **Signing & Capabilities**, and run it on a device. See its [README](Examples/BuilderHelmAudioDemo.swiftpm/README.md).

---

## Status

Version 0.5.0 adds downloadable Cadence Masubi (`.cadenceMasubiMultilingual`), a multilingual FP16 V3 fine-tune. Version 0.4.1 added Cadence Sae (`.cadenceSaeEn`), an English V3 fine-tune with a 6-bit encoder, and lets V3-architecture models advertise a subset of V3's languages. Version 0.4.0 added Parakeet Unified EN (FP16 and INT8 encoder downloads, RNN-T decoding, a five-window ladder, CPU decoding and resident windows on macOS) and independent model variants. Version 0.3.0 added V3 token and word timestamps with confidences, ranked alternatives, `prepare()` and faster repeat loads. Version 0.2.0 added the multilingual V3 FP16 model, long-recording joins, runtime selection, cancellation and capability-aware APIs. Physical validation uses an Apple M5 Mac (macOS 27.2) and iPhone 13 (iOS 27.2). The compatibility target is all Apple Silicon Macs, M1 onward, with macOS 15+, and iOS 18+. See [V3 validation](Documentation/ParakeetV3.md) for accuracy, quantization decisions, sustained testing and coverage limits.

V3 segment timestamps, subtitles, streaming diarization, speech synthesis, noise suppression and echo cancellation are separate future work.

[File an issue](https://github.com/BuilderHelm/BuilderHelmAudio/issues/new) if something breaks.

---

## License

BuilderHelmAudio code is licensed under [MIT](LICENSE). Speech segmentation and offline diarization components adapted from FluidAudio, VBx, and fastcluster are licensed under [Apache 2.0](Sources/BuilderHelmAudio/FluidAudio-LICENSE.txt), [VBx](Sources/BuilderHelmAudio/vbx-LICENSE.txt), and [BSD-2-Clause](Sources/BuilderHelmAudio/fastcluster-LICENSE.txt). See each model card for weight licenses, source attribution, and modification notices.

<p align="center">
  <em>Speak. It transcribes. On the device.</em>
</p>

<p align="center">
  <img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:1E66D8,50:13283A,100:0E1B26&height=120&section=footer" alt="" />
</p>
