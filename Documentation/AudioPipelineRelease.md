# Audio Pipeline Release · Speech Detection, Diarization & Live Captions

This document records the pinned Core ML model repositories, SHA-256 provenance, verified Apple Silicon Release benchmarks, and complete Swift examples for the four audio pipeline capabilities in **BuilderHelmAudio**:

1. **Speech Detection** (`SpeechDetector` — Silero VAD v6.2.1)
2. **Offline Speaker Diarization & Voiceprints** (`OfflineDiarizer` + `SpeakerManager` — pyannote Community-1)
3. **Saved & Streaming Meeting Diarization** (`MeetingDiarizer` — NVIDIA Nemotron 3 Diarization)
4. **Live English Meeting Captions** (`LiveCaptioner` — NVIDIA Parakeet Realtime EOU 120M)

All four model repositories are hosted under [`BuilderHelm`](https://huggingface.co/BuilderHelm), downloaded on demand by `ModelStore`, verified per file by SHA-256, and executed completely offline thereafter.

---

## Pinned Model Revisions & Provenance

| Capability | Hugging Face Repository | Pinned Revision | License | Included Runtime Artifacts |
|---|---|---|---|---|
| **Speech Detection** | [`BuilderHelm/Silero-VAD-CoreML`](https://huggingface.co/BuilderHelm/Silero-VAD-CoreML/tree/f954392c503c9d9dcc247b6bc68f794696eb61bf) | `f954392c503c9d9dcc247b6bc68f794696eb61bf` | MIT | Unified 256 ms `.mlmodelc` (1.01 MB) + `.mlpackage`, `provenance.json` |
| **Offline Diarization** | [`BuilderHelm/Speaker-Diarization-Community-1-CoreML`](https://huggingface.co/BuilderHelm/Speaker-Diarization-Community-1-CoreML/tree/55b7df6104b2fd2bfd686bd829f060cee4afc62d) | `55b7df6104b2fd2bfd686bd829f060cee4afc62d` | CC BY 4.0 | `Segmentation`, `FBank`, `Embedding` (selective FP16), `PldaRho` `.mlmodelc` + PLDA JSONs (20.8 MB), `provenance.json` |
| **Live Captions** | [`BuilderHelm/Parakeet-Realtime-EOU-120M-CoreML`](https://huggingface.co/BuilderHelm/Parakeet-Realtime-EOU-120M-CoreML/tree/5645d7f7f87d584a5e0c6431fcf3316a872712d1) | `5645d7f7f87d584a5e0c6431fcf3316a872712d1` | NVIDIA Open Model License | All 3 chunk profiles: `160ms/`, `320ms/`, `1280ms/` (~214 MB each), `vocab.json`, `provenance.json` |
| **Meeting Diarization** | [`BuilderHelm/Nemotron-3-Diarization-CoreML`](https://huggingface.co/BuilderHelm/Nemotron-3-Diarization-CoreML/tree/915680eccdbc294aa7d045e797cfe0857a28edfc) | `915680eccdbc294aa7d045e797cfe0857a28edfc` | OpenMDW-1.1 | 5 `monolithic/v2` FP16 presets (`offline`, `fast128`, `fast32`, `fast`, `low`, ~190 MB each) + 2 `split` W8A8 ANE presets (`c128_split_w8a8`, `s32_split_w8a8`, 95.5 MB each) + `learnable_sil_emb.bin` + `pre_encode_proj_t.bin`, `provenance.json` |

### Upstream Weight Checksums

| Model | Pinned Upstream Source | Upstream Weight SHA-256 |
|---|---|---|
| Silero VAD v6.2.1 | `snakers4/silero-vad@7e30209a3e901f9842f81b225f3e93d8199902b1` (`silero_vad.jit`) | `e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720` |
| Community-1 Segmentation | `pyannote/speaker-diarization-community-1@3533c8cf` (`segmentation/pytorch_model.bin`) | `7ad24338d844fb95985486eb1a464e32d229f6d7a03c9abe60f978bacf3f816e` |
| Community-1 Embedding | `pyannote/speaker-diarization-community-1@3533c8cf` (`embedding/pytorch_model.bin`) | `6f10ff60898a1d185fa22e1d11e0bfa8a92efec811f11bca48cb8cafebefd929` |
| Parakeet Realtime EOU 120M | `nvidia/parakeet_realtime_eou_120m-v1@a7e2b462` (`parakeet_realtime_eou_120m-v1.nemo`) | `6603a22a53b7c1a4bac4736cb24628fb568a7102ba931a28c799e2e72f109893` |
| Nemotron 3 Diarization | `nvidia/Nemotron-3-Diarization@52a43267` (`model.safetensors`) | `c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6` |

Every individual runtime file's exact byte size and SHA-256 digest is verified at download time by [`SileroVadModel.swift`](../Sources/BuilderHelmAudio/SileroVadModel.swift), [`Community1Assets.swift`](../Sources/BuilderHelmAudio/Community1/Community1Assets.swift), [`ParakeetEouAssets.swift`](../Sources/BuilderHelmAudio/ParakeetEOU/ParakeetEouAssets.swift), and [`Nemotron3Assets.swift`](../Sources/BuilderHelmAudio/Nemotron3/Nemotron3Assets.swift).

---

## Verified Benchmarks (Apple M5, 24 GB, macOS 27.3, Release Build)

All measurements ran in isolated Release processes (`BenchBHA`, 2.7 MB binary) on an **Apple M5 Mac, 24 GB RAM, macOS 27.3**. Peak footprint measures `phys_footprint` of the host process.

### 1. Silero VAD v6.2.1 (`SpeechDetector`)

| Workload | Compute | Load Time | Median Wall Time | Throughput | Peak RSS | Peak Footprint | Parity |
|---|---|---:|---:|---:|---:|---:|---|
| 1-hour WAV (file stream, 14,063 chunks) | ANE (`CPU_AND_NE`) | 0.02 s | **2.53 s** | **1,423× RT** | **19.0 MB** | **11.2 MB** | **0-sample drift** (`405 / 405` segments) |

### 2. pyannote Community-1 (`OfflineDiarizer`)

| Workload | Compute | Load Time | Median Wall Time | Throughput | AMI DER (0.25 s) | AMI DER (0 s) | Speakers | Peak Footprint |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AMI ES2004a (17.5 min, 4 speakers) | ANE (`CPU_AND_NE`) | 0.05 s | **3.14 s** | **334× RT** | **24.37%** | **29.12%** | **4 / 4** | **110 MB** |

Accuracy on the full AMI test set (0.8.1, 16 meetings, headset mix, automatic speaker count):

| Scoring | DER | Missed | False alarm | Confusion | Correct speaker count |
|---|---:|---:|---:|---:|---:|
| No collar | **20.30%** | 13.21% | 3.00% | 4.10% | 15 / 16 |
| 0.25 s collar | **12.62%** | 8.28% | 1.59% | 2.76% | 15 / 16 |

DER is pooled over all meetings with overlapped speech scored, using `pyannote.metrics` 3.2.1 and the `only_words` references from [AMI-diarization-setup](https://github.com/BUTSpeechFIT/AMI-diarization-setup). ES2004a scores 22.24% / 13.27% under this protocol; the single-meeting figures in the table above come from an earlier run and are not comparable. Version 0.8.0 scores the same on this set: the 0.8.1 clustering fixes target cases AMI does not exercise.

### 3. Parakeet Realtime EOU 120M (`LiveCaptioner`)

| Profile | Workload | Compute | Median Wall Time | Throughput | Median Chunk | p95 Chunk | `speech.wav` WER | Peak Footprint |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `.ms160` | `long.wav` (71.8 s) | ANE (`CPU_AND_NE`) | 3.68 s | **19.5× RT** | 8.20 ms | 8.50 ms | 5.26% | 40.3 MB |
| **`.ms320`** | `long.wav` (71.8 s) | ANE (`CPU_AND_NE`) | **1.05 s** | **68.6× RT** | **9.34 ms** | **9.70 ms** | **0.00%** | **39.7 MB** |
| `.ms1280` | `long.wav` (71.8 s) | ANE (`CPU_AND_NE`) | **0.42 s** | **172.0× RT** | **7.27 ms** | **7.65 ms** | **0.00%** | **39.4 MB** |

### 4. NVIDIA Nemotron 3 Diarization (`MeetingDiarizer`)

| Preset | Workload | Compute | Weights | Median Wall Time | Throughput | AMI DER (0.25 s) | Speakers | Peak Footprint |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `.offline` | 1-hour WAV | GPU (`ALL`) | 190 MB | **3.13 s** | **1,150× RT** | — | — | **111.7 MB** |
| `.offline` | AMI ES2004a (17.5 min) | GPU (`ALL`) | 190 MB | **0.92 s** | **1,142× RT** | 30.88% | 4 / 4 | 108.3 MB |
| **`.c128SplitW8A8`** | AMI ES2004a (17.5 min) | ANE (`CPU_AND_NE`) | **95.5 MB** | **2.07 s** | **506× RT** | 30.90% | **4 / 4** | **43.8 MB** |
| `.fast128` | AMI ES2004a (17.5 min) | ANE (`CPU_AND_NE`) | 190 MB | 2.49 s | 422× RT | 30.95% | 4 / 4 | **25.4 MB** |
| **`.fast32SplitW8A8`** | AMI ES2004a (17.5 min) | ANE (`CPU_AND_NE`) | **95.5 MB** | **4.47 s** | **235× RT** | **30.74%** | **4 / 4** | **21.3 MB** |
| `.fast32` | AMI ES2004a (17.5 min) | ANE (`CPU_AND_NE`) | 190 MB | 5.31 s | 198× RT | **30.74%** | 4 / 4 | 45.1 MB |
| `.fast` | AMI ES2004a (17.5 min) | ANE (`CPU_AND_NE`) | 190 MB | 16.08 s | 65× RT | 31.00% | 4 / 4 | 42.7 MB |
| `.low` | AMI ES2004a (17.5 min) | ANE (`CPU_AND_NE`) | 190 MB | 44.52 s | 24× RT | 31.03% | 4 / 4 | 26.8 MB |

---

## Swift Examples

### 1. Speech Detection (Offline File & Live Streaming)

```swift
import BuilderHelmAudio
import Foundation

let detector = try await SpeechDetector.load(computeUnits: .neuralEngine)

// O(1)-memory file scan
let ranges = try await detector.detectSpeech(file: audioURL)

// Stateful 256 ms live chunk streaming (4,096 samples @ 16 kHz)
var state = detector.makeStreamState()
let config = SpeechSegmentationConfig(threshold: 0.5, minSilenceDurationSeconds: 0.3)
for chunk in live256msChunks {
    let step = try await detector.processStreamingChunk(chunk, state: state, config: config)
    state = step.state
    if let event = step.event {
        print(event.kind, event.seconds)
    }
}
```

### 2. Offline Speaker Diarization & Persistent Voiceprints

```swift
import BuilderHelmAudio
import Foundation

let config = OfflineDiarizerConfiguration(minSpeakers: 2, maxSpeakers: 6)
let diarizer = try await OfflineDiarizer.load(computeUnits: .neuralEngine, configuration: config)
let result = try await diarizer.diarizeDetailed(file: importedFileURL)

// Optional cross-meeting speaker recognition
let speakers = SpeakerManager()
let namedTurns = await speakers.assignSpeakers(to: result)
try await speakers.save(to: voiceprintsJSONURL)
```

### 3. Live Meeting Captions (Dual-Track Parakeet EOU 120M)

```swift
import BuilderHelmAudio

// Load once (.ms160, .ms320, or .ms1280) and spawn isolated per-track sessions
let captioner = try await LiveCaptioner.load(profile: .ms320, computeUnits: .neuralEngine)
let micSession = try captioner.makeSession(track: .microphone, eouDebounceMilliseconds: 1_280)
let callSession = try captioner.makeSession(track: .callAudio, eouDebounceMilliseconds: 1_280)

for update in try await micSession.append(samples: micChunk, at: timelineStartSeconds) {
    print(update.kind, update.startSeconds, update.text)
}

// Flush trailing speech on stop or capture restart
let flushedOnRestart = try await micSession.handleCaptureRestart(at: resumedTimelineSeconds)
let finalMicPhrase = try await micSession.finish()
let finalCallPhrase = try await callSession.finish()
```

### 4. Saved & Live Meeting Diarization (Nemotron 3)

```swift
import BuilderHelmAudio
import Foundation

// Saved dual-track meeting diarization (handles capture interruptions via ordered segments)
let diarizer = try await MeetingDiarizer.load(preset: .c128SplitW8A8)
let turns = try await diarizer.diarize(tracks: [
    MeetingTrackInput(track: .microphone, segments: [
        MeetingAudioSegment(file: micPart1URL, meetingStartSeconds: 0),
        MeetingAudioSegment(file: micPart2URL, meetingStartSeconds: 42.5),
    ]),
    MeetingTrackInput(track: .callAudio, file: callAudioURL),
])

// Real-time streaming diarization session
let liveDiarizer = try await MeetingDiarizer.load(preset: .fast32SplitW8A8)
let session = try liveDiarizer.makeStreamingSession()
for chunk in liveAudioChunks {
    let updates = try await session.append(samples: chunk)
    if let latest = updates.last {
        print("Active turns up to \(latest.endSeconds)s:", latest.turns.count)
    }
}
let finalTurns = try await session.finish()
```

### 5. Combined Offline Recording, Captioning & Final Labeling Workflow

```swift
import BuilderHelmAudio
import Foundation

// Pre-download once (runs 100% offline on subsequent launches)
let store = ModelStore()
let detector = try await SpeechDetector.load(store: store)
let captioner = try await LiveCaptioner.load(profile: .ms320, store: store)
let meetingDiarizer = try await MeetingDiarizer.load(preset: .c128SplitW8A8, store: store)

// During recording: stream PCM to disk AND feed live caption sessions.
// Isolate captioning errors so audio recording always persists to disk.
let micCaption = try captioner.makeSession(track: .microphone)
do {
    _ = try await micCaption.append(samples: chunk, at: chunkStartSeconds)
} catch {
    // Log degradation; keep writing audio to disk.
}

// On stop: flush trailing captions, verify speech activity, then run final speaker labeling.
// If final labeling fails, the saved audio files and transcript remain intact for retry.
let trailingCaption = try? await micCaption.finish()
let speechRanges = try? await detector.detectSpeech(file: savedMicURL)
let speakerTurns = try? await meetingDiarizer.diarize(tracks: [
    MeetingTrackInput(track: .microphone, file: savedMicURL),
    MeetingTrackInput(track: .callAudio, file: savedCallURL),
])
```

---

## Offline & Fault-Tolerance Validation

Run the full live download + offline verification suite on Apple Silicon:

```bash
BUILDERHELM_INTEGRATION=1 swift test --filter "CombinedOfflineWorkflowTests"
```

This downloads all four pinned `BuilderHelm/*` repositories into an isolated store, switches to an unreachable offline store (`http://127.0.0.1:1`), and verifies that `SpeechDetector`, `OfflineDiarizer` + `SpeakerManager`, `LiveCaptioner`, and `MeetingDiarizer` all execute offline end-to-end.
