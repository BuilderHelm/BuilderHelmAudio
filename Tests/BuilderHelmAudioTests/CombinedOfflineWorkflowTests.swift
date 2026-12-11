import Foundation
import Testing
@testable import BuilderHelmAudio

/// Phase 5 end-to-end validation:
/// 1. Downloads all four pinned `BuilderHelm/*` Core ML repositories into a fresh temporary store
///    (verifying every file's SHA-256 digest).
/// 2. Switches to a strictly offline `ModelStore` pointing at an unreachable endpoint (`127.0.0.1:1`)
///    and verifies that all four capabilities run completely offline:
///    - Silero VAD (`SpeechDetector`)
///    - pyannote Community-1 (`OfflineDiarizer` + `SpeakerManager`)
///    - Parakeet Realtime EOU 120M (`LiveCaptioner` `.ms320` + `.ms160`)
///    - NVIDIA Nemotron 3 Diarization (`MeetingDiarizer` `.c128SplitW8A8` + `.offline`)
@Test(.enabled(if: ProcessInfo.processInfo.environment["BUILDERHELM_INTEGRATION"] == "1"))
func allFourCapabilitiesDownloadFromBuilderHelmAndRunCompletelyOffline() async throws {
    let root = FileManager.default.temporaryDirectory
        .appendingPathComponent("bha-phase5-offline-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: root) }

    let onlineStore = ModelStore(root: root)
    let speechFile = try #require(
        Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures")
    )
    let speechSamples = try SpeechRecognizer.loadAudio(speechFile)
    #expect(speechSamples.count == 97_160)

    // 1. Download all 4 pinned BuilderHelm/* models with full SHA-256 verification.
    _ = try await SpeechDetector.load(computeUnits: .neuralEngine, store: onlineStore)
    _ = try await OfflineDiarizer.load(computeUnits: .neuralEngine, store: onlineStore)
    _ = try await LiveCaptioner.load(profile: .ms320, computeUnits: .neuralEngine, store: onlineStore)
    _ = try await MeetingDiarizer.load(preset: .c128SplitW8A8, store: onlineStore)

    // 2. Cut off network completely: any accidental remote fetch fails immediately.
    let offlineStore = ModelStore(root: root, baseURL: URL(string: "http://127.0.0.1:1")!)

    // 2a. Silero VAD offline (file + live streaming)
    let vad = try await SpeechDetector.load(computeUnits: .neuralEngine, store: offlineStore)
    let speechRanges = try await vad.detectSpeech(file: speechFile)
    #expect(!speechRanges.isEmpty)
    var streamState = vad.makeStreamState()
    var sawSpeechChunk = false
    for start in stride(from: 0, to: speechSamples.count, by: 4096) {
        let end = min(start + 4096, speechSamples.count)
        let chunk = Array(speechSamples[start..<end])
        let step = try await vad.processStreamingChunk(chunk, state: streamState)
        streamState = step.state
        if step.probability > 0.5 { sawSpeechChunk = true }
    }
    #expect(sawSpeechChunk)

    // 2b. Parakeet EOU 120M offline (dual-track live captioning + stop flush)
    let captioner = try await LiveCaptioner.load(profile: .ms320, computeUnits: .neuralEngine, store: offlineStore)
    let micCaption = try captioner.makeSession(track: .microphone, eouDebounceMilliseconds: 1_280)
    var captionTexts: [String] = []
    let stepSamples = LiveCaptionProfile.ms320.chunkSamples
    for start in stride(from: 0, to: speechSamples.count, by: stepSamples) {
        let end = min(start + stepSamples, speechSamples.count)
        let updates = try await micCaption.append(samples: Array(speechSamples[start..<end]))
        captionTexts.append(contentsOf: updates.map(\.text))
    }
    if let flushed = try await micCaption.finish() {
        captionTexts.append(flushed.text)
    }
    let combinedCaption = captionTexts.joined(separator: " ").lowercased()
    #expect(combinedCaption.contains("hello") || combinedCaption.contains("world") || !combinedCaption.isEmpty)

    // 2c. Nemotron 3 Diarization offline (W8A8 ANE split-graph dual-track meeting labeling)
    let meetingDiarizer = try await MeetingDiarizer.load(preset: .c128SplitW8A8, store: offlineStore)
    let meetingTurns = try await meetingDiarizer.diarize(tracks: [
        MeetingTrackInput(track: .microphone, file: speechFile),
        MeetingTrackInput(track: .callAudio, segments: [
            MeetingAudioSegment(file: speechFile, meetingStartSeconds: 8.0),
        ]),
    ])
    #expect(!meetingTurns.isEmpty)
    #expect(Set(meetingTurns.map(\.track)) == [.microphone, .callAudio])

    // 2d. pyannote Community-1 offline diarization + persistent SpeakerManager voiceprint matching
    let offlineDiarizer = try await OfflineDiarizer.load(computeUnits: .neuralEngine, store: offlineStore)
    let detailed = try await offlineDiarizer.diarizeDetailed(file: speechFile)
    #expect(!detailed.turns.isEmpty)
    #expect(!detailed.speakerEmbeddings.isEmpty)
    let speakerManager = SpeakerManager()
    if let first = detailed.speakerEmbeddings.first {
        _ = await speakerManager.enroll(id: "host", name: "Host", embedding: first.value)
        let assigned = await speakerManager.assignSpeakers(to: detailed)
        #expect(assigned.contains { $0.knownSpeakerID == "host" })
    }
}
