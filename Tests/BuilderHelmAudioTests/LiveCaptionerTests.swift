import Foundation
import Testing
@testable import BuilderHelmAudio

@Test func parakeetEouManifestHasPinnedSHA256Checksums() {
    let download = ParakeetEouAssets.ms160Download
    #expect(download.id == "parakeet-eou-120m-160ms")
    #expect(download.repository == "BuilderHelm/Parakeet-Realtime-EOU-120M-CoreML")
    #expect(download.revision.count == 40)
    #expect(download.variant == "160ms")
    #expect(download.files.count == 16)
    let paths = Set(download.files.map(\.path))
    #expect(paths.contains("160ms/vocab.json"))
    #expect(paths.contains("160ms/streaming_encoder.mlmodelc/weights/weight.bin"))
    #expect(paths.contains("160ms/decoder.mlmodelc/weights/weight.bin"))
    #expect(paths.contains("160ms/joint_decision.mlmodelc/weights/weight.bin"))
    for file in download.files {
        #expect(file.size > 0)
        #expect(file.sha256.count == 64)
        #expect(file.sha256.allSatisfy { $0.isHexDigit })
    }
}

@Test func eouReplayTailBoundsSamplesAndTracksShiftCounts() {
    var tail = EouReplayTail(maxSamples: 10)
    tail.record([Float]([1, 2, 3, 4])[...])
    tail.record([Float]([5, 6, 7, 8])[...])
    #expect(tail.samples == [1, 2, 3, 4, 5, 6, 7, 8])
    #expect(tail.chunkCount == 2)

    // Exceeding maxSamples drops the oldest whole shift.
    tail.record([Float]([9, 10, 11, 12])[...])
    #expect(tail.samples == [5, 6, 7, 8, 9, 10, 11, 12])
    #expect(tail.chunkCount == 2)

    let taken = tail.take()
    #expect(taken.samples == [5, 6, 7, 8, 9, 10, 11, 12])
    #expect(taken.chunkCount == 2)
    #expect(tail.samples.isEmpty && tail.chunkCount == 0)
}

@Test func eouDebounceRequiresSustainedSilenceWithoutNewTokens() {
    // First EOU signal sets the anchor.
    let first = LiveCaptionSession.evaluateEouDebounce(
        hasNewTokens: false, eouSignal: true, totalSamplesProcessed: 16_000,
        anchorSamples: nil, alreadyConfirmed: false, debounceMs: 1_280
    )
    #expect(first == .init(anchorSamples: 16_000, confirmed: false))

    // Silent chunk without EOU re-emission carries the anchor forward.
    let mid = LiveCaptionSession.evaluateEouDebounce(
        hasNewTokens: false, eouSignal: false, totalSamplesProcessed: 24_000,
        anchorSamples: first.anchorSamples, alreadyConfirmed: false, debounceMs: 1_280
    )
    #expect(mid == .init(anchorSamples: 16_000, confirmed: false))

    // New tokens reset the debounce anchor completely.
    let reset = LiveCaptionSession.evaluateEouDebounce(
        hasNewTokens: true, eouSignal: false, totalSamplesProcessed: 25_280,
        anchorSamples: mid.anchorSamples, alreadyConfirmed: false, debounceMs: 1_280
    )
    #expect(reset == .init(anchorSamples: nil, confirmed: false))

    // Crossing debounceMs confirms EOU.
    let confirmed = LiveCaptionSession.evaluateEouDebounce(
        hasNewTokens: false, eouSignal: false, totalSamplesProcessed: 16_000 + 20_480,
        anchorSamples: first.anchorSamples, alreadyConfirmed: false, debounceMs: 1_280
    )
    #expect(confirmed == .init(anchorSamples: 16_000, confirmed: true))
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["BUILDERHELM_INTEGRATION"] == "1"))
func liveCaptionerStreamsEnglishSurvivesStopAndRestartAndWorksOffline() async throws {
    let captioner = try await LiveCaptioner.load(profile: .ms160, computeUnits: realModelTestComputeUnits)
    let file = try #require(Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures"))
    let speech = try SpeechRecognizer.loadAudio(file)

    // 1. Incremental 160 ms streaming + normal stop flush.
    let micSession = try captioner.makeSession(track: .microphone, eouDebounceMilliseconds: 1_280)
    var partials: [LiveCaptionUpdate] = []
    var finals: [LiveCaptionUpdate] = []
    var offset = 0
    let step = LiveCaptionProfile.ms160.chunkSamples
    while offset < speech.count {
        let end = min(offset + step, speech.count)
        let updates = try await micSession.append(samples: Array(speech[offset..<end]))
        for update in updates {
            if update.kind == .partial { partials.append(update) } else { finals.append(update) }
        }
        offset = end
    }
    if let flushed = try await micSession.finish() {
        finals.append(flushed)
    }

    #expect(!partials.isEmpty, "English partial captions must appear during recording")
    #expect(!finals.isEmpty, "Normal stop must flush the final utterance")
    let combinedNormal = finals.map(\.text).joined(separator: " ").lowercased()
    #expect(combinedNormal.contains("quick brown fox jumps over the lazy dog"))
    #expect(combinedNormal.contains("neural engine"))
    #expect(finals.allSatisfy { $0.track == .microphone && $0.endSeconds >= $0.startSeconds })

    // 2. Capture restart mid-recording: final phrase before restart survives, and new speech after restart decodes cleanly.
    let callSession = try captioner.makeSession(track: .callAudio, eouDebounceMilliseconds: 1_280)
    let splitPoint = speech.count / 2
    var callFinals: [LiveCaptionUpdate] = []
    offset = 0
    while offset < splitPoint {
        let end = min(offset + step, splitPoint)
        let updates = try await callSession.append(samples: Array(speech[offset..<end]), at: 0)
        callFinals.append(contentsOf: updates.filter { $0.kind == .final })
        offset = end
    }
    // Simulate device/capture restart at t = 15.0 s on the meeting timeline.
    let restartUpdates = try await callSession.handleCaptureRestart(at: 15.0)
    callFinals.append(contentsOf: restartUpdates.filter { $0.kind == .final })
    #expect(!callFinals.isEmpty, "Utterance in progress before capture restart must survive")
    let preRestartText = callFinals.map(\.text).joined(separator: " ").lowercased()
    #expect(preRestartText.contains("quick brown fox"))

    var postRestartFinals: [LiveCaptionUpdate] = []
    offset = splitPoint
    while offset < speech.count {
        let end = min(offset + step, speech.count)
        let updates = try await callSession.append(samples: Array(speech[offset..<end]))
        postRestartFinals.append(contentsOf: updates.filter { $0.kind == .final })
        offset = end
    }
    if let tailFinal = try await callSession.finish() {
        postRestartFinals.append(tailFinal)
    }
    #expect(!postRestartFinals.isEmpty, "Speech after capture restart must finalize on stop")
    #expect(postRestartFinals.allSatisfy { $0.startSeconds >= 15.0 && $0.track == .callAudio })
    let postRestartText = postRestartFinals.map(\.text).joined(separator: " ").lowercased()
    #expect(postRestartText.contains("neural engine"))

    // 3. Offline reopen from cached store with network disabled + invalid PCM rejection.
    let offlineStore = ModelStore(
        root: await ModelStore.shared.root,
        baseURL: FileManager.default.temporaryDirectory.appendingPathComponent("unavailable-\(UUID().uuidString)")
    )
    let offlineCaptioner = try await LiveCaptioner.load(
        profile: .ms160, computeUnits: realModelTestComputeUnits, store: offlineStore
    )
    let offlineSession = try offlineCaptioner.makeSession(track: .mixed)
    _ = try await offlineSession.append(samples: speech)
    let offlineFinal = try await offlineSession.finish()
    #expect(offlineFinal?.text.lowercased().contains("quick brown fox") == true)
    #expect(try await offlineSession.append(samples: []).isEmpty)
    await #expect(throws: BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")) {
        try await offlineSession.append(samples: [.nan])
    }
}
