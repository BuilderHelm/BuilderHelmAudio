import Foundation
import Testing
@testable import BuilderHelmAudio

// MARK: - Model 1 · Silero VAD

@Test func sileroSegmentationConfigRespectsCustomThresholdsAndPadding() {
    let probs: [Float] = [0.05, 0.40, 0.70, 0.75, 0.30, 0.10, 0.05, 0.05, 0.05]
    let strict = SpeechSegmentationConfig(
        threshold: 0.65,
        negativeThreshold: 0.45,
        minSpeechDurationSeconds: 0.25,
        minSilenceDurationSeconds: 0.25,
        speechPaddingSeconds: 0.0
    )
    let loose = SpeechSegmentationConfig(
        threshold: 0.35,
        negativeThreshold: 0.20,
        minSpeechDurationSeconds: 0.25,
        minSilenceDurationSeconds: 0.25,
        speechPaddingSeconds: 0.0
    )

    let strictRanges = SpeechSegmentation.ranges(probabilities: probs, sampleCount: 36_864, config: strict)
    let looseRanges = SpeechSegmentation.ranges(probabilities: probs, sampleCount: 36_864, config: loose)
    #expect(strictRanges.count == 1)
    #expect(looseRanges.count == 1)
    #expect(looseRanges[0].startSample < strictRanges[0].startSample)
    #expect(looseRanges[0].endSample > strictRanges[0].endSample)
}

// MARK: - Model 2 · SpeakerManager & OfflineDiarizerConfiguration

@Test func speakerManagerEnrollMatchUpdateMergeAssignAndPersistRoundTrip() async throws {
    let manager = SpeakerManager(defaultDistanceThreshold: 0.25)

    // Orthogonal unit-like basis vectors in 4D for deterministic cosine math.
    let aliceVec: [Float] = [1, 0, 0, 0]
    let bobVec: [Float] = [0, 1, 0, 0]
    let carolVec: [Float] = [0, 0, 1, 0]

    let alice = await manager.enroll(id: "alice", name: "Alice", embedding: aliceVec)
    let bob = await manager.enroll(id: "bob", name: "Bob", embedding: bobVec)
    #expect(alice.sampleCount == 1)
    #expect(bob.sampleCount == 1)

    // Exact and slightly noisy match.
    let aliceQuery: [Float] = [0.98, 0.15, 0, 0]
    let match = await manager.match(embedding: aliceQuery)
    #expect(match?.speakerID == "alice")
    #expect(match?.name == "Alice")
    #expect((match?.similarity ?? 0) > 0.95)

    // Unrelated speaker stays unmatched beyond distance threshold.
    let noMatch = await manager.match(embedding: carolVec)
    #expect(noMatch == nil)

    // Update running centroid and rename.
    let updatedAlice = try #require(await manager.update(id: "alice", embedding: aliceQuery, weight: 0.2))
    #expect(updatedAlice.sampleCount == 2)
    let renamed = try #require(await manager.rename(id: "bob", to: "Robert"))
    #expect(renamed.name == "Robert")

    // Enroll duplicate and merge into Alice.
    _ = await manager.enroll(id: "alice-dup", name: "Alice Dup", embedding: [0.99, 0.05, 0, 0])
    let merged = try #require(await manager.merge(sourceID: "alice-dup", into: "alice"))
    #expect(merged.sampleCount == 3)
    #expect(await manager.speaker(id: "alice-dup") == nil)

    // 1-to-1 assignment onto an OfflineDiarizationResult.
    let fakeResult = OfflineDiarizationResult(
        turns: [
            SpeakerTurn(speaker: 1, startSeconds: 0.0, endSeconds: 2.0),
            SpeakerTurn(speaker: 2, startSeconds: 2.5, endSeconds: 5.0),
            SpeakerTurn(speaker: 3, startSeconds: 5.5, endSeconds: 7.0),
        ],
        speakerEmbeddings: [
            1: [0.97, 0.10, 0, 0],
            2: [0.05, 0.99, 0, 0],
            3: carolVec,
        ],
        timings: OfflineDiarizationTimings(
            audioLoadSeconds: 0.01,
            segmentationSeconds: 0.1,
            embeddingSeconds: 0.1,
            clusteringSeconds: 0.01,
            totalSeconds: 0.22
        )
    )
    let named = await manager.assignSpeakers(to: fakeResult, distanceThreshold: 0.25)
    #expect(named.count == 3)
    #expect(named[0].knownSpeakerID == "alice" && named[0].knownSpeakerName == "Alice")
    #expect(named[1].knownSpeakerID == "bob" && named[1].knownSpeakerName == "Robert")
    #expect(named[2].knownSpeakerID == nil && named[2].knownSpeakerName == nil)

    // Persistence roundtrip.
    let saveURL = FileManager.default.temporaryDirectory
        .appendingPathComponent("bh-speakers-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at: saveURL) }
    try await manager.save(to: saveURL)

    let reloaded = SpeakerManager()
    try await reloaded.load(from: saveURL)
    let allReloaded = await reloaded.allSpeakers()
    #expect(allReloaded.count == 2)
    #expect(await reloaded.speaker(id: "alice")?.sampleCount == 3)
    #expect(await reloaded.speaker(id: "bob")?.name == "Robert")

    await reloaded.remove(id: "bob")
    #expect(await reloaded.allSpeakers().count == 1)
    await reloaded.reset()
    #expect(await reloaded.allSpeakers().isEmpty)
}

@Test func offlineDiarizerConfigurationDefaultsMatchHybridPolicy() {
    let cfg = OfflineDiarizerConfiguration.default
    #expect(cfg.diskBackedThresholdSeconds == 20 * 60)
    #expect(cfg.segmentationBatchSize == nil)
    #expect(cfg.embeddingBatchSize == 32)
    #expect(cfg.clusteringThreshold == 0.6)
    #expect(cfg.minSpeakers == nil && cfg.maxSpeakers == nil && cfg.numSpeakers == nil)
    #expect(cfg.makeInternalConfig(useDiskBacked: false).segmentation.batchSize == 32)
    #expect(cfg.makeInternalConfig(useDiskBacked: true).segmentation.batchSize == 8)
}

// MARK: - Model 3 · Parakeet EOU Multi-Profile

@Test func parakeetEouProfilesAndManifestsCoverAllThreeChunkSizes() {
    #expect(LiveCaptionProfile.allCases == [.ms160, .ms320, .ms1280])

    #expect(LiveCaptionProfile.ms160.chunkSamples == 2_560)
    #expect(LiveCaptionProfile.ms160.shiftSamples == 1_280)
    #expect(LiveCaptionProfile.ms160.melFrames == 17)
    #expect(LiveCaptionProfile.ms160.preCacheSize == 16)
    #expect(LiveCaptionProfile.ms160.validOutputLength == 2)
    #expect(LiveCaptionProfile.ms160.frameDurationMilliseconds == 40)
    #expect(LiveCaptionProfile.ms160.subdirectory == "160ms")

    #expect(LiveCaptionProfile.ms320.chunkSamples == 10_080)
    #expect(LiveCaptionProfile.ms320.shiftSamples == 5_120)
    #expect(LiveCaptionProfile.ms320.melFrames == 64)
    #expect(LiveCaptionProfile.ms320.preCacheSize == 9)
    #expect(LiveCaptionProfile.ms320.validOutputLength == 4)
    #expect(LiveCaptionProfile.ms320.frameDurationMilliseconds == 80)
    #expect(LiveCaptionProfile.ms320.subdirectory == "320ms")

    #expect(LiveCaptionProfile.ms1280.chunkSamples == 20_480)
    #expect(LiveCaptionProfile.ms1280.shiftSamples == 20_480)
    #expect(LiveCaptionProfile.ms1280.melFrames == 129)
    #expect(LiveCaptionProfile.ms1280.preCacheSize == 16)
    #expect(LiveCaptionProfile.ms1280.validOutputLength == 16)
    #expect(LiveCaptionProfile.ms1280.frameDurationMilliseconds == 80)
    #expect(LiveCaptionProfile.ms1280.subdirectory == "1280ms")

    for profile in LiveCaptionProfile.allCases {
        let dl = ParakeetEouAssets.download(for: profile)
        #expect(dl.files.count == 16)
        #expect(dl.revision.count == 40)
        for f in dl.files {
            #expect(f.size > 0)
            #expect(f.sha256.count == 64 && f.sha256.allSatisfy(\.isHexDigit))
            #expect(f.path.hasPrefix("\(profile.subdirectory)/"))
        }
    }
}

// MARK: - Model 4 · Nemotron 3 All 7 Presets

@Test func nemotron3PresetsAndManifestsCoverAllSevenConfigurations() {
    #expect(Nemotron3Preset.allCases.count == 7)
    #expect(Nemotron3Preset.offline.recommendedComputeUnits == .gpu)
    #expect(!Nemotron3Preset.offline.isSplitGraph)
    #expect(abs(Nemotron3Preset.offline.latencySeconds - 30.4) < 1e-6)

    for anePreset in [
        Nemotron3Preset.fast128, .fast32, .fast, .low, .c128SplitW8A8, .fast32SplitW8A8,
    ] {
        #expect(anePreset.recommendedComputeUnits == .neuralEngine)
    }
    #expect(Nemotron3Preset.c128SplitW8A8.isSplitGraph)
    #expect(Nemotron3Preset.fast32SplitW8A8.isSplitGraph)
    #expect(!Nemotron3Preset.fast128.isSplitGraph)
    #expect(!Nemotron3Preset.low.isSplitGraph)

    for preset in Nemotron3Preset.allCases {
        let dl = Nemotron3Assets.download(for: preset)
        #expect(dl.revision.count == 40)
        let paths = Set(dl.files.map(\.path))
        #expect(paths.contains("learnable_sil_emb.bin"))
        if preset.isSplitGraph {
            #expect(dl.files.count == 7)
            #expect(paths.contains("pre_encode_proj_t.bin"))
        } else {
            #expect(dl.files.count == 6)
        }
        for f in dl.files {
            #expect(f.size > 0)
            #expect(f.sha256.count == 64 && f.sha256.allSatisfy(\.isHexDigit))
        }
    }
}

// MARK: - Local Staged Model End-to-End Parity Tests (Enabled when BUILDERHELM_STAGED_RELEASES_DIR is set)

private let stagedReleasesRoot: URL? = ProcessInfo.processInfo.environment["BUILDERHELM_STAGED_RELEASES_DIR"]
    .map { URL(fileURLWithPath: $0, isDirectory: true) }

private let stagedVadURL = (stagedReleasesRoot ?? URL(fileURLWithPath: "/nonexistent"))
    .appendingPathComponent("Silero-VAD-CoreML/silero-vad-unified-256ms-v6.2.1.mlmodelc")
private let stagedCommunity1URL = (stagedReleasesRoot ?? URL(fileURLWithPath: "/nonexistent"))
    .appendingPathComponent("Speaker-Diarization-Community-1-CoreML")
private let stagedParakeetEouURL = (stagedReleasesRoot ?? URL(fileURLWithPath: "/nonexistent"))
    .appendingPathComponent("Parakeet-Realtime-EOU-120M-CoreML")
private let stagedNemotron3URL = (stagedReleasesRoot ?? URL(fileURLWithPath: "/nonexistent"))
    .appendingPathComponent("Nemotron-3-Diarization-CoreML")

@Test(.enabled(if: FileManager.default.fileExists(atPath: stagedVadURL.path)))
func sileroProbabilitiesExtractSpeechAndStreamingStateMatchBatch() async throws {
    let detector = try SpeechDetector(modelURL: stagedVadURL, computeUnits: .cpu)
    let file = try #require(Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures"))
    let speech = try SpeechRecognizer.loadAudio(file)
    let silence = [Float](repeating: 0, count: 16_000)
    let combined = silence + speech + silence

    let probsFile = try await detector.probabilities(file: file)
    let probsPCM = try await detector.probabilities(samples: speech)
    #expect(!probsFile.isEmpty)
    #expect(probsFile == probsPCM)

    let extracted = try await detector.extractSpeechAudio(samples: combined)
    #expect(!extracted.isEmpty && extracted.count < combined.count)

    var state = detector.makeStreamState()
    var sawStart = false
    var sawEnd = false
    var streamProbs: [Float] = []
    var offset = 0
    while offset < combined.count {
        let end = min(offset + 4_096, combined.count)
        let res = try await detector.processStreamingChunk(Array(combined[offset..<end]), state: state)
        state = res.state
        streamProbs.append(res.probability)
        if res.event?.kind == .speechStart { sawStart = true }
        if res.event?.kind == .speechEnd { sawEnd = true }
        offset = end
    }
    let batchProbs = try await detector.probabilities(samples: combined).map(\.probability)
    #expect(streamProbs.count == batchProbs.count)
    for (a, b) in zip(streamProbs, batchProbs) {
        #expect(abs(a - b) < 1e-6)
    }
    #expect(sawStart)
    #expect(sawEnd)
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: stagedCommunity1URL.path)))
func community1DetailedEmbeddingsIntegrateWithSpeakerManager() async throws {
    let diarizer = try OfflineDiarizer(modelDirectory: stagedCommunity1URL, computeUnits: .neuralEngine)
    let file = try #require(Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures"))

    let detailed = try await diarizer.diarizeDetailed(file: file)
    #expect(!detailed.turns.isEmpty)
    #expect(detailed.timings.totalSeconds > 0)
    let emb = try #require(detailed.speakerEmbeddings[1])
    #expect(emb.count == 256)

    let manager = SpeakerManager()
    _ = await manager.enroll(id: "narrator", name: "Narrator", embedding: emb)
    let named = await manager.assignSpeakers(to: detailed)
    #expect(named.count == detailed.turns.count)
    #expect(named.allSatisfy { $0.knownSpeakerID == "narrator" && $0.knownSpeakerName == "Narrator" })
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: stagedParakeetEouURL.path)))
func parakeetEouAllThreeProfilesDecodeSpeechAndEmitTokenTimestamps() async throws {
    let file = try #require(Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures"))
    let speech = try SpeechRecognizer.loadAudio(file)

    for profile in LiveCaptionProfile.allCases {
        let captioner = try LiveCaptioner(modelDirectory: stagedParakeetEouURL, profile: profile, computeUnits: .neuralEngine)
        let session = try captioner.makeSession(track: .microphone, eouDebounceMilliseconds: 1_280)
        var finals: [LiveCaptionUpdate] = []
        var offset = 0
        while offset < speech.count {
            let end = min(offset + profile.chunkSamples, speech.count)
            let updates = try await session.append(samples: Array(speech[offset..<end]))
            finals.append(contentsOf: updates.filter { $0.kind == .final })
            offset = end
        }
        if let last = try await session.finish() {
            finals.append(last)
        }
        let transcript = finals.map(\.text).joined(separator: " ").lowercased()
        #expect(transcript.contains("quick brown fox jumps over the lazy dog"), "profile=\(profile.rawValue) got=\(transcript)")
        #expect(transcript.contains("neural engine"), "profile=\(profile.rawValue) got=\(transcript)")

        let timestamps = finals.flatMap(\.tokenTimestampsMilliseconds)
        #expect(!timestamps.isEmpty, "profile=\(profile.rawValue) must emit token timestamps")
        for i in 1..<timestamps.count {
            #expect(timestamps[i] >= timestamps[i - 1], "timestamps must be monotonic")
        }
    }
}

@Test(.enabled(if: FileManager.default.fileExists(atPath: stagedNemotron3URL.path)))
func nemotron3SplitGraphW8A8AndLiveStreamingSessionMatchOfflineCall() async throws {
    let file = try #require(Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures"))
    let speech = try SpeechRecognizer.loadAudio(file)

    for preset in [Nemotron3Preset.c128SplitW8A8, .fast32SplitW8A8] {
        let diarizer = try MeetingDiarizer(modelDirectory: stagedNemotron3URL, preset: preset)
        let batchTurns = try await diarizer.diarize(samples: speech)
        #expect(!batchTurns.isEmpty, "preset=\(preset.rawValue) should detect speech turns")

        let session = try diarizer.makeStreamingSession()
        var chunkUpdates: [MeetingDiarizationChunkUpdate] = []
        var offset = 0
        let feedStep = 8_000 // 0.5 s live audio packets
        while offset < speech.count {
            let end = min(offset + feedStep, speech.count)
            let updates = try await session.append(samples: Array(speech[offset..<end]))
            chunkUpdates.append(contentsOf: updates)
            offset = end
        }
        let streamedTurns = try await session.finish()
        #expect(streamedTurns == batchTurns, "preset=\(preset.rawValue) live streaming must match batch diarize")
        if preset == .fast32SplitW8A8 {
            #expect(!chunkUpdates.isEmpty, "fast32SplitW8A8 must emit incremental chunks on 6s clip")
            #expect(chunkUpdates.allSatisfy { $0.numSpeakers == 8 && $0.probabilities.count == $0.frameCount * 8 })
        }
    }
}
