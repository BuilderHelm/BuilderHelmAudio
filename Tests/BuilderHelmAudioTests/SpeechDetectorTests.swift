import Foundation
import Testing
@testable import BuilderHelmAudio

@Test func speechSegmentationClosesAtSilenceAndClampsToTheInput() {
    let probabilities: [Float] = [0, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.95, 0.95]
    let ranges = SpeechSegmentation.ranges(probabilities: probabilities, sampleCount: 36_000)
    #expect(ranges == [SpeechRange(startSample: 2496, endSample: 13_888),
                       SpeechRange(startSample: 27_072, endSample: 36_000)])
    #expect(SpeechSegmentation.ranges(probabilities: [0.99], sampleCount: 2399).isEmpty)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["BUILDERHELM_INTEGRATION"] == "1"))
func sileroMatchesReferenceRanges() async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("bh-vad-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    let detector = try await SpeechDetector.load(computeUnits: realModelTestComputeUnits, store: ModelStore(root: root))
    let file = try #require(Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures"))
    let speech = try SpeechRecognizer.loadAudio(file)
    #expect(speech.count == 97_160)
    let silence = [Float](repeating: 0, count: 16_000)
    // Expected sample ranges were verified against the pinned Silero v6.2.1
    // Core ML weights on CPU using these same inputs at 16 kHz.
    let cases: [(name: String, samples: [Float], ranges: [Range<Int>])] = [
        ("silent partial block", Array(silence.prefix(4097)), []),
        ("speech", speech, [0..<97_160]),
        ("quiet speech", speech.map { $0 * 0.08 }, [0..<97_160]),
        ("speech at the end", silence + speech, [14_784..<113_160]),
        ("short utterance", silence + speech[9200..<18_000] + silence, [14_784..<40_800]),
        ("long speech", speech + speech + speech + speech, [0..<218_688, 219_584..<388_640]),
        ("separated turns", speech + silence + silence + speech, [0..<99_904, 125_376..<226_320]),
    ]
    for fixture in cases {
        let actual = try await detector.detectSpeech(samples: fixture.samples)
        #expect(actual.map { $0.startSample..<$0.endSample } == fixture.ranges, "\(fixture.name)")
    }

    let offlineStore = ModelStore(root: root, baseURL: root.appendingPathComponent("unavailable"))
    let offlineDetector = try await SpeechDetector.load(computeUnits: realModelTestComputeUnits, store: offlineStore)
    let fromFile = try await offlineDetector.detectSpeech(file: file)
    #expect(fromFile == [SpeechRange(startSample: 0, endSample: 97_160)])
    #expect(try await detector.detectSpeech(samples: []).isEmpty)
    await #expect(throws: BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")) {
        try await detector.detectSpeech(samples: [.nan])
    }
}
