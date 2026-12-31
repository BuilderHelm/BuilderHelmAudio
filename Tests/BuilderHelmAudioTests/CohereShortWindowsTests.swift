import CoreML
import Foundation
import Testing
@testable import BuilderHelmAudio

@Test func shortWindowsReadPackageMetadata() {
    #expect(CohereShortWindows.seconds(metadata: "10,20,35") == [10, 20])
    #expect(CohereShortWindows.seconds(metadata: "20, 10") == [10, 20])
    // Packages from before short windows carry no metadata and keep using the 35 s window.
    #expect(CohereShortWindows.seconds(metadata: nil).isEmpty)
    #expect(CohereShortWindows.seconds(metadata: "35").isEmpty)
    #expect(CohereShortWindows.seconds(metadata: "x,-5,0").isEmpty)
}

@Test func failedShortWindowIsReportedOnlyToCallersWhoWait() throws {
    struct Broken: Error {}
    let windows = CohereShortWindows(seconds: [10, 20]) { _ in throw Broken() }
    #expect(windows.smallest(holding: 100) == nil)
    #expect(throws: Broken.self) { try windows.wait() }
    // Still nil, so transcription falls back to the 35 s window.
    #expect(windows.smallest(holding: 100) == nil)
}

@Test func shortWindowsLoadOnceShortestFirst() {
    final class Log: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [Int] = []
        func add(_ value: Int) { lock.withLock { values.append(value) } }
        var all: [Int] { lock.withLock { values } }
    }
    struct Stop: Error {}
    let log = Log()
    let windows = CohereShortWindows(seconds: [10, 20]) { log.add($0); throw Stop() }
    windows.start()
    windows.start()
    try? windows.wait()
    #expect(log.all == [10, 20])
}

/// Set `BHAUDIO_COHERE_WINDOWS_DIR` to a Cohere or Kanso folder with short windows and
/// `BHAUDIO_COHERE_WINDOWS_AUDIO` to an English clip under 10 seconds.
@Test(.timeLimit(.minutes(10))) func shortWindowsMatchTheFullWindowIfLocalModelProvided() async throws {
    let env = ProcessInfo.processInfo.environment
    guard let folder = env["BHAUDIO_COHERE_WINDOWS_DIR"], let audio = env["BHAUDIO_COHERE_WINDOWS_AUDIO"] else { return }
    let samples = try SpeechRecognizer.loadAudio(URL(fileURLWithPath: audio))
    #expect(samples.count < 10 * 16_000)
    let recognizer = try CohereTranscribe(directory: URL(fileURLWithPath: folder, isDirectory: true))
    // The first request always runs in the 35 s window, because short ones start loading after it.
    let full = try await recognizer.transcribe(samples: samples, language: "en")
    try await recognizer.prepare(allWindows: true)
    var short = full
    for _ in 0..<3 { short = try await recognizer.transcribe(samples: samples, language: "en") }
    #expect(short.text == full.text)
    #expect(!short.text.isEmpty)
    #expect(short.processingTime < full.processingTime)
}

extension RealModelTests {
/// The 6-second fixture runs in the 35 s window first and in the 10 s one once it is ready.
@Test(.timeLimit(.minutes(20)))
func cohereNanoShortWindowMatchesFullWindow() async throws {
    let speech = Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures")!
    let recognizer = try await CohereTranscribe.load(.cohereTranscribe2Nano, computeUnits: realModelTestComputeUnits)
    let full = try await recognizer.transcribe(file: speech, language: "en")
    try await recognizer.prepare(allWindows: true)
    let short = try await recognizer.transcribe(file: speech, language: "en")
    let clean = try await recognizer.transcribe(file: speech, language: "en", mode: .clean)
    print("Cohere Nano: \(short.text) [35 s window \(full.processingTime) s, 10 s window \(short.processingTime) s]")
    #expect(short.text.lowercased().contains("quick brown fox jumps over the lazy dog"))
    #expect(short.text == full.text)
    #expect(!clean.text.isEmpty)
    #expect(short.processingTime < full.processingTime)
}
}
