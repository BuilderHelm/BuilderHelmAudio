import Foundation
import os
import Testing
@testable import BuilderHelmAudio
import ParakeetRuntime

private let long = Bundle.module.url(forResource: "long", withExtension: "wav", subdirectory: "Fixtures")!

extension RealModelTests {
/// The CPU/Neural Engine pipeline and the smallest-fit final window must not change CTC output.
@Test
func ctcPipelineMatchesSequentialDecoding() async throws {
    let directory = try await ModelStore.shared.download(.parakeetCtc110M)
    let cache = ModelStore.shared.compiledModelsDirectory
    let samples = try SpeechRecognizer.loadAudio(long)
    var texts: [String: String] = [:]
    for (name, fit, pipeline) in [("plain", false, false), ("pipeline", false, true), ("fit", true, false), ("shipped", true, true)] {
        let runtime = try ParakeetTdtCtc110M(directory: directory, computeUnits: realModelTestComputeUnits.coreML,
                                             ctcOnly: true, cacheDirectory: cache,
                                             ctcFitLastWindow: fit, ctcPipeline: pipeline)
        let first = try runtime.transcribe(samples)
        let again = try runtime.transcribe(samples)
        #expect(first.ctcText.lowercased().contains("she began her article"), "\(name) dropped the end of the recording")
        #expect(first.ctcText == again.ctcText, "\(name) is not deterministic")
        let sameProbabilities = first.ctcLogProbsFlat == again.ctcLogProbsFlat
        #expect(sameProbabilities, "\(name) probabilities are not deterministic")
        texts[name] = first.ctcText
    }
    #expect(texts["pipeline"] == texts["plain"])
    #expect(texts["shipped"] == texts["fit"])
}

/// Cancellation is checked before every window, in both decoding paths, and leaves the model usable.
@Test(arguments: real110MModels)
func longTranscriptionStopsAtTheNextWindow(model: AsrModel) async throws {
    let directory = try await ModelStore.shared.download(model)
    let ctcOnly = !model.decodesTdt
    let runtime = try ParakeetTdtCtc110M(directory: directory, computeUnits: realModelTestComputeUnits.coreML,
                                         ctcOnly: ctcOnly, cacheDirectory: ModelStore.shared.compiledModelsDirectory,
                                         ctcPipeline: ctcOnly)
    let samples = try SpeechRecognizer.loadAudio(long)
    let expected = try runtime.transcribe(samples).text
    // Atomic because the pipeline checks from its worker thread.
    let checks = OSAllocatedUnfairLock(initialState: 0)
    let cancelAtSecondWindow: @Sendable () throws -> Void = {
        let count = checks.withLock { $0 += 1; return $0 }
        if count == 2 { throw CancellationError() }
    }
    #expect(throws: CancellationError.self) { _ = try runtime.transcribe(samples, checkCancellation: cancelAtSecondWindow) }
    #expect(checks.withLock { $0 } == 2)
    checks.withLock { $0 = 0 }
    #expect(throws: CancellationError.self) { _ = try runtime.transcribe(file: long, checkCancellation: cancelAtSecondWindow) }
    #expect(checks.withLock { $0 } == 2)
    #expect(try runtime.transcribe(samples).text == expected)
}
}
