import Foundation
import Testing
@testable import BuilderHelmAudio

@Test func community1ManifestHasPinnedSHA256Checksums() {
    let download = Community1Assets.download
    #expect(download.id == "community-1-offline-diarization")
    #expect(download.repository == "BuilderHelm/Speaker-Diarization-Community-1-CoreML")
    #expect(download.revision.count == 40)
    #expect(download.files.count == 21)
    let paths = Set(download.files.map(\.path))
    #expect(paths.contains("Segmentation.mlmodelc/weights/weight.bin"))
    #expect(paths.contains("FBank.mlmodelc/weights/weight.bin"))
    #expect(paths.contains("Embedding.mlmodelc/weights/weight.bin"))
    #expect(paths.contains("PldaRho.mlmodelc/weights/weight.bin"))
    #expect(paths.contains("plda-parameters.json"))
    for file in download.files {
        #expect(file.size > 0)
        #expect(file.sha256.count == 64)
        #expect(file.sha256.allSatisfy { $0.isHexDigit })
    }
}

@Test func diskBackedAudioSampleSourceMatchesMemoryLoad() async throws {
    let file = try #require(Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures"))
    let expected = try SpeechRecognizer.loadAudio(file)
    let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("bh-disk-audio-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: scratch) }

    let source = try await DiskBackedAudioSampleSource(file: file, scratchFile: scratch)
    #expect(source.sampleCount == expected.count)

    var full = [Float](repeating: 0, count: expected.count)
    try full.withUnsafeMutableBufferPointer { buffer in
        try source.copySamples(into: buffer.baseAddress!, offset: 0, count: expected.count)
    }
    #expect(full == expected)

    let sliceOffset = 12_345
    let sliceCount = 4_096
    var slice = [Float](repeating: 0, count: sliceCount)
    try slice.withUnsafeMutableBufferPointer { buffer in
        try source.copySamples(into: buffer.baseAddress!, offset: sliceOffset, count: sliceCount)
    }
    #expect(slice == Array(expected[sliceOffset..<(sliceOffset + sliceCount)]))

    // Reading past the end of the file must zero-pad rather than overrun mapped storage.
    let tailOffset = expected.count - 128
    var tail = [Float](repeating: 1, count: 256)
    try tail.withUnsafeMutableBufferPointer { buffer in
        try source.copySamples(into: buffer.baseAddress!, offset: tailOffset, count: 256)
    }
    #expect(Array(tail.prefix(128)) == Array(expected.suffix(128)))
    #expect(tail.dropFirst(128).allSatisfy { $0 == 0 })
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["BUILDERHELM_INTEGRATION"] == "1"))
func offlineDiarizerMatchesFileAndPCMAndWorksOffline() async throws {
    let diarizer = try await OfflineDiarizer.load(computeUnits: realModelTestComputeUnits)
    let file = try #require(Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures"))
    let samples = try SpeechRecognizer.loadAudio(file)

    let fromFile = try await diarizer.diarize(file: file)
    let fromSamples = try await diarizer.diarize(samples: samples)
    #expect(!fromFile.isEmpty)
    #expect(fromFile == fromSamples)
    #expect(fromFile.allSatisfy { $0.speaker == 1 && $0.startSeconds >= 0 && $0.endSeconds > $0.startSeconds && $0.endSeconds <= Double(samples.count) / 16_000 })

    // Reopen from the already-cached model directory with network disabled.
    let offlineStore = ModelStore(
        root: await ModelStore.shared.root,
        baseURL: FileManager.default.temporaryDirectory.appendingPathComponent("unavailable-\(UUID().uuidString)")
    )
    let offlineDiarizer = try await OfflineDiarizer.load(computeUnits: realModelTestComputeUnits, store: offlineStore)
    let offlineTurns = try await offlineDiarizer.diarize(file: file)
    #expect(offlineTurns == fromFile)

    #expect(try await diarizer.diarize(samples: []).isEmpty)
    #expect(try await diarizer.diarize(samples: [Float](repeating: 0, count: 32_000)).isEmpty)
    await #expect(throws: BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")) {
        try await diarizer.diarize(samples: [.nan])
    }
}
