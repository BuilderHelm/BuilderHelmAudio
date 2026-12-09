import Foundation
import Testing
@testable import BuilderHelmAudio

@Test func cohereMelFrontendMatchesTransformersReference() {
    let frontend = CohereMelFrontend()
    let count = 16_000
    var sine = [Float](repeating: 0, count: count)
    for i in 0..<count {
        let t = Double(i) / Double(count - 1)
        sine[i] = Float(sin(440.0 * 2.0 * Double.pi * t) * 0.5)
    }

    let (features, validFrames) = frontend.extractFeatures(samples: sine[...], applyDither: false)
    #expect(validFrames == 100)
    #expect(features.count == 100 * 128)
    let allFinite = features.allSatisfy(\.isFinite)
    #expect(allFinite)

    // Reference values from Hugging Face `CohereAsrFeatureExtractor(dither=0.0)` on the exact same 1s 440Hz sine.
    let expectedFirst4: [Float] = [7.1310596, 7.186837, 7.2254367, 8.05236]
    for m in 0..<4 {
        let diff = abs(features[m] - expectedFirst4[m])
        #expect(diff < 5e-3, "Frame 0 mel bin \(m): got \(features[m]), expected \(expectedFirst4[m]), diff=\(diff)")
    }
}

@Test func cohereEnergyChunkerSplitsAtQuietBoundary() {
    // 50 seconds of speech-level tone with a 0.5 s silence gap centered at 32.5 s.
    let total = 50 * CohereMelFrontend.sampleRate
    var audio = [Float](repeating: 0.25, count: total)
    let gapStart = 32 * CohereMelFrontend.sampleRate
    let gapEnd = gapStart + 8_000
    for i in gapStart..<gapEnd {
        audio[i] = 0.0
    }

    let chunks = CohereMelFrontend.splitChunks(audio)
    #expect(chunks.count == 2)
    #expect(chunks[0].count >= gapStart && chunks[0].count < gapEnd)
    #expect(chunks[0].count + chunks[1].count == total)
}

@Test func cohereRepetitionGuardAndChunkJoining() {
    // Single-token 8x loop
    let singleLoop: [Int32] = [100, 200, 50, 50, 50, 50, 50, 50, 50, 50]
    let detected1 = CohereTranscribeRuntime.detectedLoop(in: singleLoop)
    #expect(detected1?.period == 1 && detected1?.repeats == 8)

    // 3-token 4x loop
    let phraseLoop: [Int32] = [10, 20, 30, 40, 20, 30, 40, 20, 30, 40, 20, 30, 40]
    let detected3 = CohereTranscribeRuntime.detectedLoop(in: phraseLoop)
    #expect(detected3?.period == 3 && detected3?.repeats == 4)

    // Normal speech (3 repeats is not a loop)
    let normal: [Int32] = [10, 20, 30, 40, 20, 30, 40, 20, 30, 40]
    #expect(CohereTranscribeRuntime.detectedLoop(in: normal) == nil)

    // Chunk joining: CJK omits space, Latin inserts space
    #expect(CohereTranscribeRuntime.joinChunkTexts(["Hello world.", "Next sentence."], language: "en") == "Hello world. Next sentence.")
    #expect(CohereTranscribeRuntime.joinChunkTexts(["今日は", "いい天気です"], language: "ja") == "今日はいい天気です")
    #expect(CohereTranscribeRuntime.joinChunkTexts(["今天", "天气很好"], language: nil) == "今天天气很好")
    #expect(CohereTranscribeRuntime.joinChunkTexts(["Bonjour", "le monde"], language: nil) == "Bonjour le monde")
}

@Test func cohereDescriptorsAndRuntimeSelection() throws {
    for model in [AsrModel.cohereTranscribe2Nano, .cohereTranscribe2NanoFp16, .cohereTranscribe2, .cohereTranscribe2Fp16] {
        #expect(model.architecture == .cohereTranscribe2)
        #expect(model.supportedLanguages.count == 14)
        #expect(model.capabilities == .cohereTranscribe2)
        #expect(try RuntimeSelection.resolve(model: model, mode: .tdt).architecture == .cohereTranscribe2)
        #expect(throws: BuilderHelmAudioError.self) {
            try RuntimeSelection.resolve(model: model, mode: .ctc)
        }
    }
    #expect(AsrModel.cohereTranscribe2Nano.totalBytes < 540_000_000)
    #expect(AsrModel.cohereTranscribe2.totalBytes < 2_300_000_000)
}

@Test func cohereTokenizerPromptsAndByteFallback() throws {
    let env = ProcessInfo.processInfo.environment
    guard let dirPath = env["BHAUDIO_COHERE_NANO_DIR"] ?? env["BHAUDIO_COHERE_2_DIR"] else {
        return
    }
    let tokenizer = try CohereTokenizer(directory: URL(fileURLWithPath: dirPath, isDirectory: true))
    #expect(tokenizer.vocabSize == 16_384)
    #expect(try tokenizer.prompt(language: nil, mode: .verbatim) == [13_764, 7, 4, 5, 221, 21])
    #expect(try tokenizer.prompt(language: "auto", mode: .clean) == [13_764, 7, 4, 5, 222, 21])
    #expect(try tokenizer.prompt(language: "en-US", mode: .verbatim) == [13_764, 7, 4, 5, 221, 62])
    #expect(try tokenizer.prompt(language: "ar", mode: .verbatim) == [13_764, 7, 4, 5, 221, 28])
    #expect(throws: BuilderHelmAudioError.self) {
        _ = try tokenizer.prompt(language: "xx", mode: .verbatim)
    }

    // Verify UTF-8 byte fallback: "é" is 0xC3 0xA9 -> token IDs 255 + 0xC3 = 450, 255 + 0xA9 = 424.
    let decoded = tokenizer.decode([450, 424], skipSpecialTokens: true)
    #expect(decoded == "é")
}

@Test(.timeLimit(.minutes(5))) func cohereEndToEndCoreMLParityIfLocalModelProvided() async throws {
    let env = ProcessInfo.processInfo.environment
    guard let fixtureDir = env["BHAUDIO_COHERE_FIXTURE_DIR"] else { return }

    struct SampleFixture: Decodable {
        let sample_id: String
        let language: String
        let audio: String
    }
    struct SamplesFile: Decodable {
        let samples: [SampleFixture]
    }
    let fixturesURL = URL(fileURLWithPath: fixtureDir, isDirectory: true)
    let samplesFile = try JSONDecoder().decode(
        SamplesFile.self,
        from: Data(contentsOf: fixturesURL.appendingPathComponent("samples.json"))
    )
    let englishSample = try #require(samplesFile.samples.first { $0.language == "en" })
    let frenchSample = try #require(samplesFile.samples.first { $0.language == "fr" })
    let englishWAV = fixturesURL.appendingPathComponent(englishSample.audio)
    let frenchWAV = fixturesURL.appendingPathComponent(frenchSample.audio)

    let cacheDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("bhaudio-cohere-test-cache", isDirectory: true)

    for (label, envKey) in [("Nano", "BHAUDIO_COHERE_NANO_DIR"), ("2.0", "BHAUDIO_COHERE_2_DIR")] {
        guard let modelPath = env[envKey] else { continue }
        let modelURL = URL(fileURLWithPath: modelPath, isDirectory: true)
        let recognizer = try CohereTranscribe(directory: modelURL, computeUnits: .neuralEngine, compiledModelsDirectory: cacheDir)

        let enVerbatim = try await recognizer.transcribe(file: englishWAV, language: "en", mode: .verbatim)
        let enAuto = try await recognizer.transcribe(file: englishWAV, language: nil, mode: .verbatim)
        let frClean = try await recognizer.transcribe(file: frenchWAV, language: "fr", mode: .clean)

        #expect(!enVerbatim.text.isEmpty, "\(label) en verbatim was empty")
        #expect(enVerbatim.text == enAuto.text, "\(label) auto differed from explicit en: '\(enAuto.text)' vs '\(enVerbatim.text)'")
        #expect(enVerbatim.text.lowercased().contains("congress"), "\(label) unexpected en text: \(enVerbatim.text)")
        #expect(!frClean.text.isEmpty, "\(label) fr clean was empty")
        #expect(frClean.text.lowercased().contains("asunción") || frClean.text.lowercased().contains("paraguay"),
                "\(label) unexpected fr text: \(frClean.text)")

        // Verify second load hits persistent CompiledModels cache cleanly and fast.
        let t0 = DispatchTime.now().uptimeNanoseconds
        let reloaded = try CohereTranscribe(directory: modelURL, computeUnits: .neuralEngine, compiledModelsDirectory: cacheDir)
        let reloadSeconds = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        let enAgain = try await reloaded.transcribe(file: englishWAV, language: "en", mode: .verbatim)
        #expect(enAgain.text == enVerbatim.text)
        #expect(reloadSeconds < 10.0, "\(label) cached reload took \(reloadSeconds)s")
    }
}
