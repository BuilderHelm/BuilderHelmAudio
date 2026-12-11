import CoreML
import Foundation
import ParakeetRuntime

/// A half-open speech range on the original audio timeline, expressed in 16 kHz samples.
public struct SpeechRange: Equatable, Sendable {
    public let startSample: Int
    public let endSample: Int

    public var startSeconds: Double { Double(startSample) / Double(SpeechDetector.sampleRate) }
    public var endSeconds: Double { Double(endSample) / Double(SpeechDetector.sampleRate) }
}

/// Per-chunk speech probability emitted by Silero VAD (4,096 samples = 256 ms per chunk).
public struct SpeechChunkProbability: Equatable, Sendable {
    public let chunkIndex: Int
    public let startSample: Int
    public let endSample: Int
    public let probability: Float

    public var startSeconds: Double { Double(startSample) / Double(SpeechDetector.sampleRate) }
    public var endSeconds: Double { Double(endSample) / Double(SpeechDetector.sampleRate) }

    public init(chunkIndex: Int, startSample: Int, endSample: Int, probability: Float) {
        self.chunkIndex = chunkIndex
        self.startSample = startSample
        self.endSample = endSample
        self.probability = probability
    }
}

/// Edge-triggered speech transition emitted during live streaming VAD.
public struct SpeechStreamEvent: Equatable, Sendable {
    public enum Kind: String, Equatable, Sendable {
        case speechStart
        case speechEnd
    }

    public let kind: Kind
    public let sampleIndex: Int

    public var seconds: Double { Double(sampleIndex) / Double(SpeechDetector.sampleRate) }

    public init(kind: Kind, sampleIndex: Int) {
        self.kind = kind
        self.sampleIndex = sampleIndex
    }
}

/// Immutable value-type state passed between live streaming VAD chunks (mirrors Silero's `reset_states`).
public struct SpeechDetectorStreamState: Equatable, Sendable {
    public let hiddenState: [Float]
    public let cellState: [Float]
    public let context: [Float]
    public let isSpeechActive: Bool
    public let triggeredStartSample: Int?
    public let silenceStartSample: Int?
    public let processedSamples: Int

    public static let initial = SpeechDetectorStreamState(
        hiddenState: [Float](repeating: 0, count: 128),
        cellState: [Float](repeating: 0, count: 128),
        context: [Float](repeating: 0, count: 64),
        isSpeechActive: false,
        triggeredStartSample: nil,
        silenceStartSample: nil,
        processedSamples: 0
    )

    public init(
        hiddenState: [Float],
        cellState: [Float],
        context: [Float],
        isSpeechActive: Bool,
        triggeredStartSample: Int?,
        silenceStartSample: Int?,
        processedSamples: Int
    ) {
        self.hiddenState = hiddenState
        self.cellState = cellState
        self.context = context
        self.isSpeechActive = isSpeechActive
        self.triggeredStartSample = triggeredStartSample
        self.silenceStartSample = silenceStartSample
        self.processedSamples = processedSamples
    }
}

/// Result of scoring one 256 ms (4,096-sample) live streaming chunk.
public struct SpeechStreamChunkResult: Equatable, Sendable {
    public let probability: Float
    public let isSpeechActive: Bool
    public let event: SpeechStreamEvent?
    public let state: SpeechDetectorStreamState

    public init(
        probability: Float,
        isSpeechActive: Bool,
        event: SpeechStreamEvent?,
        state: SpeechDetectorStreamState
    ) {
        self.probability = probability
        self.isSpeechActive = isSpeechActive
        self.event = event
        self.state = state
    }
}

/// On-device voice activity detection with Silero VAD. Each request starts with fresh model state.
/// One detector can be shared across tasks. Cancellation is checked between model predictions.
public final class SpeechDetector: @unchecked Sendable {
    public static let sampleRate = 16_000
    public static let chunkSamples = SileroVadModel.chunkSize

    private let model: MLModel
    private let queue = DispatchQueue(label: "BuilderHelmAudio.SpeechDetector", qos: .userInitiated)

    /// Downloads and verifies the pinned Silero model if needed, then opens it for local inference.
    public static func load(
        computeUnits: ComputeUnits = .neuralEngine,
        store: ModelStore = .shared,
        progress: (@Sendable (DownloadProgress) -> Void)? = nil
    ) async throws -> SpeechDetector {
        let directory = try await store.download(SileroVadModel.download, progress: progress)
        let modelURL = directory.appendingPathComponent(SileroVadModel.modelName, isDirectory: true)
        return try await runOnQueue(.global(qos: .userInitiated)) { _ in
            try SpeechDetector(modelURL: modelURL, computeUnits: computeUnits)
        }
    }

    /// Opens a local Silero v6.2.1 256 ms `.mlmodelc` directory, for example one bundled by the caller.
    /// Call off the main thread because loading blocks until CoreML is ready.
    public init(modelURL: URL, computeUnits: ComputeUnits = .neuralEngine) throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits.coreML
        do {
            model = try MLModel(contentsOf: modelURL, configuration: config)
        } catch {
            throw BuilderHelmAudioError.modelLoadFailed(error.localizedDescription)
        }
        try SileroInference.validate(model.modelDescription)
    }

    /// Decodes an AVFoundation-supported file to mono 16 kHz in blocks. Ranges include the original silences.
    public func detectSpeech(
        file: URL,
        config: SpeechSegmentationConfig = .default
    ) async throws -> [SpeechRange] {
        try await runOnQueue(queue) { cancellation in
            let (probs, sampleCount) = try self.scoreFile(file, cancellation: cancellation)
            return SpeechSegmentation.ranges(probabilities: probs, sampleCount: sampleCount, config: config)
        }
    }

    /// Detects speech in 16 kHz mono Float32 PCM. An empty or silent input returns no ranges.
    public func detectSpeech(
        samples: [Float],
        config: SpeechSegmentationConfig = .default
    ) async throws -> [SpeechRange] {
        try await runOnQueue(queue) { cancellation in
            let (probs, sampleCount) = try self.scoreSamples(samples, cancellation: cancellation)
            return SpeechSegmentation.ranges(probabilities: probs, sampleCount: sampleCount, config: config)
        }
    }

    /// Streams an audio file in 256 ms blocks and returns raw per-chunk speech probabilities.
    public func probabilities(file: URL) async throws -> [SpeechChunkProbability] {
        try await runOnQueue(queue) { cancellation in
            let (probs, sampleCount) = try self.scoreFile(file, cancellation: cancellation)
            return Self.chunkProbabilities(from: probs, sampleCount: sampleCount)
        }
    }

    /// Scores 16 kHz mono Float32 PCM in 256 ms blocks and returns raw per-chunk speech probabilities.
    public func probabilities(samples: [Float]) async throws -> [SpeechChunkProbability] {
        try await runOnQueue(queue) { cancellation in
            let (probs, sampleCount) = try self.scoreSamples(samples, cancellation: cancellation)
            return Self.chunkProbabilities(from: probs, sampleCount: sampleCount)
        }
    }

    /// Extracts speech-only audio clips from 16 kHz mono Float32 PCM.
    public func extractSpeechAudio(
        samples: [Float],
        config: SpeechSegmentationConfig = .default
    ) async throws -> [[Float]] {
        let ranges = try await detectSpeech(samples: samples, config: config)
        return ranges.compactMap { range in
            let start = max(0, min(range.startSample, samples.count))
            let end = max(start, min(range.endSample, samples.count))
            guard end > start else { return nil }
            return Array(samples[start..<end])
        }
    }

    /// Constructs a fresh streaming VAD state with zeroed LSTM hidden/cell and audio context.
    public func makeStreamState() -> SpeechDetectorStreamState {
        .initial
    }

    /// Processes a single streaming audio chunk (typically 4,096 samples = 256 ms) with persistent
    /// LSTM state and hysteresis speech-start / speech-end events.
    public func processStreamingChunk(
        _ samples: [Float],
        state: SpeechDetectorStreamState,
        config: SpeechSegmentationConfig = .default
    ) async throws -> SpeechStreamChunkResult {
        try await runOnQueue(queue) { cancellation in
            try cancellation.check()
            guard samples.allSatisfy(\.isFinite) else {
                throw BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")
            }
            let inference = try SileroInference(model: self.model)
            inference.restore(
                hiddenState: state.hiddenState,
                cellState: state.cellState,
                context: state.context
            )
            let chunk = samples.prefix(SileroVadModel.chunkSize)
            let prob = try inference.probability(for: chunk)
            let snapshot = inference.snapshotState()

            let entryThreshold = config.effectiveEntryThreshold
            let exitThreshold = config.effectiveNegativeThreshold
            let minSilenceSamples = max(0, Int((config.minSilenceDurationSeconds * Double(Self.sampleRate)).rounded()))

            let chunkStart = state.processedSamples
            let nextProcessed = chunkStart + chunk.count

            var isSpeech = state.isSpeechActive
            var triggeredStart = state.triggeredStartSample
            var silenceStart = state.silenceStartSample
            var event: SpeechStreamEvent? = nil

            if prob >= entryThreshold {
                silenceStart = nil
                if !isSpeech {
                    isSpeech = true
                    triggeredStart = chunkStart
                    event = SpeechStreamEvent(kind: .speechStart, sampleIndex: chunkStart)
                }
            } else if isSpeech && prob < exitThreshold {
                if silenceStart == nil {
                    silenceStart = chunkStart
                }
                if let sStart = silenceStart, (nextProcessed - sStart) >= minSilenceSamples {
                    isSpeech = false
                    triggeredStart = nil
                    silenceStart = nil
                    event = SpeechStreamEvent(kind: .speechEnd, sampleIndex: sStart)
                }
            } else if isSpeech {
                silenceStart = nil
            }

            let nextState = SpeechDetectorStreamState(
                hiddenState: snapshot.hidden,
                cellState: snapshot.cell,
                context: snapshot.context,
                isSpeechActive: isSpeech,
                triggeredStartSample: triggeredStart,
                silenceStartSample: silenceStart,
                processedSamples: nextProcessed
            )
            return SpeechStreamChunkResult(
                probability: prob,
                isSpeechActive: isSpeech,
                event: event,
                state: nextState
            )
        }
    }

    private func scoreFile(
        _ file: URL,
        cancellation: CancellationSignal
    ) throws -> (probabilities: [Float], sampleCount: Int) {
        let reader: ParakeetAudio.Reader
        do {
            reader = try ParakeetAudio.Reader(file)
        } catch {
            throw BuilderHelmAudioError.unsupportedAudio(error.localizedDescription)
        }
        return try scoreChunks(cancellation: cancellation) {
            do {
                return try reader.read(SileroVadModel.chunkSize)[...]
            } catch {
                throw BuilderHelmAudioError.unsupportedAudio(error.localizedDescription)
            }
        }
    }

    private func scoreSamples(
        _ samples: [Float],
        cancellation: CancellationSignal
    ) throws -> (probabilities: [Float], sampleCount: Int) {
        var offset = 0
        return try scoreChunks(cancellation: cancellation) {
            let end = offset + min(SileroVadModel.chunkSize, samples.count - offset)
            defer { offset = end }
            let chunk = samples[offset..<end]
            guard chunk.allSatisfy(\.isFinite) else {
                throw BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")
            }
            return chunk
        }
    }

    private func scoreChunks(
        cancellation: CancellationSignal,
        nextChunk: () throws -> ArraySlice<Float>
    ) throws -> (probabilities: [Float], sampleCount: Int) {
        let inference = try SileroInference(model: model)
        var probabilities: [Float] = []
        var sampleCount = 0
        while true {
            try cancellation.check()
            let chunk = try nextChunk()
            guard !chunk.isEmpty else { break }
            probabilities.append(try inference.probability(for: chunk))
            sampleCount += chunk.count
        }
        return (probabilities, sampleCount)
    }

    private static func chunkProbabilities(from probs: [Float], sampleCount: Int) -> [SpeechChunkProbability] {
        probs.enumerated().map { idx, p in
            let start = idx * SileroVadModel.chunkSize
            let end = min(sampleCount, start + SileroVadModel.chunkSize)
            return SpeechChunkProbability(chunkIndex: idx, startSample: start, endSample: end, probability: p)
        }
    }
}

private struct SileroInference {
    // Unified 256 ms Silero VAD takes 4096 new samples plus 64 samples of rolling context.
    private static let contextSize = 64
    private static var audioShape: [NSNumber] { [1, NSNumber(value: SileroVadModel.chunkSize + contextSize)] }
    private static var stateShape: [NSNumber] { [1, 128] }

    private let model: MLModel
    private let input: MLDictionaryFeatureProvider
    private let audio: MLMultiArray
    private let hidden: MLMultiArray
    private let cell: MLMultiArray

    init(model: MLModel) throws {
        self.model = model
        audio = try MLMultiArray(shape: Self.audioShape, dataType: .float32)
        hidden = try MLMultiArray(shape: Self.stateShape, dataType: .float32)
        cell = try MLMultiArray(shape: Self.stateShape, dataType: .float32)
        // CoreML does not initialize newly allocated arrays.
        for array in [audio, hidden, cell] {
            array.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in buffer.update(repeating: 0) }
        }
        input = try MLDictionaryFeatureProvider(dictionary: [
            "audio_input": audio,
            "hidden_state": hidden,
            "cell_state": cell,
        ])
    }

    static func validate(_ description: MLModelDescription) throws {
        let inputs = ["audio_input": audioShape, "hidden_state": stateShape, "cell_state": stateShape]
        let outputs: [String: [NSNumber]] = [
            "vad_output": [1, 1, 1], "new_hidden_state": stateShape, "new_cell_state": stateShape,
        ]
        for (expected, features) in [(inputs, description.inputDescriptionsByName),
                                     (outputs, description.outputDescriptionsByName)] {
            for (name, shape) in expected {
                guard let constraint = features[name]?.multiArrayConstraint,
                      constraint.shape == shape, constraint.dataType == .float32 else {
                    throw BuilderHelmAudioError.invalidModelConfiguration("Silero VAD has an incompatible \(name) tensor")
                }
            }
        }
    }

    func restore(hiddenState: [Float], cellState: [Float], context: [Float]) {
        hidden.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, _ in
            let n = min(dst.count, hiddenState.count)
            for i in 0..<n { dst[i] = hiddenState[i] }
        }
        cell.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, _ in
            let n = min(dst.count, cellState.count)
            for i in 0..<n { dst[i] = cellState[i] }
        }
        audio.withUnsafeMutableBufferPointer(ofType: Float.self) { dst, _ in
            let n = min(Self.contextSize, context.count)
            for i in 0..<n {
                dst[SileroVadModel.chunkSize + i] = context[i]
            }
        }
    }

    func snapshotState() -> (hidden: [Float], cell: [Float], context: [Float]) {
        var h = [Float](repeating: 0, count: 128)
        var c = [Float](repeating: 0, count: 128)
        var ctx = [Float](repeating: 0, count: Self.contextSize)
        hidden.withUnsafeBufferPointer(ofType: Float.self) { src in
            for i in 0..<min(h.count, src.count) { h[i] = src[i] }
        }
        cell.withUnsafeBufferPointer(ofType: Float.self) { src in
            for i in 0..<min(c.count, src.count) { c[i] = src[i] }
        }
        audio.withUnsafeBufferPointer(ofType: Float.self) { src in
            for i in 0..<Self.contextSize {
                ctx[i] = src[SileroVadModel.chunkSize + i]
            }
        }
        return (h, c, ctx)
    }

    func probability(for chunk: ArraySlice<Float>) throws -> Float {
        try autoreleasepool {
            audio.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
                for index in 0..<Self.contextSize {
                    buffer[index] = buffer[SileroVadModel.chunkSize + index]
                }
                for (index, sample) in chunk.enumerated() {
                    buffer[Self.contextSize + index] = sample
                }
                // Repeat the last sample for a partial final block, matching the reference.
                if let last = chunk.last {
                    for index in (Self.contextSize + chunk.count)..<buffer.count {
                        buffer[index] = last
                    }
                }
            }
            let output = try model.prediction(from: input)
            guard let value = output.featureValue(for: "vad_output")?.multiArrayValue,
                  let nextHidden = output.featureValue(for: "new_hidden_state")?.multiArrayValue,
                  let nextCell = output.featureValue(for: "new_cell_state")?.multiArrayValue else {
                throw BuilderHelmAudioError.invalidModelConfiguration("Silero VAD returned incomplete outputs")
            }
            let probability = value[0].floatValue
            guard probability.isFinite, (0...1).contains(probability) else {
                throw BuilderHelmAudioError.invalidModelConfiguration("Silero VAD returned an invalid probability")
            }
            nextHidden.transfer(to: hidden)
            nextCell.transfer(to: cell)
            return probability
        }
    }
}
