import AVFoundation
import CoreML
import Foundation
import ParakeetRuntime

/// A speech interval attributed to a recording-local speaker, numbered in order of first appearance.
/// Intervals from different speakers can overlap.
public struct SpeakerTurn: Equatable, Sendable {
    public let speaker: Int
    public let startSeconds: Double
    public let endSeconds: Double

    public init(speaker: Int, startSeconds: Double, endSeconds: Double) {
        self.speaker = speaker
        self.startSeconds = startSeconds
        self.endSeconds = endSeconds
    }
}

/// Stage-level wall-clock timing breakdown for one `OfflineDiarizer` run.
public struct OfflineDiarizationTimings: Equatable, Sendable {
    public let audioLoadSeconds: TimeInterval
    public let segmentationSeconds: TimeInterval
    public let embeddingSeconds: TimeInterval
    public let clusteringSeconds: TimeInterval
    public let totalSeconds: TimeInterval

    public init(
        audioLoadSeconds: TimeInterval = 0,
        segmentationSeconds: TimeInterval = 0,
        embeddingSeconds: TimeInterval = 0,
        clusteringSeconds: TimeInterval = 0,
        totalSeconds: TimeInterval = 0
    ) {
        self.audioLoadSeconds = audioLoadSeconds
        self.segmentationSeconds = segmentationSeconds
        self.embeddingSeconds = embeddingSeconds
        self.clusteringSeconds = clusteringSeconds
        self.totalSeconds = totalSeconds
    }
}

/// Full diarization result including per-speaker 256-dim WeSpeaker voiceprint embeddings and timings.
public struct OfflineDiarizationResult: Equatable, Sendable {
    public let turns: [SpeakerTurn]
    /// 256-dim L2-normalized centroid embedding keyed by 1-based `SpeakerTurn.speaker`.
    public let speakerEmbeddings: [Int: [Float]]
    public let timings: OfflineDiarizationTimings

    public init(
        turns: [SpeakerTurn],
        speakerEmbeddings: [Int: [Float]],
        timings: OfflineDiarizationTimings
    ) {
        self.turns = turns
        self.speakerEmbeddings = speakerEmbeddings
        self.timings = timings
    }
}

/// Configurable Community-1 offline diarization parameters.
public struct OfflineDiarizerConfiguration: Equatable, Sendable {
    /// Exact number of speakers when known in advance (`nil` = automatic estimation).
    public var numSpeakers: Int?
    /// Minimum number of speakers to detect (`nil` = unconstrained).
    public var minSpeakers: Int?
    /// Maximum number of speakers to detect (`nil` = unconstrained).
    public var maxSpeakers: Int?
    /// Agglomerative clustering threshold (`0.6` default matching pyannote Community-1).
    public var clusteringThreshold: Double
    /// Core ML batch size for embedding & PLDA extraction (`1...32`, default `32`).
    public var embeddingBatchSize: Int
    /// Core ML batch size for segmentation windows (`nil` = auto: `32` in-memory, `8` disk-backed).
    public var segmentationBatchSize: Int?
    /// Optional cosine-similarity threshold (`0...1`) to skip redundant embedding extractions across overlapping windows.
    public var embeddingSkipSimilarityThreshold: Float?
    /// Files longer than this duration (default 20 minutes) automatically switch to disk-backed streaming to cap RAM.
    /// Set to `0` to always force disk-backed mode or `.infinity` to always keep audio in RAM.
    public var diskBackedThresholdSeconds: Double

    public static let `default` = OfflineDiarizerConfiguration()

    public init(
        numSpeakers: Int? = nil,
        minSpeakers: Int? = nil,
        maxSpeakers: Int? = nil,
        clusteringThreshold: Double = 0.6,
        embeddingBatchSize: Int = 32,
        segmentationBatchSize: Int? = nil,
        embeddingSkipSimilarityThreshold: Float? = nil,
        diskBackedThresholdSeconds: Double = 20 * 60
    ) {
        self.numSpeakers = numSpeakers
        self.minSpeakers = minSpeakers
        self.maxSpeakers = maxSpeakers
        self.clusteringThreshold = clusteringThreshold
        self.embeddingBatchSize = max(1, min(32, embeddingBatchSize))
        self.segmentationBatchSize = segmentationBatchSize
        self.embeddingSkipSimilarityThreshold = embeddingSkipSimilarityThreshold
        self.diskBackedThresholdSeconds = diskBackedThresholdSeconds
    }

    func makeInternalConfig(useDiskBacked: Bool) -> OfflineDiarizerConfig {
        var cfg = OfflineDiarizerConfig.default
        cfg.clustering.numSpeakers = numSpeakers
        cfg.clustering.minSpeakers = minSpeakers
        cfg.clustering.maxSpeakers = maxSpeakers
        cfg.clustering.threshold = clusteringThreshold
        cfg.embedding.batchSize = max(1, min(32, embeddingBatchSize))
        cfg.segmentation.batchSize = segmentationBatchSize ?? (useDiskBacked ? 8 : 32)
        if let skipThreshold = embeddingSkipSimilarityThreshold {
            cfg.embedding.skipStrategy = .maskSimilarity(threshold: skipThreshold)
        } else {
            cfg.embedding.skipStrategy = .none
        }
        return cfg
    }
}

/// On-device speaker diarization using pyannote Community-1, WeSpeaker, and VBx.
public actor OfflineDiarizer {
    private let models: Community1Models
    public let defaultConfiguration: OfflineDiarizerConfiguration

    /// Verifies and caches the pinned models before opening them for local inference.
    public static func load(
        computeUnits: ComputeUnits = .neuralEngine,
        configuration: OfflineDiarizerConfiguration = .default,
        store: ModelStore = .shared,
        progress: (@Sendable (DownloadProgress) -> Void)? = nil
    ) async throws -> OfflineDiarizer {
        let directory = try await store.download(Community1Assets.download, progress: progress)
        return try await runOnQueue(.global(qos: .userInitiated)) { _ in
            try OfflineDiarizer(modelDirectory: directory, computeUnits: computeUnits, configuration: configuration)
        }
    }

    /// Opens a directory with the Community-1 Core ML models and PLDA parameters. Loading is synchronous.
    public init(
        modelDirectory: URL,
        computeUnits: ComputeUnits = .neuralEngine,
        configuration: OfflineDiarizerConfiguration = .default
    ) throws {
        self.models = try Community1Models(directory: modelDirectory, computeUnits: computeUnits.coreML)
        self.defaultConfiguration = configuration
    }

    /// Diarizes an audio file and returns speaker turns on its original timeline.
    /// Automatically uses an in-memory fast path for normal meetings (<= `diskBackedThresholdSeconds`)
    /// and disk-backed streaming for long recordings to cap peak RAM.
    public func diarize(
        file: URL,
        configuration: OfflineDiarizerConfiguration? = nil
    ) async throws -> [SpeakerTurn] {
        try await diarizeDetailed(file: file, configuration: configuration).turns
    }

    /// Accepts mono 16 kHz Float32 PCM and returns speaker turns on its original timeline.
    public func diarize(
        samples: [Float],
        configuration: OfflineDiarizerConfiguration? = nil
    ) async throws -> [SpeakerTurn] {
        try await diarizeDetailed(samples: samples, configuration: configuration).turns
    }

    /// Diarizes an audio file and returns speaker turns, 256-dim speaker embeddings, and stage timings.
    public func diarizeDetailed(
        file: URL,
        configuration: OfflineDiarizerConfiguration? = nil
    ) async throws -> OfflineDiarizationResult {
        let cfg = configuration ?? defaultConfiguration
        let loadStart = Date()
        let estimatedSeconds = Self.estimatedDurationSeconds(file)
        let useDiskBacked: Bool
        if cfg.diskBackedThresholdSeconds <= 0 {
            useDiskBacked = true
        } else if cfg.diskBackedThresholdSeconds.isInfinite {
            useDiskBacked = false
        } else if let est = estimatedSeconds {
            useDiskBacked = est > cfg.diskBackedThresholdSeconds
        } else {
            useDiskBacked = true
        }

        if useDiskBacked {
            let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("bha-diarization-\(UUID())")
            defer { try? FileManager.default.removeItem(at: scratch) }
            let source = try await DiskBackedAudioSampleSource(file: file, scratchFile: scratch)
            let loadTime = Date().timeIntervalSince(loadStart)
            return try await diarize(
                source: source,
                internalConfig: cfg.makeInternalConfig(useDiskBacked: true),
                audioLoadSeconds: loadTime
            )
        } else {
            let samples = try Self.loadMono16kInMemory(file)
            let loadTime = Date().timeIntervalSince(loadStart)
            return try await diarize(
                source: ArrayAudioSampleSource(samples: samples),
                internalConfig: cfg.makeInternalConfig(useDiskBacked: false),
                audioLoadSeconds: loadTime
            )
        }
    }

    /// Diarizes mono 16 kHz Float32 PCM and returns speaker turns, 256-dim speaker embeddings, and stage timings.
    public func diarizeDetailed(
        samples: [Float],
        configuration: OfflineDiarizerConfiguration? = nil
    ) async throws -> OfflineDiarizationResult {
        guard samples.allSatisfy(\.isFinite) else {
            throw BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")
        }
        let cfg = configuration ?? defaultConfiguration
        return try await diarize(
            source: ArrayAudioSampleSource(samples: samples),
            internalConfig: cfg.makeInternalConfig(useDiskBacked: false),
            audioLoadSeconds: 0
        )
    }

    private func diarize(
        source: any AudioSampleSource,
        internalConfig: OfflineDiarizerConfig,
        audioLoadSeconds: TimeInterval
    ) async throws -> OfflineDiarizationResult {
        try Task.checkCancellation()
        guard source.sampleCount > 0 else {
            return OfflineDiarizationResult(
                turns: [],
                speakerEmbeddings: [:],
                timings: OfflineDiarizationTimings(audioLoadSeconds: audioLoadSeconds, totalSeconds: audioLoadSeconds)
            )
        }
        let output: Community1PipelineOutput
        do {
            output = try await Community1Pipeline(models: models, config: internalConfig).processDetailed(audioSource: source)
        } catch OfflineDiarizationError.noSpeechDetected {
            try Task.checkCancellation()
            return OfflineDiarizationResult(
                turns: [],
                speakerEmbeddings: [:],
                timings: OfflineDiarizationTimings(audioLoadSeconds: audioLoadSeconds, totalSeconds: audioLoadSeconds)
            )
        }

        let duration = Double(source.sampleCount) / 16_000
        let ordered = output.segments.sorted {
            ($0.startTimeSeconds, $0.endTimeSeconds, $0.speakerId) < ($1.startTimeSeconds, $1.endTimeSeconds, $1.speakerId)
        }
        var labels: [String: Int] = [:]
        var embeddings: [Int: [Float]] = [:]
        let turns: [SpeakerTurn] = ordered.compactMap { segment in
            let start = max(0, Double(segment.startTimeSeconds))
            let end = min(duration, Double(segment.endTimeSeconds))
            guard end > start else { return nil }
            let label = labels[segment.speakerId] ?? labels.count + 1
            labels[segment.speakerId] = label
            if embeddings[label] == nil, !segment.embedding.isEmpty {
                embeddings[label] = segment.embedding
            }
            return SpeakerTurn(speaker: label, startSeconds: start, endSeconds: end)
        }

        let timings = OfflineDiarizationTimings(
            audioLoadSeconds: audioLoadSeconds,
            segmentationSeconds: output.timings.segmentationSeconds,
            embeddingSeconds: output.timings.embeddingSeconds,
            clusteringSeconds: output.timings.clusteringSeconds,
            totalSeconds: audioLoadSeconds + output.timings.totalSeconds
        )
        return OfflineDiarizationResult(turns: turns, speakerEmbeddings: embeddings, timings: timings)
    }

    private static func estimatedDurationSeconds(_ file: URL) -> Double? {
        guard let audioFile = try? AVAudioFile(forReading: file) else { return nil }
        let sr = audioFile.processingFormat.sampleRate
        guard sr > 0 else { return nil }
        return Double(audioFile.length) / sr
    }

    private static func loadMono16kInMemory(_ file: URL) throws -> [Float] {
        do {
            return try SpeechRecognizer.loadAudio(file)
        } catch {
            throw BuilderHelmAudioError.unsupportedAudio(error.localizedDescription)
        }
    }
}
