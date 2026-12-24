// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

import Foundation

/// Errors surfaced by the offline diarization pipeline.
enum OfflineDiarizationError: Error, LocalizedError {
    case modelNotLoaded(String)
    case invalidConfiguration(String)
    case invalidBatchSize(String)
    case processingFailed(String)
    case noSpeechDetected
    case exportFailed(String)
    /// A time span passed to `embedSpans` is not finite, ends before it starts, or starts after the audio ends.
    case invalidSpan(String)

    var errorDescription: String? {
        switch self {
        case .modelNotLoaded(let name):
            return "Model not loaded: \(name)"
        case .invalidConfiguration(let message):
            return "Invalid configuration: \(message)"
        case .invalidBatchSize(let message):
            return "Invalid batch size: \(message)"
        case .processingFailed(let message):
            return "Processing failed: \(message)"
        case .noSpeechDetected:
            return "No speech detected in audio"
        case .exportFailed(let message):
            return "Failed to export data: \(message)"
        case .invalidSpan(let message):
            return "Invalid span: \(message)"
        }
    }
}

/// Configuration values tuned to pyannote's community-1 pipeline.
/// Groups knobs by pipeline stage while keeping legacy property accessors
/// to minimize downstream churn.
struct OfflineDiarizerConfig: Sendable {

    /// Segmentation parameters. Threshold fields are ignored by powerset models like community-1 but
    /// remain for compatibility with non-powerset pipelines.
    struct Segmentation: Sendable {
        var windowDurationSeconds: Double
        var sampleRate: Int
        var minDurationOn: Double
        var minDurationOff: Double
        var stepRatio: Double
        var speechOnsetThreshold: Float
        var speechOffsetThreshold: Float
        /// Windows per segmentation model call (1...32). Peak memory grows with it: a 10 s window adds
        /// about 13 MB, so 32 peaks near 400 MB while 8 stays near 100 MB. Smaller batches don't change
        /// the output, and 8 runs at about the same speed per window as 32.
        var batchSize: Int

        static let community = Segmentation(
            windowDurationSeconds: 10.0,
            sampleRate: 16_000,
            minDurationOn: 0.0,
            minDurationOff: 0.0,
            // This with 1.0 min speech duration gives us ~1.4% worse DER but 2x the speed.
            stepRatio: 0.2,
            speechOnsetThreshold: 0.5,
            speechOffsetThreshold: 0.5,
            batchSize: 32
        )

        init(
            windowDurationSeconds: Double,
            sampleRate: Int,
            minDurationOn: Double,
            minDurationOff: Double,
            stepRatio: Double,
            speechOnsetThreshold: Float,
            speechOffsetThreshold: Float,
            batchSize: Int = 32
        ) {
            self.windowDurationSeconds = windowDurationSeconds
            self.sampleRate = sampleRate
            self.minDurationOn = minDurationOn
            self.minDurationOff = minDurationOff
            self.stepRatio = stepRatio
            self.speechOnsetThreshold = speechOnsetThreshold
            self.speechOffsetThreshold = speechOffsetThreshold
            self.batchSize = batchSize
        }
    }

    /// Strategy for skipping redundant embedding extractions in the offline pipeline.
    ///
    /// With overlapping segmentation windows (e.g., step ratio 0.15 = 85% overlap),
    /// consecutive windows produce nearly identical speaker masks for stable speech regions.
    /// Skipping the embedding model call for these redundant windows saves significant compute
    /// (the embedding model is the pipeline bottleneck at ~6.5ms per call on ANE).
    enum EmbeddingSkipStrategy: Sendable {
        /// No skipping — extract every embedding (default).
        case none
        /// Skip if the speaker mask has cosine similarity ≥ threshold compared to the mask
        /// that produced the currently cached embedding for this speaker. Prevents drift by
        /// always comparing against the mask that generated the cached embedding, not a
        /// rolling previous mask.
        ///
        /// Recommended threshold: 0.95 (≤1pp DER cost across VoxConverse/SCOTUS/Earnings-21).
        case maskSimilarity(threshold: Float)
    }

    struct Embedding: Sendable {
        var batchSize: Int
        var excludeOverlap: Bool
        var minSegmentDurationSeconds: Double
        var skipStrategy: EmbeddingSkipStrategy

        static let community = Embedding(
            batchSize: 32,
            excludeOverlap: true,
            minSegmentDurationSeconds: 1.0,
            skipStrategy: .none
        )

        init(
            batchSize: Int,
            excludeOverlap: Bool,
            minSegmentDurationSeconds: Double,
            skipStrategy: EmbeddingSkipStrategy = .none
        ) {
            self.batchSize = batchSize
            self.excludeOverlap = excludeOverlap
            self.minSegmentDurationSeconds = minSegmentDurationSeconds
            self.skipStrategy = skipStrategy
        }
    }

    struct Clustering: Sendable {
        /// Euclidean distance threshold for unit-normalized embeddings, in [0, 2].
        ///
        /// Applied directly as the AHC dendrogram cut distance (pyannote parity):
        /// embeddings closer than this merge into one cluster, so **larger values
        /// merge more aggressively and yield fewer speakers**.
        var threshold: Double

        /// VBx warm-start parameters (Fa controls precision, Fb controls recall).
        /// `community` uses Fa 0.1 rather than pyannote's 0.07: with the PLDA scale
        /// applied once, 0.07 merged quiet speakers on real calls (FluidAudio #1277).
        var warmStartFa: Double
        var warmStartFb: Double

        /// Minimum number of speakers. Ignored if `numSpeakers` is set.
        ///
        /// Only binds when the auto-detected count falls below it; it cannot
        /// change a partition whose count already satisfies the bound.
        var minSpeakers: Int?

        /// Maximum number of speakers. Ignored if `numSpeakers` is set.
        var maxSpeakers: Int?

        /// Exact number of speakers. Overrides `minSpeakers` and `maxSpeakers` when set.
        ///
        /// Treated as a target, not a guarantee: when it differs from the
        /// auto-detected count, embeddings are re-clustered with K-Means to this
        /// count, but downstream assignment may leave some clusters unused.
        var numSpeakers: Int?

        /// When true (pyannote parity), local speakers sharing a segmentation
        /// chunk are assigned to distinct clusters instead of each snapping to
        /// its nearest centroid independently. Automatically disabled when the
        /// speaker count is forced via `numSpeakers`/`minSpeakers`/`maxSpeakers`
        /// re-clustering.
        var constrainedAssignment: Bool

        static let community = Clustering(
            threshold: 0.6,
            warmStartFa: 0.1,
            warmStartFb: 0.8,
            minSpeakers: nil,
            maxSpeakers: nil,
            numSpeakers: nil,
            constrainedAssignment: true
        )

        init(
            threshold: Double,
            warmStartFa: Double,
            warmStartFb: Double,
            minSpeakers: Int? = nil,
            maxSpeakers: Int? = nil,
            numSpeakers: Int? = nil,
            constrainedAssignment: Bool = true
        ) {
            self.threshold = threshold
            self.warmStartFa = warmStartFa
            self.warmStartFb = warmStartFb
            self.minSpeakers = minSpeakers
            self.maxSpeakers = maxSpeakers
            self.numSpeakers = numSpeakers
            self.constrainedAssignment = constrainedAssignment
        }
    }

    struct VBx: Sendable {
        var maxIterations: Int
        var convergenceTolerance: Double

        // Default values from pyannote.community-1
        static let community = VBx(
            maxIterations: 20,
            convergenceTolerance: 1e-4
        )

        init(
            maxIterations: Int,
            convergenceTolerance: Double
        ) {
            self.maxIterations = maxIterations
            self.convergenceTolerance = convergenceTolerance
        }
    }

    struct PostProcessing: Sendable {
        var minGapDurationSeconds: Double

        /// When true, output segments are made non-overlapping by trimming later segments
        /// so that only one speaker is active at any given time: a segment that starts while an
        /// earlier one is still active starts when that one ends, and is dropped if nothing, or less
        /// than `Embedding.minSegmentDurationSeconds`, is left.
        /// Use it when every instant needs a single speaker, for example to attribute ASR words.
        ///
        /// Defaults to false, which keeps overlapping speech like pyannote community-1's main
        /// `speaker_diarization` output. Trimming drops the second speaker of every overlap, which
        /// counts as missed speech when overlap is scored (#1049).
        ///
        /// This is independent of `Embedding.excludeOverlap` which controls overlap masking
        /// during embedding extraction.
        var exclusiveSegments: Bool

        static let community = PostProcessing(
            minGapDurationSeconds: 0.1,
            exclusiveSegments: false
        )

        init(minGapDurationSeconds: Double, exclusiveSegments: Bool = false) {
            self.minGapDurationSeconds = minGapDurationSeconds
            self.exclusiveSegments = exclusiveSegments
        }
    }

    /// Optional post-pass that re-embeds aggregated timeline spans whose per-cluster vote
    /// sums are all zero and assigns them to the closest speaker centroid.
    ///
    /// A frame ends up with zero votes when the active local speaker slot received no
    /// embedding in any covering window (assignment −2 everywhere). Reconstruction would
    /// otherwise tie-break such frames arbitrarily to cluster 0, silently absorbing whole
    /// speaker turns into the surrounding speaker's segment. Since zero votes means there
    /// is no incumbent evidence at all, the re-embedded span is assigned to the best
    /// centroid regardless of margin.
    struct ZeroVoteReembed: Sendable {
        /// Whether the post-pass runs. `false` by default — upstream behavior unchanged.
        var enabled: Bool

        /// Minimum duration (seconds) of a contiguous zero-vote run eligible for re-embed.
        /// Shorter runs keep the existing tie-break behavior.
        var minDurationSeconds: Double

        /// Post-pass disabled (default).
        static let disabled = ZeroVoteReembed()

        init(enabled: Bool = false, minDurationSeconds: Double = 0.4) {
            self.enabled = enabled
            self.minDurationSeconds = minDurationSeconds
        }
    }


    var segmentation: Segmentation
    var embedding: Embedding
    var clustering: Clustering
    var vbx: VBx
    var postProcessing: PostProcessing
    var zeroVoteReembed: ZeroVoteReembed

    init(
        segmentation: Segmentation = .community,
        embedding: Embedding = .community,
        clustering: Clustering = .community,
        vbx: VBx = .community,
        postProcessing: PostProcessing = .community,
        zeroVoteReembed: ZeroVoteReembed = .disabled
    ) {
        self.segmentation = segmentation
        self.embedding = embedding
        self.clustering = clustering
        self.vbx = vbx
        self.postProcessing = postProcessing
        self.zeroVoteReembed = zeroVoteReembed
    }

    /// Number of samples processed per segmentation window.
    var samplesPerWindow: Int {
        Int(Double(segmentation.sampleRate) * segmentation.windowDurationSeconds)
    }

    var samplesPerStep: Int {
        max(1, Int(Double(samplesPerWindow) * segmentation.stepRatio))
    }

    /// Validate configuration values and throw if they fall outside expected ranges.
    func validate() throws {
        // Euclidean distances between unit-normalized embeddings live in [0, 2].
        let maxClusteringThreshold = 2.0
        guard clustering.threshold > 0, clustering.threshold <= maxClusteringThreshold else {
            throw OfflineDiarizationError.invalidConfiguration(
                "clustering.threshold must be within (0, 2], got \(clustering.threshold)"
            )
        }

        guard clustering.warmStartFa > 0, clustering.warmStartFb > 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "clustering warm-start Fa/Fb must be positive (Fa=\(clustering.warmStartFa), Fb=\(clustering.warmStartFb))"
            )
        }

        guard segmentation.windowDurationSeconds > 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "segmentation.windowDurationSeconds must be positive, got \(segmentation.windowDurationSeconds)"
            )
        }

        guard segmentation.sampleRate > 0 else {
            throw OfflineDiarizationError.invalidConfiguration("sampleRate must be positive")
        }

        guard segmentation.stepRatio > 0, segmentation.stepRatio <= 1 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "segmentation.stepRatio must be within (0, 1], got \(segmentation.stepRatio)"
            )
        }

        guard (1...32).contains(segmentation.batchSize) else {
            throw OfflineDiarizationError.invalidBatchSize(
                "segmentation.batchSize must be within 1...32 (the segmentation model's batch range), got \(segmentation.batchSize)"
            )
        }

        guard embedding.batchSize > 0 else {
            throw OfflineDiarizationError.invalidBatchSize("embeddingBatchSize must be > 0")
        }

        guard embedding.batchSize <= 32 else {
            throw OfflineDiarizationError.invalidBatchSize(
                "embeddingBatchSize must be <= 32 to fit PLDA batch limits"
            )
        }

        guard vbx.maxIterations > 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "maxVBxIterations must be > 0, got \(vbx.maxIterations)"
            )
        }

        guard vbx.convergenceTolerance > 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "convergenceTolerance must be positive"
            )
        }

        guard embedding.minSegmentDurationSeconds >= 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "embedding.minSegmentDuration must be >= 0"
            )
        }

        guard postProcessing.minGapDurationSeconds >= 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "minGapDuration must be >= 0"
            )
        }

        guard zeroVoteReembed.minDurationSeconds >= 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "zeroVoteReembed.minDurationSeconds must be >= 0, got \(zeroVoteReembed.minDurationSeconds)"
            )
        }

        guard segmentation.minDurationOn >= 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "segmentation.minDurationOn must be >= 0"
            )
        }

        guard segmentation.minDurationOff >= 0 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "segmentation.minDurationOff must be >= 0"
            )
        }

        guard segmentation.speechOnsetThreshold >= 0, segmentation.speechOnsetThreshold <= 1 else {
            throw OfflineDiarizationError.invalidConfiguration(
                "speechOnsetThreshold must be within [0, 1], got \(segmentation.speechOnsetThreshold)"
            )
        }

        guard segmentation.speechOffsetThreshold >= 0,
            segmentation.speechOffsetThreshold <= segmentation.speechOnsetThreshold
        else {
            throw OfflineDiarizationError.invalidConfiguration(
                "speechOffsetThreshold must be within [0, speechOnsetThreshold], got \(segmentation.speechOffsetThreshold)"
            )
        }

    }

    var clusteringThreshold: Double {
        get { clustering.threshold }
        set { clustering.threshold = newValue }
    }

    var Fa: Double {
        get { clustering.warmStartFa }
        set { clustering.warmStartFa = newValue }
    }

    var Fb: Double {
        get { clustering.warmStartFb }
        set { clustering.warmStartFb = newValue }
    }

    var windowDuration: Double {
        get { segmentation.windowDurationSeconds }
        set { segmentation.windowDurationSeconds = newValue }
    }

    var sampleRate: Int {
        get { segmentation.sampleRate }
        set { segmentation.sampleRate = newValue }
    }

    var embeddingBatchSize: Int {
        get { embedding.batchSize }
        set { embedding.batchSize = newValue }
    }

    var maxVBxIterations: Int {
        get { vbx.maxIterations }
        set { vbx.maxIterations = newValue }
    }

    var convergenceTolerance: Double {
        get { vbx.convergenceTolerance }
        set { vbx.convergenceTolerance = newValue }
    }

    var embeddingExcludeOverlap: Bool {
        get { embedding.excludeOverlap }
        set { embedding.excludeOverlap = newValue }
    }

    var embeddingSkipStrategy: EmbeddingSkipStrategy {
        get { embedding.skipStrategy }
        set { embedding.skipStrategy = newValue }
    }

    var minSegmentDuration: Double {
        get { embedding.minSegmentDurationSeconds }
        set { embedding.minSegmentDurationSeconds = newValue }
    }

    var minGapDuration: Double {
        get { postProcessing.minGapDurationSeconds }
        set { postProcessing.minGapDurationSeconds = newValue }
    }

    var exclusiveSegments: Bool {
        get { postProcessing.exclusiveSegments }
        set { postProcessing.exclusiveSegments = newValue }
    }


    var speechOnsetThreshold: Float {
        get { segmentation.speechOnsetThreshold }
        set { segmentation.speechOnsetThreshold = newValue }
    }

    var speechOffsetThreshold: Float {
        get { segmentation.speechOffsetThreshold }
        set { segmentation.speechOffsetThreshold = newValue }
    }

    var segmentationMinDurationOn: Double {
        get { segmentation.minDurationOn }
        set { segmentation.minDurationOn = newValue }
    }

    var segmentationMinDurationOff: Double {
        get { segmentation.minDurationOff }
        set { segmentation.minDurationOff = newValue }
    }

    var segmentationStepRatio: Double {
        get { segmentation.stepRatio }
        set { segmentation.stepRatio = newValue }
    }

    static var `default`: OfflineDiarizerConfig {
        OfflineDiarizerConfig()
    }
}

/// Raw segmentation logits over the local powerset predictions for each chunk.
@available(macOS 13.0, iOS 16.0, *)
struct SegmentationLogits: Sendable {
    let chunkIndex: Int
    let startSample: Int
    let endSample: Int
    let logits: [[Float]]  // frames × classes
}

/// Segmentation output aggregated across all processed windows.
@available(macOS 13.0, iOS 16.0, *)
struct SegmentationOutput: Sendable {
    let logProbs: [[[Float]]]
    /// Soft speaker activity weights per chunk/frame/speaker (0.0...1.0 values).
    let speakerWeights: [[[Float]]]
    let numChunks: Int
    let numFrames: Int
    let numSpeakers: Int
    let chunkOffsets: [Double]
    let frameDuration: Double

    init(
        logProbs: [[[Float]]],
        speakerWeights: [[[Float]]] = [],
        numChunks: Int,
        numFrames: Int,
        numSpeakers: Int,
        chunkOffsets: [Double] = [],
        frameDuration: Double = 0
    ) {
        self.logProbs = logProbs
        self.speakerWeights = speakerWeights
        self.numChunks = numChunks
        self.numFrames = numFrames
        self.numSpeakers = numSpeakers
        self.chunkOffsets = chunkOffsets
        self.frameDuration = frameDuration
    }
}

/// Incremental segmentation chunk emitted while the model processes audio.
@available(macOS 13.0, iOS 16.0, *)
struct SegmentationChunk: Sendable {
    let chunkIndex: Int
    let chunkOffsetSeconds: Double
    let frameDuration: Double
    let logProbs: [[Float]]
    let speakerWeights: [[Float]]

    init(
        chunkIndex: Int,
        chunkOffsetSeconds: Double,
        frameDuration: Double,
        logProbs: [[Float]],
        speakerWeights: [[Float]]
    ) {
        self.chunkIndex = chunkIndex
        self.chunkOffsetSeconds = chunkOffsetSeconds
        self.frameDuration = frameDuration
        self.logProbs = logProbs
        self.speakerWeights = speakerWeights
    }
}

enum SegmentationChunkContinuation: Sendable {
    case `continue`
    case stop
}

typealias SegmentationChunkHandler = @Sendable (SegmentationChunk) -> SegmentationChunkContinuation

/// Result returned by the VBx refinement step.
@available(macOS 13.0, iOS 16.0, *)
struct VBxOutput: Sendable {
    let gamma: [[Double]]
    let pi: [Double]
    let hardClusters: [[Int]]
    let centroids: [[Double]]
    let numClusters: Int
    let elbos: [Double]

    /// Whether the speaker count was adjusted due to constraints.
    var wasAdjusted: Bool = false

    /// Original cluster count before constraint adjustment (nil if not adjusted).
    var originalClusterCount: Int?

    init(
        gamma: [[Double]],
        pi: [Double],
        hardClusters: [[Int]],
        centroids: [[Double]],
        numClusters: Int,
        elbos: [Double],
        wasAdjusted: Bool = false,
        originalClusterCount: Int? = nil
    ) {
        self.gamma = gamma
        self.pi = pi
        self.hardClusters = hardClusters
        self.centroids = centroids
        self.numClusters = numClusters
        self.elbos = elbos
        self.wasAdjusted = wasAdjusted
        self.originalClusterCount = originalClusterCount
    }

    /// Mixture-weight epsilon below which a VBx cluster counts as collapsed.
    static let activeClusterEpsilon = 1e-7

    /// Number of clusters VBx actually kept (mixture weight above epsilon).
    ///
    /// VBx is warm-started with the AHC cluster count (`numClusters`) and prunes
    /// clusters by driving their mixture weight to zero, so this — not
    /// `numClusters` — is the auto-detected speaker count (pyannote parity).
    ///
    /// Note: a cluster can keep trace mixture weight without ever being any
    /// embedding's best cluster; `assignedClusterCount` is the count callers
    /// actually observe after hard assignment.
    var activeClusterCount: Int {
        guard !pi.isEmpty else { return numClusters }
        return pi.filter { $0 > Self.activeClusterEpsilon }.count
    }

    /// Number of clusters that win at least one embedding's argmax responsibility.
    ///
    /// A cluster can survive the `pi > epsilon` test while never being any
    /// embedding's best cluster; it then receives no hard assignments and
    /// vanishes from the pipeline output. Speaker-count constraints must be
    /// checked against this count — the one callers see — or a request equal to
    /// the pi-census is silently ignored while the output shows fewer speakers.
    var assignedClusterCount: Int {
        guard !gamma.isEmpty else { return activeClusterCount }
        var winners = Set<Int>()
        for row in gamma {
            guard !row.isEmpty else { continue }
            var best = 0
            var bestValue = row[0]
            for index in 1..<row.count where row[index] > bestValue {
                bestValue = row[index]
                best = index
            }
            winners.insert(best)
        }
        return winners.isEmpty ? activeClusterCount : winners.count
    }
}

/// Intermediate representation of an embedding associated with its timeline.
@available(macOS 13.0, iOS 16.0, *)
struct TimedEmbedding: Sendable {
    let chunkIndex: Int
    let speakerIndex: Int
    let startFrame: Int
    let endFrame: Int
    let frameWeights: [Float]
    let startTime: Double
    let endTime: Double
    let embedding256: [Float]
    let rho128: [Double]
}

// MARK: - Convenience Methods

extension OfflineDiarizerConfig {
    /// Returns a copy with speaker count constraints applied.
    ///
    /// Following pyannote's behavior, `numSpeakers` takes precedence over `min`/`max`.
    /// This method clears any previously set `numSpeakers` value.
    ///
    /// - Parameters:
    ///   - min: Minimum number of speakers (nil for no minimum, defaults to 1).
    ///   - max: Maximum number of speakers (nil for no maximum, defaults to embedding count).
    /// - Returns: New config with constraints applied.
    /// - Note: Clears `numSpeakers`. Use `withSpeakers(exactly:)` for exact count.
    func withSpeakers(min: Int? = nil, max: Int? = nil) -> OfflineDiarizerConfig {
        var copy = self
        copy.clustering.minSpeakers = min
        copy.clustering.maxSpeakers = max
        copy.clustering.numSpeakers = nil
        return copy
    }

    /// Returns a copy with exact speaker count.
    ///
    /// Following pyannote's behavior, `numSpeakers` takes precedence over `min`/`max`.
    /// This method clears any previously set `minSpeakers` and `maxSpeakers` values.
    ///
    /// - Parameter exactly: Exact number of speakers to detect.
    /// - Returns: New config with exact speaker count.
    /// - Note: Clears `minSpeakers` and `maxSpeakers`. Use `withSpeakers(min:max:)` for range.
    func withSpeakers(exactly count: Int) -> OfflineDiarizerConfig {
        var copy = self
        copy.clustering.numSpeakers = count
        copy.clustering.minSpeakers = nil
        copy.clustering.maxSpeakers = nil
        return copy
    }
}
