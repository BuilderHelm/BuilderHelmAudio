// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

import Accelerate
@preconcurrency import CoreML
import Foundation
import OSLog

@available(macOS 14.0, iOS 17.0, *)
private enum OfflinePreparationWorkerResult: Sendable {
    case segmentation(SegmentationOutput, TimeInterval)
    case embeddings([TimedEmbedding], TimeInterval)
}

struct Community1PipelineOutput: Sendable {
    let segments: [TimedSpeakerSegment]
    let timings: OfflineDiarizationTimings
}

final class Community1Pipeline {
    private let logger = Logger(subsystem: "com.builderhelm.audio", category: "OfflineDiarizer")
    private let config: OfflineDiarizerConfig
    private let models: Community1Models

    init(models: Community1Models, config: OfflineDiarizerConfig = .default) {
        self.models = models
        self.config = config
    }

    func process(audioSource: AudioSampleSource) async throws -> [TimedSpeakerSegment] {
        try await processDetailed(audioSource: audioSource).segments
    }

    func processDetailed(audioSource: AudioSampleSource) async throws -> Community1PipelineOutput {
        try Task.checkCancellation()
        let totalStart = Date()
        let prepared = try await prepare(audioSource: audioSource)
        try Task.checkCancellation()
        let clusterStart = Date()
        let segments = try cluster(prepared)
        let clusterTime = Date().timeIntervalSince(clusterStart)
        let timings = OfflineDiarizationTimings(
            segmentationSeconds: prepared.segmentationSeconds,
            embeddingSeconds: prepared.embeddingSeconds,
            clusteringSeconds: clusterTime,
            totalSeconds: Date().timeIntervalSince(totalStart)
        )
        return Community1PipelineOutput(segments: segments, timings: timings)
    }

    private struct Prepared {
        let audioSource: AudioSampleSource
        let segmentation: SegmentationOutput
        let timedEmbeddings: [TimedEmbedding]
        let segmentationSeconds: TimeInterval
        let embeddingSeconds: TimeInterval
    }

    private func prepare(audioSource: AudioSampleSource) async throws -> Prepared {
        let streamPair = AsyncThrowingStream<SegmentationChunk, Error>.makeStream()
        let chunkStream = streamPair.stream
        let chunkContinuation = streamPair.continuation

        let capturedModels = models
        let capturedConfig = config

        let results = try await withThrowingTaskGroup(
            of: OfflinePreparationWorkerResult.self,
            returning: (
                segmentation: (SegmentationOutput, TimeInterval),
                embeddings: ([TimedEmbedding], TimeInterval)
            ).self
        ) { group in
            group.addTask(priority: .userInitiated) { [capturedModels, capturedConfig] in
                let processor = OfflineSegmentationProcessor()
                let start = Date()
                do {
                    let segmentation = try await processor.process(
                        audioSource: audioSource,
                        segmentationModel: capturedModels.segmentationModel,
                        config: capturedConfig,
                        chunkHandler: { chunk in
                            switch chunkContinuation.yield(chunk) {
                            case .enqueued, .dropped:
                                return .continue
                            case .terminated:
                                return .stop
                            @unknown default:
                                return .stop
                            }
                        }
                    )
                    chunkContinuation.finish()
                    return .segmentation(
                        segmentation,
                        Date().timeIntervalSince(start)
                    )
                } catch {
                    chunkContinuation.finish(throwing: error)
                    throw error
                }
            }

            group.addTask(priority: .userInitiated) { [capturedModels, capturedConfig] in
                let extractor = OfflineEmbeddingExtractor(
                    fbankModel: capturedModels.fbankModel,
                    embeddingModel: capturedModels.embeddingModel,
                    pldaTransform: PLDATransform(
                        pldaRhoModel: capturedModels.pldaRhoModel,
                        psi: capturedModels.pldaPsi
                    ),
                    config: capturedConfig
                )
                let start = Date()
                let embeddings = try await extractor.extractEmbeddings(
                    audioSource: audioSource,
                    segmentationStream: chunkStream
                )
                return .embeddings(
                    embeddings,
                    Date().timeIntervalSince(start)
                )
            }

            var segmentationResult: (SegmentationOutput, TimeInterval)?
            var embeddingResult: ([TimedEmbedding], TimeInterval)?

            do {
                while let result = try await group.next() {
                    switch result {
                    case .segmentation(let segmentation, let duration):
                        segmentationResult = (segmentation, duration)
                    case .embeddings(let embeddings, let duration):
                        embeddingResult = (embeddings, duration)
                    }
                }
            } catch {
                group.cancelAll()
                chunkContinuation.finish(throwing: error)
                throw error
            }

            guard let segmentationResult, let embeddingResult else {
                throw OfflineDiarizationError.processingFailed(
                    "Offline preparation workers ended without complete results"
                )
            }
            return (segmentationResult, embeddingResult)
        }

        let segmentationResult = results.segmentation
        let embeddingResult = results.embeddings

        let (segmentation, segmentationTime) = segmentationResult
        logger.debug("Segmentation completed in \(segmentationTime)s (async)")

        let (timedEmbeddings, embeddingTime) = embeddingResult
        logger.debug("Embedding extraction produced \(timedEmbeddings.count) vectors in \(embeddingTime)s (async)")

        return Prepared(
            audioSource: audioSource,
            segmentation: segmentation,
            timedEmbeddings: timedEmbeddings,
            segmentationSeconds: segmentationTime,
            embeddingSeconds: embeddingTime
        )
    }

    private func cluster(_ prepared: Prepared) throws -> [TimedSpeakerSegment] {
        let audioSource = prepared.audioSource
        let segmentation = prepared.segmentation
        let timedEmbeddings = prepared.timedEmbeddings

        let pldaTransform = PLDATransform(pldaRhoModel: models.pldaRhoModel, psi: models.pldaPsi)

        guard !timedEmbeddings.isEmpty else {
            throw OfflineDiarizationError.noSpeechDetected
        }

        let embeddingFeatures = timedEmbeddings.map { $0.embedding256.map { Double($0) } }
        let rhoFeatures = timedEmbeddings.map { $0.rho128 }

        let clusteringStart = Date()
        let trainingIndices = Self.selectTrainingEmbeddings(
            timedEmbeddings: timedEmbeddings,
            segmentation: segmentation
        )

        let trainingEmbeddings = trainingIndices.map { embeddingFeatures[$0] }
        let trainingRho = trainingIndices.map { rhoFeatures[$0] }

        logger.debug(
            "Clustering will train on \(trainingEmbeddings.count)/\(timedEmbeddings.count) embeddings (finite, clean speech)"
        )

        let initialClusters: [Int]
        if trainingEmbeddings.count >= 2 {
            initialClusters = AHCClustering().cluster(
                embeddingFeatures: trainingEmbeddings,
                threshold: config.clusteringThreshold
            )
        } else {
            initialClusters = Array(repeating: 0, count: trainingEmbeddings.count)
        }

        let vbxOutput: VBxOutput
        if !trainingRho.isEmpty, !initialClusters.isEmpty {
            let hasConstraints =
                config.clustering.numSpeakers != nil
                || config.clustering.minSpeakers != nil
                || config.clustering.maxSpeakers != nil

            let constraints: SpeakerCountConstraints? =
                hasConstraints
                ? SpeakerCountConstraints.resolve(
                    numEmbeddings: trainingEmbeddings.count,
                    numSpeakers: config.clustering.numSpeakers,
                    minSpeakers: config.clustering.minSpeakers,
                    maxSpeakers: config.clustering.maxSpeakers
                )
                : nil

            vbxOutput = VBxClustering(config: config, pldaTransform: pldaTransform).refineWithConstraints(
                rhoFeatures: trainingRho,
                trainingEmbeddings: trainingEmbeddings,
                initialClusters: initialClusters,
                constraints: constraints
            )
        } else {
            vbxOutput = VBxOutput(
                gamma: [],
                pi: [],
                hardClusters: [initialClusters],
                centroids: [],
                numClusters: initialClusters.max().map { $0 + 1 } ?? 0,
                elbos: []
            )
        }

        try Task.checkCancellation()
        let (centroids, assignments) = clusterAssignments(
            vbxOutput: vbxOutput,
            trainingEmbeddings: trainingEmbeddings,
            embeddingFeatures: embeddingFeatures,
            initialClusters: initialClusters,
            chunkIndices: timedEmbeddings.map(\.chunkIndex)
        )

        let chunkAssignments = buildChunkAssignments(
            segmentation: segmentation,
            timedEmbeddings: timedEmbeddings,
            assignments: assignments,
            clusterCount: centroids.count
        )

        let clusteringTime = Date().timeIntervalSince(clusteringStart)
        if !assignments.isEmpty {
            let histogram = assignments.reduce(into: [:]) { partialResult, cluster in
                partialResult[cluster, default: 0] += 1
            }
            logger.debug(
                "Clustering completed in \(clusteringTime)s with \(centroids.count) centroids (assignment histogram: \(histogram))"
            )
        } else {
            logger.debug("Clustering completed in \(clusteringTime)s with no assignments")
        }

        // Zero-vote runs carry no clustering evidence, so reconstruction re-embeds their
        // exact audio span to pick a speaker. Extraction needs models + audio, which the
        // reconstruction helper doesn't own — hand it a closure instead.
        let spanEmbedder: ((Double, Double) -> [Float]?)?
        if config.zeroVoteReembed.enabled, !centroids.isEmpty {
            let extractor = OfflineEmbeddingExtractor(
                fbankModel: models.fbankModel,
                embeddingModel: models.embeddingModel,
                pldaTransform: pldaTransform,
                config: config
            )
            spanEmbedder = { startSeconds, endSeconds in
                try? extractor.embedSpan(
                    audioSource: audioSource,
                    startSeconds: startSeconds,
                    endSeconds: endSeconds
                )
            }
        } else {
            spanEmbedder = nil
        }

        let reconstruction = OfflineReconstruction(config: config)
        let segments = reconstruction.buildSegments(
            segmentation: segmentation,
            hardClusters: chunkAssignments,
            centroids: centroids,
            spanEmbedder: spanEmbedder
        )

        try Task.checkCancellation()
        return segments
    }

    /// pyannote's `min_active_ratio`: the share of a segmentation window a local
    /// speaker must occupy alone for their embedding to train the clusters.
    static let minimumCleanFrameRatio = 0.2

    /// Chooses the embeddings that train AHC and VBx, as pyannote's
    /// `BaseClustering.filter_embeddings` does: finite, and with the local speaker
    /// active alone in at least `minimumCleanFrameRatio` of the window's frames.
    /// Short or overlapped embeddings are still assigned to a cluster afterwards;
    /// they just don't shape the centroids.
    ///
    /// If fewer than two pass (a clip too short or overlapped for clean
    /// windows), falls back to every finite embedding (then every embedding),
    /// as before, rather than training on one embedding and forcing one speaker.
    static func selectTrainingEmbeddings(
        timedEmbeddings: [TimedEmbedding],
        segmentation: SegmentationOutput
    ) -> [Int] {
        var finite: [Int] = []
        var selected: [Int] = []
        finite.reserveCapacity(timedEmbeddings.count)
        selected.reserveCapacity(timedEmbeddings.count)

        for (index, embedding) in timedEmbeddings.enumerated() {
            guard embedding.embedding256.allSatisfy(\.isFinite) else { continue }
            finite.append(index)

            guard segmentation.speakerWeights.indices.contains(embedding.chunkIndex) else { continue }
            let frames = segmentation.speakerWeights[embedding.chunkIndex]
            guard !frames.isEmpty else { continue }
            var cleanFrames = 0
            for frame in frames where frame.indices.contains(embedding.speakerIndex) {
                // Segmentation weights are binary here (1 for each winning speaker).
                guard frame[embedding.speakerIndex] > 0.5 else { continue }
                if frame.lazy.filter({ $0 > 0.5 }).count == 1 { cleanFrames += 1 }
            }
            if Double(cleanFrames) >= minimumCleanFrameRatio * Double(frames.count) {
                selected.append(index)
            }
        }

        if selected.count >= 2 { return selected }
        if !finite.isEmpty { return finite }
        return Array(timedEmbeddings.indices)
    }

    /// Turns a VBx output into per-embedding cluster assignments.
    ///
    /// Split out of `cluster(_:)` so the centroid census and the assignment rule
    /// can be exercised together without CoreML models: given a `VBxOutput`, the
    /// rest of this stage is pure arithmetic. The speaker count a caller finally
    /// observes is `Set(assignments).count`, which is what speaker count
    /// constraints have to hold for.
    func clusterAssignments(
        vbxOutput: VBxOutput,
        trainingEmbeddings: [[Double]],
        embeddingFeatures: [[Double]],
        initialClusters: [Int],
        chunkIndices: [Int]
    ) -> (centroids: [[Double]], assignments: [Int]) {
        let centroidComputation = computeCentroids(
            trainingEmbeddings: trainingEmbeddings,
            vbxOutput: vbxOutput,
            initialClusters: initialClusters
        )
        var centroids = centroidComputation.centroids
        if centroids.isEmpty {
            centroids = computeFallbackCentroids(from: embeddingFeatures)
        }
        // pyannote parity: constrain co-chunk speakers to distinct clusters, but
        // not when the count was forced via K-Means — the constraint can then
        // artificially inflate the number of speakers.
        let useConstrainedAssignment =
            config.clustering.constrainedAssignment
            && !vbxOutput.wasAdjusted
            && centroids.count > 1
        let assignments: [Int]
        if useConstrainedAssignment {
            assignments = ConstrainedClusterAssignment.assign(
                scores: centroidScores(
                    embeddingFeatures: embeddingFeatures,
                    centroids: centroids
                ),
                chunkIndices: chunkIndices
            )
        } else {
            assignments = assignEmbeddings(
                embeddingFeatures: embeddingFeatures,
                centroids: centroids
            )
        }
        return (centroids, assignments)
    }

    private func computeCentroids(
        trainingEmbeddings: [[Double]],
        vbxOutput: VBxOutput,
        initialClusters: [Int]
    ) -> (centroids: [[Double]], mapping: [Int: Int]) {
        guard let dimension = trainingEmbeddings.first?.count else {
            return ([], [:])
        }

        // When K-Means was applied due to speaker count constraints,
        // use the K-Means centroids directly instead of computing from gamma/pi
        if vbxOutput.wasAdjusted, !vbxOutput.centroids.isEmpty {
            let mapping = Dictionary(
                uniqueKeysWithValues: (0..<vbxOutput.centroids.count).map { ($0, $0) }
            )
            return (vbxOutput.centroids, mapping)
        }

        let epsilon = 1e-7
        let gamma = vbxOutput.gamma
        let pi = vbxOutput.pi

        if !gamma.isEmpty, !pi.isEmpty {
            let activeSpeakers = pi.enumerated().filter { $0.element > epsilon }
            if !activeSpeakers.isEmpty {
                var centroids: [[Double]] = []
                centroids.reserveCapacity(activeSpeakers.count)
                var mapping: [Int: Int] = [:]

                for (index, speaker) in activeSpeakers.enumerated() {
                    let speakerIdx = speaker.offset
                    mapping[speakerIdx] = index
                    var numerator = [Double](repeating: 0, count: dimension)
                    var denominator = 0.0
                    let frameLimit = min(gamma.count, trainingEmbeddings.count)

                    for frameIdx in 0..<frameLimit {
                        let weight = gamma[frameIdx][speakerIdx]
                        guard weight > 0 else { continue }
                        denominator += weight
                        let embedding = trainingEmbeddings[frameIdx]
                        precondition(
                            embedding.count == dimension,
                            "Jagged training embeddings are not supported"
                        )
                        embedding.withUnsafeBufferPointer { sourcePointer in
                            numerator.withUnsafeMutableBufferPointer { destinationPointer in
                                guard
                                    let sourceBase = sourcePointer.baseAddress,
                                    let destinationBase = destinationPointer.baseAddress
                                else { return }
                                cblas_daxpy(
                                    Int32(dimension),
                                    weight,
                                    sourceBase,
                                    1,
                                    destinationBase,
                                    1
                                )
                            }
                        }
                    }

                    if denominator > 0 {
                        centroids.append(numerator.map { $0 / denominator })
                    } else {
                        centroids.append([Double](repeating: 0, count: dimension))
                    }
                }

                return (centroids, mapping)
            }
        }

        return computeCentroidsFromClusters(
            embeddings: trainingEmbeddings,
            clusters: initialClusters
        )
    }

    private func computeCentroidsFromClusters(
        embeddings: [[Double]],
        clusters: [Int]
    ) -> (centroids: [[Double]], mapping: [Int: Int]) {
        guard !embeddings.isEmpty, embeddings.count == clusters.count else {
            return ([], [:])
        }

        var grouped: [Int: (sum: [Double], count: Int)] = [:]
        for (embedding, cluster) in zip(embeddings, clusters) {
            if grouped[cluster] == nil {
                grouped[cluster] = (sum: [Double](repeating: 0, count: embedding.count), count: 0)
            }
            precondition(
                embedding.count == grouped[cluster]!.sum.count,
                "Jagged training embeddings are not supported"
            )
            var entry = grouped[cluster]!
            embedding.withUnsafeBufferPointer { sourcePointer in
                entry.sum.withUnsafeMutableBufferPointer { destinationPointer in
                    guard
                        let sourceBase = sourcePointer.baseAddress,
                        let destinationBase = destinationPointer.baseAddress
                    else { return }
                    cblas_daxpy(
                        Int32(embedding.count),
                        1.0,
                        sourceBase,
                        1,
                        destinationBase,
                        1
                    )
                }
            }
            entry.count += 1
            grouped[cluster] = entry
        }

        let sortedKeys = grouped.keys.sorted()
        var centroids: [[Double]] = []
        var mapping: [Int: Int] = [:]

        for (newIndex, key) in sortedKeys.enumerated() {
            mapping[key] = newIndex
            let entry = grouped[key]!
            if entry.count > 0 {
                centroids.append(entry.sum.map { $0 / Double(entry.count) })
            } else {
                centroids.append(entry.sum)
            }
        }

        return (centroids, mapping)
    }

    private func computeFallbackCentroids(from embeddings: [[Double]]) -> [[Double]] {
        guard let first = embeddings.first else { return [] }
        var accumulator = [Double](repeating: 0, count: first.count)
        for vector in embeddings {
            precondition(
                vector.count == first.count,
                "Jagged training embeddings are not supported"
            )
            vector.withUnsafeBufferPointer { sourcePointer in
                accumulator.withUnsafeMutableBufferPointer { destinationPointer in
                    guard
                        let sourceBase = sourcePointer.baseAddress,
                        let destinationBase = destinationPointer.baseAddress
                    else { return }
                    cblas_daxpy(
                        Int32(first.count),
                        1.0,
                        sourceBase,
                        1,
                        destinationBase,
                        1
                    )
                }
            }
        }
        var scale = 1.0 / Double(embeddings.count)
        accumulator.withUnsafeMutableBufferPointer { pointer in
            guard let baseAddress = pointer.baseAddress else { return }
            vDSP_vsmulD(
                baseAddress,
                1,
                &scale,
                baseAddress,
                1,
                vDSP_Length(first.count)
            )
        }
        return [accumulator]
    }

    /// Cosine similarity of every embedding against every centroid.
    private func centroidScores(
        embeddingFeatures: [[Double]],
        centroids: [[Double]]
    ) -> [[Double]] {
        let normalizedCentroids = centroids.map(normalize)
        return embeddingFeatures.map { embedding in
            let normalizedEmbedding = normalize(embedding)
            return normalizedCentroids.map { dot(normalizedEmbedding, $0) }
        }
    }

    private func assignEmbeddings(
        embeddingFeatures: [[Double]],
        centroids: [[Double]]
    ) -> [Int] {
        guard !embeddingFeatures.isEmpty else { return [] }
        guard !centroids.isEmpty else {
            return Array(repeating: 0, count: embeddingFeatures.count)
        }

        let scores = centroidScores(
            embeddingFeatures: embeddingFeatures,
            centroids: centroids
        )
        return scores.map { row in
            var bestIndex = 0
            var bestScore = -Double.infinity
            for (index, score) in row.enumerated() where score > bestScore {
                bestScore = score
                bestIndex = index
            }
            return bestIndex
        }
    }

    private func normalize(_ vector: [Double]) -> [Double] {
        guard !vector.isEmpty else { return vector }
        var sumSquares = 0.0
        vector.withUnsafeBufferPointer { pointer in
            guard let baseAddress = pointer.baseAddress else { return }
            vDSP_dotprD(
                baseAddress,
                1,
                baseAddress,
                1,
                &sumSquares,
                vDSP_Length(vector.count)
            )
        }
        if sumSquares <= 0 {
            return vector
        }
        var scale = 1.0 / sqrt(sumSquares)
        var normalized = [Double](repeating: 0, count: vector.count)
        vector.withUnsafeBufferPointer { sourcePointer in
            normalized.withUnsafeMutableBufferPointer { destinationPointer in
                guard
                    let sourceBase = sourcePointer.baseAddress,
                    let destinationBase = destinationPointer.baseAddress
                else { return }
                vDSP_vsmulD(
                    sourceBase,
                    1,
                    &scale,
                    destinationBase,
                    1,
                    vDSP_Length(vector.count)
                )
            }
        }
        return normalized
    }

    private func dot(_ lhs: [Double], _ rhs: [Double]) -> Double {
        guard lhs.count == rhs.count else { return 0 }
        if lhs.isEmpty { return 0 }
        var result = 0.0
        lhs.withUnsafeBufferPointer { lhsPointer in
            rhs.withUnsafeBufferPointer { rhsPointer in
                guard
                    let lhsBase = lhsPointer.baseAddress,
                    let rhsBase = rhsPointer.baseAddress
                else { return }
                vDSP_dotprD(
                    lhsBase,
                    1,
                    rhsBase,
                    1,
                    &result,
                    vDSP_Length(lhs.count)
                )
            }
        }
        return result
    }

    private func buildChunkAssignments(
        segmentation: SegmentationOutput,
        timedEmbeddings: [TimedEmbedding],
        assignments: [Int],
        clusterCount: Int
    ) -> [[Int]] {
        var matrix = Array(
            repeating: Array(repeating: -2, count: segmentation.numSpeakers),
            count: segmentation.numChunks
        )

        for (embedding, cluster) in zip(timedEmbeddings, assignments) {
            guard
                embedding.chunkIndex >= 0,
                embedding.chunkIndex < matrix.count,
                embedding.speakerIndex >= 0,
                embedding.speakerIndex < matrix[embedding.chunkIndex].count,
                cluster >= 0,
                cluster < clusterCount
            else {
                continue
            }
            matrix[embedding.chunkIndex][embedding.speakerIndex] = cluster
        }

        return matrix
    }
}
