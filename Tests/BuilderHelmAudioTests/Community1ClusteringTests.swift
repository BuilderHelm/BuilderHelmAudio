// Adapted from FluidAudio (#1224, #1251, #1252, #1286). Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio
// See FluidAudio-LICENSE.txt for license terms.

import Testing
@testable import BuilderHelmAudio

/// Centroid linkage is not monotonic. A and B merge at 0.80; their centroid is then only 0.71
/// from C. With the cut at 0.75 the root is below the threshold while the A-B merge under it is
/// above, so no two points may share a cluster, as in SciPy's fcluster(criterion="distance").
@Test func ahcKeepsAboveThresholdMergeSplitUnderInvertedParent() {
    let embeddings: [[Double]] = [
        [0.4619, 0.0, 0.8869],
        [-0.23095, 0.40002, 0.8869],
        [-0.24, -0.41569, 0.8773],
    ]
    let labels = AHCClustering().cluster(embeddingFeatures: embeddings, threshold: 0.75)
    #expect(labels.count == 3)
    #expect(Set(labels).count == 3)
}

/// X = [[2, -0.1], [1.5, 0.2], [-1, 2], [-1.5, 1.2]], Phi = [4, 0.25]. `PldaRho.mlmodelc` returns
/// X * sqrt(Phi), so VBx must not scale again. Expected values are pyannote's `VBx(X, Phi, ...)`.
@Test func vbxAppliesPldaScaleExactlyOnce() throws {
    let result = try VBxClustering.runVBx(
        scaledRho: [4, -0.05, 3, 0.1, -2, 1, -3, 0.6],
        frameCount: 4,
        dimension: 2,
        phi: [4, 0.25],
        initialGamma: [1, 0, 1, 0, 0, 1, 0, 1],
        speakerCount: 2,
        maxIterations: 20,
        epsilon: 1e-4,
        Fa: 0.07,
        Fb: 0.8,
        initSmoothing: 7
    )
    let expectedGamma = [
        0.5027336043, 0.4972663957, 0.5027260691, 0.4972739309,
        0.5026900978, 0.4973099022, 0.5026763106, 0.4973236894,
    ]
    #expect(result.gamma.count == expectedGamma.count)
    #expect(zip(result.gamma, expectedGamma).allSatisfy { abs($0 - $1) < 1e-6 })
    #expect(abs(result.pi[0] - 0.5027065204) < 1e-6)
    #expect(result.elbos.count == 4)
    #expect(abs(try #require(result.elbos.last) - -1.4904150047) < 1e-6)
}

@Test func offlineDiarizerDefaultsToCorrectedWarmStartFa() {
    let config = OfflineDiarizerConfiguration.default.makeInternalConfig(useDiskBacked: false)
    #expect(config.clustering.warmStartFa == 0.1)
    #expect(config.clustering.warmStartFb == 0.8)
}

/// pyannote `filter_embeddings(min_active_ratio=0.2)`: an embedding trains the clusters only if its
/// local speaker is active alone in at least 20% of the window's frames.
struct TrainingEmbeddingSelectionTests {
    /// 589 frames: speaker 0 alone for 118 (20.03%), speaker 1 alone for 117 (19.86%), both for 354.
    private let segmentation = SegmentationOutput(
        logProbs: [],
        speakerWeights: [
            Array(repeating: [1, 0, 0], count: 118)
                + Array(repeating: [0, 1, 0], count: 117)
                + Array(repeating: [1, 1, 0], count: 354)
        ],
        numChunks: 1, numFrames: 589, numSpeakers: 3, chunkOffsets: [0], frameDuration: 10.0 / 589
    )

    private func select(_ embeddings: [(speaker: Int, value: Float)]) -> [Int] {
        Community1Pipeline.selectTrainingEmbeddings(
            timedEmbeddings: embeddings.map {
                TimedEmbedding(
                    chunkIndex: 0, speakerIndex: $0.speaker, startFrame: 0, endFrame: 588,
                    frameWeights: Array(repeating: 1, count: 589), startTime: 0, endTime: 10,
                    embedding256: Array(repeating: $0.value, count: 256),
                    rho128: Array(repeating: 1, count: 128)
                )
            },
            segmentation: segmentation
        )
    }

    @Test func onlySpeakersAloneForAFifthOfTheWindowTrain() {
        #expect(select([(0, 1), (1, 1), (2, 1), (0, 1)]) == [0, 3])
    }

    @Test func nonFiniteEmbeddingsNeverTrain() {
        #expect(select([(0, .nan), (0, 1), (0, 1)]) == [1, 2])
    }

    @Test func fallsBackToFiniteEmbeddingsWhenFewerThanTwoQualify() {
        #expect(select([(1, 1), (2, .nan), (2, 1)]) == [0, 2])
        #expect(select([(0, 1), (1, 1)]) == [0, 1])
    }
}
