// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

import Foundation

/// Supported Nemotron 3 Diarization Core ML presets (monolithic FP16 and split-graph W8A8 ANE).
public enum Nemotron3Preset: String, CaseIterable, Equatable, Sendable {
    /// 30.4 s input window, highest-throughput GPU batch preset (`monolithic/v2`).
    case offline
    /// 10.56 s input window, monolithic FP16 ANE preset (`monolithic/v2`).
    case fast128
    /// 2.88 s input window, low-latency monolithic FP16 ANE preset (`monolithic/v2`).
    case fast32
    /// 1.04 s input window, ultra-low-latency monolithic FP16 ANE preset (`monolithic/v2`).
    case fast
    /// 1.04 s input window with large 264-frame FIFO for higher accuracy at ultra-low latency (`monolithic/v2`).
    case low
    /// 10.56 s input window, 95 MB W8A8 split-graph ANE preset (`split`).
    case c128SplitW8A8
    /// 2.88 s input window, 95 MB W8A8 split-graph ANE preset (`split`).
    case fast32SplitW8A8

    /// Recommended Core ML compute unit for this preset (`.gpu` for `.offline`, `.neuralEngine` for all others).
    public var recommendedComputeUnits: ComputeUnits {
        switch self {
        case .offline: .gpu
        case .fast128, .fast32, .fast, .low, .c128SplitW8A8, .fast32SplitW8A8: .neuralEngine
        }
    }

    /// True when the preset runs FeatureStacking + state packing on host CPU (`cblas_sgemm`) and
    /// executes the pure W8A8 transformer + head on the Neural Engine.
    public var isSplitGraph: Bool {
        switch self {
        case .c128SplitW8A8, .fast32SplitW8A8: true
        case .offline, .fast128, .fast32, .fast, .low: false
        }
    }

    /// Input-buffer latency in seconds `(chunkLen + chunkRightContext) * 0.08`.
    public var latencySeconds: Double {
        let cfg = config
        return Double(cfg.chunkLen + cfg.chunkRightContext) * 0.08
    }

    /// Relative `.mlmodelc` path inside the repository/release directory.
    public var relativeModelPath: String {
        config.modelRelativePath
    }

    var config: Nemotron3Config {
        switch self {
        case .offline: .offline
        case .fast128: .fast128
        case .fast32: .fast32
        case .fast: .fast
        case .low: .low
        case .c128SplitW8A8: .c128SplitW8A8
        case .fast32SplitW8A8: .fast32SplitW8A8
        }
    }
}

/// Configuration for Nemotron 3 Diarization inference (8-speaker streaming Sortformer).
struct Nemotron3Config: Sendable {
    let numSpeakers: Int = 8
    let preEncoderDims: Int = 512
    let subsamplingFactor: Int = 8
    let melFeatures: Int = 128
    let sampleRate: Int = 16_000
    let upsampleFactor: Int = 8

    var chunkLen: Int
    var chunkLeftContext: Int
    var chunkRightContext: Int
    var fifoLen: Int
    var spkcacheLen: Int
    var spkcacheUpdatePeriod: Int
    var splitGraph: Bool

    var silenceThreshold: Float = 0.2
    var predScoreThreshold: Float = 0.25
    var scoresBoostLatest: Float = 0.05
    var strongBoostRate: Float = 0.75
    var weakBoostRate: Float = 1.5
    var minPosScoresRate: Float = 0.5
    var spkcacheSilFramesPerSpk: Int = 1
    let maxIndex: Int = 99_999

    var modelFileName: String
    var modelRelativePath: String

    var chunkMelFrames: Int { (chunkLeftContext + chunkLen + chunkRightContext) * subsamplingFactor }
    var chunkEncFrames: Int { chunkLeftContext + chunkLen + chunkRightContext }
    var packedFrames: Int { spkcacheLen + fifoLen + chunkEncFrames }
    var outputFrameSeconds: Float { 0.01 }

    /// 30.4 s input-buffer latency, offline-style quality; highest-throughput GPU batch profile.
    static let offline = Nemotron3Config(
        chunkLen: 340,
        chunkRightContext: 40,
        fifoLen: 40,
        spkcacheUpdatePeriod: 300,
        splitGraph: false,
        modelFileName: "Nemotron3Diarizer_offline.mlmodelc",
        modelRelativePath: "monolithic/v2/Nemotron3Diarizer_offline.mlmodelc"
    )

    /// 10.56 s input-buffer latency, monolithic FP16 ANE profile.
    static let fast128 = Nemotron3Config(
        chunkLen: 128,
        chunkRightContext: 4,
        fifoLen: 40,
        spkcacheUpdatePeriod: 40,
        splitGraph: false,
        modelFileName: "Nemotron3Diarizer_fast128.mlmodelc",
        modelRelativePath: "monolithic/v2/Nemotron3Diarizer_fast128.mlmodelc"
    )

    /// 2.88 s input-buffer latency, monolithic FP16 ANE profile.
    static let fast32 = Nemotron3Config(
        chunkLen: 32,
        chunkRightContext: 4,
        fifoLen: 40,
        spkcacheUpdatePeriod: 40,
        splitGraph: false,
        modelFileName: "Nemotron3Diarizer_fast32.mlmodelc",
        modelRelativePath: "monolithic/v2/Nemotron3Diarizer_fast32.mlmodelc"
    )

    /// 1.04 s input-buffer latency, monolithic FP16 ANE profile.
    static let fast = Nemotron3Config(
        chunkLen: 9,
        chunkRightContext: 4,
        fifoLen: 40,
        spkcacheUpdatePeriod: 40,
        splitGraph: false,
        modelFileName: "Nemotron3Diarizer_fast.mlmodelc",
        modelRelativePath: "monolithic/v2/Nemotron3Diarizer_fast.mlmodelc"
    )

    /// 1.04 s input-buffer latency with 264-frame FIFO, monolithic FP16 ANE profile.
    static let low = Nemotron3Config(
        chunkLen: 9,
        chunkRightContext: 4,
        fifoLen: 264,
        spkcacheUpdatePeriod: 222,
        splitGraph: false,
        modelFileName: "Nemotron3Diarizer_low.mlmodelc",
        modelRelativePath: "monolithic/v2/Nemotron3Diarizer_low.mlmodelc"
    )

    /// 10.56 s input-buffer latency, 95 MB W8A8 split-graph ANE profile.
    static let c128SplitW8A8 = Nemotron3Config(
        chunkLen: 128,
        chunkRightContext: 4,
        fifoLen: 40,
        spkcacheUpdatePeriod: 40,
        splitGraph: true,
        modelFileName: "Nemotron3Diarizer_c128_split_w8a8.mlmodelc",
        modelRelativePath: "split/Nemotron3Diarizer_c128_split_w8a8.mlmodelc"
    )

    /// 2.88 s input-buffer latency, 95 MB W8A8 split-graph ANE profile.
    static let fast32SplitW8A8 = Nemotron3Config(
        chunkLen: 32,
        chunkRightContext: 4,
        fifoLen: 40,
        spkcacheUpdatePeriod: 40,
        splitGraph: true,
        modelFileName: "Nemotron3Diarizer_s32_split_w8a8.mlmodelc",
        modelRelativePath: "split/Nemotron3Diarizer_s32_split_w8a8.mlmodelc"
    )

    init(
        chunkLen: Int,
        chunkLeftContext: Int = 0,
        chunkRightContext: Int,
        fifoLen: Int,
        spkcacheLen: Int = 264,
        spkcacheUpdatePeriod: Int,
        splitGraph: Bool = false,
        modelFileName: String,
        modelRelativePath: String? = nil
    ) {
        self.chunkLen = chunkLen
        self.chunkLeftContext = chunkLeftContext
        self.chunkRightContext = chunkRightContext
        self.fifoLen = fifoLen
        self.spkcacheLen = spkcacheLen
        self.spkcacheUpdatePeriod = spkcacheUpdatePeriod
        self.splitGraph = splitGraph
        self.modelFileName = modelFileName
        self.modelRelativePath = modelRelativePath ?? modelFileName
    }
}

struct Nemotron3StreamingState: Sendable {
    var spkcache: [Float]
    var spkcacheLength: Int
    var spkcachePreds: [Float]
    var spkcacheCompressed: Bool

    var fifo: [Float]
    var fifoLength: Int
    var fifoPreds: [Float]

    init(config: Nemotron3Config) {
        let d = config.preEncoderDims
        let s = config.numSpeakers
        self.spkcache = [Float](repeating: 0, count: config.spkcacheLen * d)
        self.spkcachePreds = [Float](repeating: 0, count: config.spkcacheLen * s)
        self.spkcacheLength = 0
        self.spkcacheCompressed = false
        self.fifo = [Float](repeating: 0, count: config.fifoLen * d)
        self.fifoPreds = [Float](repeating: 0, count: config.fifoLen * s)
        self.fifoLength = 0
    }
}

struct Nemotron3ChunkResult: Sendable {
    let probabilities: [Float]
    let frameCount: Int
    let numSpeakers: Int
}

struct Nemotron3Segment: Equatable, Sendable {
    let speakerIndex: Int
    let startSeconds: Float
    let endSeconds: Float
}
