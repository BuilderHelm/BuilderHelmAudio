// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

import Accelerate
import Foundation

/// Streaming 8-speaker diarizer backed by NVIDIA Nemotron 3 Diarization.
final class Nemotron3Diarizer {
    let config: Nemotron3Config
    private let models: Nemotron3Models
    private let updater: Nemotron3StateUpdater
    private var state: Nemotron3StreamingState
    private var frontend: Nemotron3StreamingFrontend
    private var streamFinished = false
    private(set) var streamedFrameCount = 0

    init(config: Nemotron3Config, models: Nemotron3Models) {
        self.config = config
        self.models = models
        self.updater = Nemotron3StateUpdater(config: config, silenceEmbedding: models.silenceEmbedding)
        self.state = Nemotron3StreamingState(config: config)
        self.frontend = Nemotron3StreamingFrontend(config: config)
    }

    func reset() {
        state = Nemotron3StreamingState(config: config)
        frontend.reset()
        streamFinished = false
        streamedFrameCount = 0
    }

    func appendAudio(_ samples: [Float]) {
        precondition(!streamFinished, "appendAudio after finishStream; call reset() first")
        frontend.append(samples)
    }

    func processBufferedAudio() throws -> [Nemotron3ChunkResult] {
        try runChunks(final: false)
    }

    func finishStream() throws -> [Nemotron3ChunkResult] {
        guard !streamFinished else { return [] }
        streamFinished = true
        return try runChunks(final: true)
    }

    private func runChunks(final: Bool) throws -> [Nemotron3ChunkResult] {
        var results: [Nemotron3ChunkResult] = []
        while let chunk = frontend.nextChunk(final: final) {
            try Task.checkCancellation()
            var result = try autoreleasepool {
                try step(
                    chunkFeatures: chunk.features,
                    chunkMelLength: chunk.length,
                    leftOffsetMel: chunk.leftOffset,
                    rightOffsetMel: chunk.rightOffset
                )
            }
            let remaining = frontend.melFramesComputed - streamedFrameCount
            if final, result.frameCount > remaining {
                let keep = max(remaining, 0)
                result = Nemotron3ChunkResult(
                    probabilities: Array(result.probabilities[0..<(keep * config.numSpeakers)]),
                    frameCount: keep,
                    numSpeakers: config.numSpeakers
                )
            }
            streamedFrameCount += result.frameCount
            results.append(result)
        }
        return results
    }

    func step(
        chunkFeatures: [Float],
        chunkMelLength: Int,
        leftOffsetMel: Int,
        rightOffsetMel: Int
    ) throws -> Nemotron3ChunkResult {
        let out = try models.run(chunk: chunkFeatures, chunkLength: chunkMelLength, state: state)
        let sub = config.subsamplingFactor
        let lcEnc = (leftOffsetMel + sub / 2) / sub
        let rcEnc = (rightOffsetMel + sub - 1) / sub
        return try updater.update(
            state: &state,
            chunkEmbeddings: out.chunkEmbeddings,
            chunkEncLength: out.chunkLength,
            predictions: out.predictions,
            highResPredictions: out.highResPredictions,
            lc: lcEnc,
            rc: rcEnc
        )
    }

    static func segments(
        probabilities: [Float],
        frameCount: Int,
        numSpeakers: Int = 8,
        threshold: Float = 0.5,
        frameSeconds: Float = 0.01,
        minDurationSeconds: Float = 0.2
    ) -> [Nemotron3Segment] {
        var accumulator = Nemotron3SegmentAccumulator(
            numSpeakers: numSpeakers,
            threshold: threshold,
            frameSeconds: frameSeconds,
            minDurationSeconds: minDurationSeconds
        )
        accumulator.append(probabilities: probabilities, frameCount: frameCount)
        return accumulator.finish()
    }
}

/// Streaming segment extractor that matches `Nemotron3Diarizer.segments` without retaining
/// per-frame probabilities across an entire recording.
struct Nemotron3SegmentAccumulator {
    let numSpeakers: Int
    let threshold: Float
    let frameSeconds: Float
    let minDurationSeconds: Float

    private var activeStart: [Int?]
    private var frameIndex = 0
    private var segments: [Nemotron3Segment] = []

    init(
        numSpeakers: Int = 8,
        threshold: Float = 0.5,
        frameSeconds: Float = 0.01,
        minDurationSeconds: Float = 0.2
    ) {
        self.numSpeakers = numSpeakers
        self.threshold = threshold
        self.frameSeconds = frameSeconds
        self.minDurationSeconds = minDurationSeconds
        self.activeStart = [Int?](repeating: nil, count: numSpeakers)
    }

    mutating func append(probabilities: [Float], frameCount: Int) {
        for localFrame in 0..<frameCount {
            let base = localFrame * numSpeakers
            for spk in 0..<numSpeakers {
                let active = probabilities[base + spk] > threshold
                if active, activeStart[spk] == nil {
                    activeStart[spk] = frameIndex
                } else if !active, let s0 = activeStart[spk] {
                    let dur = Float(frameIndex - s0) * frameSeconds
                    if dur >= minDurationSeconds {
                        segments.append(
                            Nemotron3Segment(
                                speakerIndex: spk,
                                startSeconds: Float(s0) * frameSeconds,
                                endSeconds: Float(frameIndex) * frameSeconds
                            )
                        )
                    }
                    activeStart[spk] = nil
                }
            }
            frameIndex += 1
        }
    }

    /// Non-mutating snapshot of all completed turns plus any currently active turns that have
    /// already met `minDurationSeconds`. Used by live streaming sessions.
    func snapshot() -> [Nemotron3Segment] {
        var result = segments
        for spk in 0..<numSpeakers {
            if let s0 = activeStart[spk] {
                let dur = Float(frameIndex - s0) * frameSeconds
                if dur >= minDurationSeconds {
                    result.append(
                        Nemotron3Segment(
                            speakerIndex: spk,
                            startSeconds: Float(s0) * frameSeconds,
                            endSeconds: Float(frameIndex) * frameSeconds
                        )
                    )
                }
            }
        }
        return result.sorted {
            ($0.startSeconds, $0.endSeconds, $0.speakerIndex) < ($1.startSeconds, $1.endSeconds, $1.speakerIndex)
        }
    }

    mutating func finish() -> [Nemotron3Segment] {
        for spk in 0..<numSpeakers {
            if let s0 = activeStart[spk] {
                let dur = Float(frameIndex - s0) * frameSeconds
                if dur >= minDurationSeconds {
                    segments.append(
                        Nemotron3Segment(
                            speakerIndex: spk,
                            startSeconds: Float(s0) * frameSeconds,
                            endSeconds: Float(frameIndex) * frameSeconds
                        )
                    )
                }
                activeStart[spk] = nil
            }
        }
        return segments.sorted {
            ($0.startSeconds, $0.endSeconds, $0.speakerIndex) < ($1.startSeconds, $1.endSeconds, $1.speakerIndex)
        }
    }
}

/// Audio-in frontend for Nemotron 3 streaming: incremental mel extraction frame-exact
/// with center-padded batch extraction, plus the fixed chunk cadence of `Nemotron3Config`.
struct Nemotron3StreamingFrontend {
    private let config: Nemotron3Config
    private let mel = AudioMelSpectrogram(preemph: 0)
    private let preemph = AudioMelSpectrogram.defaultPreemph

    private var audio: [Float] = []
    private var audioStart = 0
    private var samplesReceived = 0

    private var melCache: [Float] = []
    private var melCacheStart = 0
    private(set) var melFramesComputed = 0
    private var nextCoreMel = 0

    init(config: Nemotron3Config) {
        self.config = config
    }

    mutating func reset() {
        audio.removeAll(keepingCapacity: true)
        audioStart = 0
        samplesReceived = 0
        melCache.removeAll(keepingCapacity: true)
        melCacheStart = 0
        melFramesComputed = 0
        nextCoreMel = 0
    }

    mutating func append(_ samples: [Float]) {
        audio.append(contentsOf: samples)
        samplesReceived += samples.count
    }

    mutating func nextChunk(final: Bool) -> (features: [Float], length: Int, leftOffset: Int, rightOffset: Int)? {
        computeMel(final: final)
        let sub = config.subsamplingFactor
        let lcMel = config.chunkLeftContext * sub
        let rcMel = config.chunkRightContext * sub
        let coreMel = config.chunkLen * sub
        let total = melFramesComputed
        let coreStart = nextCoreMel
        if final {
            guard coreStart < total else { return nil }
        } else {
            guard coreStart + coreMel + rcMel <= total else { return nil }
        }
        let leftOffset = min(lcMel, coreStart)
        let endFeat = min(coreStart + coreMel, total)
        let rightOffset = min(rcMel, total - endFeat)
        let frames = endFeat + rightOffset - (coreStart - leftOffset)

        let lo = (coreStart - leftOffset - melCacheStart) * config.melFeatures
        var features = Array(melCache[lo..<(lo + frames * config.melFeatures)])
        let capacity = config.chunkMelFrames * config.melFeatures
        if features.count < capacity {
            features.append(contentsOf: repeatElement(0, count: capacity - features.count))
        }

        nextCoreMel = endFeat
        let drop = nextCoreMel - lcMel - melCacheStart
        if drop > 0 {
            melCache.removeFirst(drop * config.melFeatures)
            melCacheStart += drop
        }
        return (features, frames, leftOffset, rightOffset)
    }

    private mutating func computeMel(final: Bool) {
        let hop = mel.hopLength
        let half = mel.nFFT / 2
        let received = samplesReceived
        let target: Int
        if final {
            target = received > 0 ? 1 + (received + 2 * half - mel.winLength) / hop : 0
        } else {
            target = received >= half ? (received - half) / hop + 1 : 0
        }
        let done = melFramesComputed
        guard target > done else { return }

        let sliceStart = done * hop - half
        let sliceEnd = (target - 1) * hop + half
        var slice = [Float](repeating: 0, count: sliceEnd - sliceStart)
        let copyStart = max(sliceStart, 0)
        let copyEnd = min(sliceEnd, received)
        if copyEnd > copyStart {
            let count = copyEnd - copyStart
            let src = copyStart - audioStart
            slice.withUnsafeMutableBufferPointer { dst in
                audio.withUnsafeBufferPointer { buf in
                    let out = dst.baseAddress!.advanced(by: copyStart - sliceStart)
                    let input = buf.baseAddress!.advanced(by: src)
                    var negPreemph = -preemph
                    if src > 0 {
                        vDSP_vsma(input - 1, 1, &negPreemph, input, 1, out, 1, vDSP_Length(count))
                    } else {
                        out[0] = input[0]
                        if count > 1 {
                            vDSP_vsma(input, 1, &negPreemph, input + 1, 1, out + 1, 1, vDSP_Length(count - 1))
                        }
                    }
                }
            }
        }

        let (frames, _, _) = mel.computeFlatTransposed(
            audio: slice,
            paddingMode: .prePadded,
            expectedFrameCount: target - done
        )
        melCache.append(contentsOf: frames[0..<((target - done) * config.melFeatures)])
        melFramesComputed = target

        let keepFrom = min(max(0, target * hop - half - 1), received)
        if keepFrom > audioStart {
            audio.removeFirst(keepFrom - audioStart)
            audioStart = keepFrom
        }
    }
}
