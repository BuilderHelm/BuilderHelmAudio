// Adapted from FluidAudio v0.18.6, VadManager+SpeechSegmentation.swift.
// Source: https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// Licensed under Apache-2.0. See FluidAudio-LICENSE.txt.

/// Configurable Silero VAD segmentation parameters.
public struct SpeechSegmentationConfig: Equatable, Sendable {
    public var threshold: Float
    public var negativeThreshold: Float?
    public var negativeThresholdOffset: Float
    public var silenceThresholdForSplit: Float
    public var minSpeechDurationSeconds: Double
    public var minSilenceDurationSeconds: Double
    public var speechPaddingSeconds: Double
    public var maxSpeechDurationSeconds: Double
    public var minSilenceAtMaxSpeechSeconds: Double

    public static let `default` = SpeechSegmentationConfig()

    public init(
        threshold: Float = 0.85,
        negativeThreshold: Float? = nil,
        negativeThresholdOffset: Float = 0.15,
        silenceThresholdForSplit: Float = 0.30,
        minSpeechDurationSeconds: Double = 0.15,
        minSilenceDurationSeconds: Double = 0.75,
        speechPaddingSeconds: Double = 0.10,
        maxSpeechDurationSeconds: Double = 14.0,
        minSilenceAtMaxSpeechSeconds: Double = 0.098
    ) {
        self.threshold = threshold
        self.negativeThreshold = negativeThreshold
        self.negativeThresholdOffset = negativeThresholdOffset
        self.silenceThresholdForSplit = silenceThresholdForSplit
        self.minSpeechDurationSeconds = minSpeechDurationSeconds
        self.minSilenceDurationSeconds = minSilenceDurationSeconds
        self.speechPaddingSeconds = speechPaddingSeconds
        self.maxSpeechDurationSeconds = maxSpeechDurationSeconds
        self.minSilenceAtMaxSpeechSeconds = minSilenceAtMaxSpeechSeconds
    }

    public var effectiveNegativeThreshold: Float {
        if let negativeThreshold {
            return negativeThreshold
        }
        return max(0.0, threshold - negativeThresholdOffset)
    }

    public var effectiveEntryThreshold: Float {
        if let negativeThreshold {
            return min(1.0, negativeThreshold + negativeThresholdOffset)
        }
        return threshold
    }
}

/// Converts block probabilities to padded speech ranges using the reference hysteresis and split rules.
enum SpeechSegmentation {
    static func ranges(
        probabilities: [Float],
        sampleCount: Int,
        config: SpeechSegmentationConfig = .default
    ) -> [SpeechRange] {
        struct CandidateSilence {
            let start: Int
            let duration: Int
            let minProbability: Float
        }

        guard !probabilities.isEmpty, sampleCount > 0 else { return [] }

        let sampleRate = Double(SpeechDetector.sampleRate)
        let hopSizeSamples = SileroVadModel.chunkSize
        let threshold = config.effectiveEntryThreshold
        let negativeThreshold = config.effectiveNegativeThreshold
        let silenceThresholdForSplit = config.silenceThresholdForSplit
        let minSpeechSamples = max(0, Int((config.minSpeechDurationSeconds * sampleRate).rounded()))
        let minSilenceSamples = max(0, Int((config.minSilenceDurationSeconds * sampleRate).rounded()))
        let speechPadSamples = max(0, Int((config.speechPaddingSeconds * sampleRate).rounded()))
        let rawMaxSpeech = Int((config.maxSpeechDurationSeconds * sampleRate).rounded())
        let maxSpeechSamples = max(hopSizeSamples, rawMaxSpeech - hopSizeSamples - 2 * speechPadSamples)
        let minSilenceAtMaxSpeech = max(0, Int((config.minSilenceAtMaxSpeechSeconds * sampleRate).rounded()))

        var triggered = false
        var currentSpeechStart = 0
        var tempEnd: Int?
        var tempSilenceMinProb: Float?
        var possibleEnds: [CandidateSilence] = []
        var speeches: [(start: Int, end: Int)] = []

        func flushCurrentSpeechEnd(_ endSample: Int) {
            guard endSample > currentSpeechStart else { return }
            if (endSample - currentSpeechStart) >= minSpeechSamples {
                let clampedEnd = min(endSample, sampleCount)
                speeches.append((start: currentSpeechStart, end: clampedEnd))
            }
        }

        for (index, prob) in probabilities.enumerated() {
            let frameStart = index * hopSizeSamples

            if prob >= threshold {
                if let tempEndSample = tempEnd {
                    let silenceDuration = frameStart - tempEndSample
                    if silenceDuration > minSilenceAtMaxSpeech {
                        let candidate = CandidateSilence(
                            start: tempEndSample,
                            duration: silenceDuration,
                            minProbability: tempSilenceMinProb ?? 1.0
                        )
                        possibleEnds.append(candidate)
                    }
                }
                tempEnd = nil
                tempSilenceMinProb = nil

                if !triggered {
                    triggered = true
                    currentSpeechStart = frameStart
                    continue
                }
            }

            if triggered {
                let currentDuration = frameStart - currentSpeechStart
                if currentDuration > maxSpeechSamples {
                    let chosenSplit = possibleEnds
                        .filter { $0.minProbability <= silenceThresholdForSplit }
                        .max { $0.duration < $1.duration }
                        ?? possibleEnds.max { $0.duration < $1.duration }

                    let splitEnd = chosenSplit?.start ?? frameStart
                    flushCurrentSpeechEnd(splitEnd)

                    if let split = chosenSplit {
                        let newStart = split.start + split.duration
                        if newStart < frameStart {
                            currentSpeechStart = newStart
                            triggered = true
                        } else {
                            triggered = false
                        }
                    } else {
                        triggered = false
                    }

                    possibleEnds.removeAll()
                    tempEnd = nil
                    tempSilenceMinProb = nil

                    if !triggered {
                        continue
                    }
                }
            }

            if prob < negativeThreshold && triggered {
                if tempEnd == nil { tempEnd = frameStart }
                tempSilenceMinProb = min(tempSilenceMinProb ?? prob, prob)
                if let startSilence = tempEnd, frameStart - startSilence >= minSilenceSamples {
                    flushCurrentSpeechEnd(startSilence)
                    triggered = false
                    tempEnd = nil
                    tempSilenceMinProb = nil
                    possibleEnds.removeAll()
                    continue
                }
            }
        }

        if triggered {
            flushCurrentSpeechEnd(sampleCount)
        }

        guard !speeches.isEmpty else { return [] }

        var adjusted = speeches
        for index in 0..<adjusted.count {
            if index == 0 {
                adjusted[index].start = max(0, adjusted[index].start - speechPadSamples)
            }

            if index < adjusted.count - 1 {
                let silence = adjusted[index + 1].start - adjusted[index].end
                if silence < 2 * speechPadSamples {
                    let half = silence / 2
                    adjusted[index].end = min(sampleCount, adjusted[index].end + half)
                    adjusted[index + 1].start = max(0, adjusted[index + 1].start - half)
                } else {
                    adjusted[index].end = min(sampleCount, adjusted[index].end + speechPadSamples)
                    adjusted[index + 1].start = max(0, adjusted[index + 1].start - speechPadSamples)
                }
            } else {
                adjusted[index].end = min(sampleCount, adjusted[index].end + speechPadSamples)
            }
        }

        return adjusted.compactMap { range in
            let start = max(0, min(range.start, sampleCount))
            let end = min(range.end, sampleCount)
            guard end > start else { return nil }
            return SpeechRange(startSample: start, endSample: end)
        }
    }
}
