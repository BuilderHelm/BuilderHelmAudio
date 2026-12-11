// Parakeet EOU 120M streaming runtime adapted from FluidAudio v0.18.6 (Apache-2.0).
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

@preconcurrency import CoreML
import Foundation

/// Streaming chunk profile for Parakeet EOU 120M live English captions.
public enum LiveCaptionProfile: String, CaseIterable, Equatable, Sendable {
    /// 160 ms chunk with 80 ms shift (50% overlap) — lowest latency live captions.
    case ms160
    /// 320 ms shift latency (64 mel frames / 630 ms audio window) — best balance of latency, WER, and throughput.
    case ms320
    /// 1,280 ms chunk and shift (129 mel frames) — highest throughput (~170x RT on ANE).
    case ms1280

    public var durationMilliseconds: Int {
        switch self {
        case .ms160: 160
        case .ms320: 630
        case .ms1280: 1_280
        }
    }

    public var chunkSamples: Int {
        switch self {
        case .ms160: 2_560
        case .ms320: 10_080
        case .ms1280: 20_480
        }
    }

    public var shiftSamples: Int {
        switch self {
        case .ms160: 1_280
        case .ms320: 5_120
        case .ms1280: 20_480
        }
    }

    public var melFrames: Int {
        switch self {
        case .ms160: 17
        case .ms320: 64
        case .ms1280: 129
        }
    }

    public var preCacheSize: Int {
        switch self {
        case .ms160: 16
        case .ms320: 9
        case .ms1280: 16
        }
    }

    public var validOutputLength: Int {
        switch self {
        case .ms160: 2
        case .ms320: 4
        case .ms1280: 16
        }
    }

    /// Milliseconds represented by one encoder output frame (`shiftSamples / (16 * validOutputLength)`).
    public var frameDurationMilliseconds: Int {
        (shiftSamples * 1_000) / (16_000 * validOutputLength)
    }

    public var subdirectory: String {
        switch self {
        case .ms160: ParakeetEouAssets.ms160Subdirectory
        case .ms320: ParakeetEouAssets.ms320Subdirectory
        case .ms1280: ParakeetEouAssets.ms1280Subdirectory
        }
    }
}

/// One incremental caption update emitted during a live meeting or streaming session.
public struct LiveCaptionUpdate: Equatable, Sendable {
    public enum Kind: String, Codable, Equatable, Sendable {
        case partial
        case final
    }

    public let track: MeetingTrack
    /// Stable identifier shared by partial updates and the finalized utterance that closes them.
    public let utteranceID: UUID
    public let kind: Kind
    public let text: String
    public let startSeconds: Double
    public let endSeconds: Double
    /// Millisecond timestamps on the session timeline for each token in this utterance.
    public let tokenTimestampsMilliseconds: [Int]
    /// Millisecond timestamps where debounced End-of-Utterance fired for this utterance.
    public let eouTimestampsMilliseconds: [Int]

    public init(
        track: MeetingTrack,
        utteranceID: UUID,
        kind: Kind,
        text: String,
        startSeconds: Double,
        endSeconds: Double,
        tokenTimestampsMilliseconds: [Int] = [],
        eouTimestampsMilliseconds: [Int] = []
    ) {
        self.track = track
        self.utteranceID = utteranceID
        self.kind = kind
        self.text = text
        self.startSeconds = startSeconds
        self.endSeconds = endSeconds
        self.tokenTimestampsMilliseconds = tokenTimestampsMilliseconds
        self.eouTimestampsMilliseconds = eouTimestampsMilliseconds
    }
}

/// On-device English live captioner powered by NVIDIA Parakeet Realtime EOU 120M.
///
/// Loads the compiled Core ML models once and creates independent per-track `LiveCaptionSession`
/// instances so microphone and call-audio tracks keep isolated encoder/decoder/EOU state.
public actor LiveCaptioner {
    public let profile: LiveCaptionProfile
    private let models: ParakeetEouModels

    /// Verifies and caches the pinned Parakeet EOU 120M models for `profile` before loading them locally.
    public static func load(
        profile: LiveCaptionProfile = .ms160,
        computeUnits: ComputeUnits = .neuralEngine,
        store: ModelStore = .shared,
        progress: (@Sendable (DownloadProgress) -> Void)? = nil
    ) async throws -> LiveCaptioner {
        let directory = try await store.download(ParakeetEouAssets.download(for: profile), progress: progress)
        return try await runOnQueue(.global(qos: .userInitiated)) { _ in
            try LiveCaptioner(modelDirectory: directory, profile: profile, computeUnits: computeUnits)
        }
    }

    /// Opens a directory holding the compiled Parakeet EOU 120M models (`160ms/`, `320ms/`, `1280ms/`, or flat) and `vocab.json`.
    public init(
        modelDirectory: URL,
        profile: LiveCaptionProfile = .ms160,
        computeUnits: ComputeUnits = .neuralEngine
    ) throws {
        self.profile = profile
        self.models = try ParakeetEouModels(
            directory: modelDirectory,
            subdirectory: profile.subdirectory,
            computeUnits: computeUnits.coreML
        )
    }

    /// Creates an independent incremental caption session for one capture track.
    ///
    /// - Parameters:
    ///   - track: Capture track associated with emitted `LiveCaptionUpdate` values.
    ///   - eouDebounceMilliseconds: Audio-time silence required after an `<EOU>` signal before finalizing.
    ///   - resetOnEndOfUtterance: When `true` (default), confirmed EOU automatically rearms caches and
    ///     replays post-EOU audio so multi-utterance streams continue seamlessly. Set `false` to manually
    ///     control rearming via `LiveCaptionSession.rearm(keepTranscript:)`.
    public nonisolated func makeSession(
        track: MeetingTrack = .mixed,
        eouDebounceMilliseconds: Int = 1_280,
        resetOnEndOfUtterance: Bool = true
    ) throws -> LiveCaptionSession {
        try LiveCaptionSession(
            track: track,
            profile: profile,
            models: models,
            eouDebounceMilliseconds: eouDebounceMilliseconds,
            resetOnEndOfUtterance: resetOnEndOfUtterance
        )
    }
}

/// Stateful incremental English caption session for a single capture track.
public actor LiveCaptionSession {
    public let track: MeetingTrack
    public let profile: LiveCaptionProfile
    public let eouDebounceMilliseconds: Int
    public let resetOnEndOfUtterance: Bool

    private let models: ParakeetEouModels
    private let rnntDecoder: EouRnntDecoder
    private let melProcessor = AudioMelSpectrogram()

    private var preCache: MLMultiArray
    private var cacheLastChannel: MLMultiArray
    private var cacheLastTime: MLMultiArray
    private var cacheLastChannelLen: MLMultiArray

    private var audioBuffer: [Float] = []
    private var accumulatedTokenIds: [Int] = []
    private var accumulatedTokenTimestampsMs: [Int] = []
    private var accumulatedEouTimestampsMs: [Int] = []
    private var lastEmittedPartial: String = ""
    private var activeUtteranceID: UUID?
    private var activeUtteranceStartSeconds: Double?

    private var timelineAnchorSeconds: Double = 0
    private var samplesSinceAnchor: Int = 0
    private var totalSamplesProcessed: Int = 0
    private var processedChunks: Int = 0
    private var eouDetected = false
    private var eouFirstDetectedAt: Int?
    private var replayTail = EouReplayTail(maxSamples: 30 * 16_000)

    private static let sampleRate: Double = 16_000

    init(
        track: MeetingTrack,
        profile: LiveCaptionProfile,
        models: ParakeetEouModels,
        eouDebounceMilliseconds: Int,
        resetOnEndOfUtterance: Bool = true
    ) throws {
        self.track = track
        self.profile = profile
        self.models = models
        self.eouDebounceMilliseconds = max(0, eouDebounceMilliseconds)
        self.resetOnEndOfUtterance = resetOnEndOfUtterance
        self.rnntDecoder = try EouRnntDecoder(decoderModel: models.decoder, jointModel: models.joint)

        let caches = try Self.makeInitialCaches(preCacheSize: profile.preCacheSize)
        self.preCache = caches.preCache
        self.cacheLastChannel = caches.channel
        self.cacheLastTime = caches.time
        self.cacheLastChannelLen = caches.len
    }

    /// Appends mono 16 kHz Float32 PCM samples and returns any partial or finalized captions produced.
    public func append(
        samples: [Float],
        at timelineStartSeconds: Double? = nil
    ) async throws -> [LiveCaptionUpdate] {
        try Task.checkCancellation()
        guard !samples.isEmpty else { return [] }
        guard samples.allSatisfy(\.isFinite) else {
            throw BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")
        }
        if let timelineStartSeconds {
            guard timelineStartSeconds.isFinite, timelineStartSeconds >= 0 else {
                throw BuilderHelmAudioError.unsupportedAudio("Timeline start must be finite and non-negative")
            }
            if totalSamplesProcessed == 0 && audioBuffer.isEmpty && activeUtteranceID == nil {
                timelineAnchorSeconds = timelineStartSeconds
                samplesSinceAnchor = 0
            }
        }

        audioBuffer.append(contentsOf: samples)
        return try drainBufferedChunks()
    }

    /// Flushes and finalizes any in-progress utterance before resetting stream state for a capture
    /// interruption or device restart, so the final pre-restart phrase survives intact.
    public func handleCaptureRestart(at timelineSeconds: Double? = nil) async throws -> [LiveCaptionUpdate] {
        try Task.checkCancellation()
        var updates: [LiveCaptionUpdate] = []
        if let flushed = try flushActiveUtterance() {
            updates.append(flushed)
        }
        let nextAnchor = timelineSeconds ?? currentTimelineSeconds
        guard nextAnchor.isFinite, nextAnchor >= 0 else {
            throw BuilderHelmAudioError.unsupportedAudio("Timeline restart time must be finite and non-negative")
        }
        try resetInternalState(newAnchorSeconds: nextAnchor)
        return updates
    }

    /// Pads and decodes any trailing buffered audio, finalizes the active phrase on stop,
    /// and resets the session state cleanly.
    public func finish() async throws -> LiveCaptionUpdate? {
        try Task.checkCancellation()
        let finalUpdate = try flushActiveUtterance()
        try resetInternalState(newAnchorSeconds: currentTimelineSeconds)
        return finalUpdate
    }

    /// Injects synthetic silence into the stream (for flushing trailing EOU silence without ending the session).
    public func injectSilence(seconds: Double) async throws -> [LiveCaptionUpdate] {
        try Task.checkCancellation()
        guard seconds.isFinite, seconds >= 0 else {
            throw BuilderHelmAudioError.unsupportedAudio("Silence duration must be finite and non-negative")
        }
        let silenceSamples = Int((seconds * Self.sampleRate).rounded())
        guard silenceSamples > 0 else { return [] }
        audioBuffer.append(contentsOf: repeatElement(0, count: silenceSamples))
        return try drainBufferedChunks()
    }

    /// Rebuilds encoder/decoder caches after an EOU signal and replays any audio shifted out
    /// since the debounce anchor, optionally preserving the accumulated utterance transcript.
    public func rearm(keepTranscript: Bool = true) async throws -> [LiveCaptionUpdate] {
        try Task.checkCancellation()
        try rearmAfterEOU(keepTranscript: keepTranscript)
        return try drainBufferedChunks()
    }

    /// Resets all buffers, encoder/decoder states, and utterance state for reuse.
    public func reset() throws {
        try resetInternalState(newAnchorSeconds: 0)
    }

    private var currentTimelineSeconds: Double {
        timelineAnchorSeconds + Double(samplesSinceAnchor) / Self.sampleRate
    }

    private func flushActiveUtterance() throws -> LiveCaptionUpdate? {
        // First drain any full chunks still buffered.
        var updates = try drainBufferedChunks()

        // Pad and decode any remaining partial chunk (< chunkSamples) so trailing words survive stop/restart.
        if !audioBuffer.isEmpty {
            let remaining = audioBuffer.count
            let paddingNeeded = profile.chunkSamples - remaining
            if paddingNeeded > 0 {
                audioBuffer.append(contentsOf: repeatElement(0, count: paddingNeeded))
            }
            let chunk = Array(audioBuffer.prefix(profile.chunkSamples))
            _ = try processChunkAndDecode(chunk, emitUpdatesInto: &updates)
            let delta = remaining - profile.shiftSamples
            if delta > 0 {
                samplesSinceAnchor += delta
                totalSamplesProcessed += delta
            }
            audioBuffer.removeAll(keepingCapacity: true)
        }

        // If the drain already finalized the utterance via EOU right on the tail, return it.
        let text = models.tokenizer.decode(ids: accumulatedTokenIds)
        guard !text.isEmpty else {
            return updates.last(where: { $0.kind == .final })
        }
        let utteranceID = activeUtteranceID ?? UUID()
        let endSeconds = currentTimelineSeconds
        let startSeconds = activeUtteranceStartSeconds ?? max(timelineAnchorSeconds, endSeconds - Double(profile.durationMilliseconds) / 1000)
        let tokenTimestamps = accumulatedTokenTimestampsMs
        let eouTimestamps = accumulatedEouTimestampsMs
        clearActiveUtterance()
        return LiveCaptionUpdate(
            track: track,
            utteranceID: utteranceID,
            kind: .final,
            text: text,
            startSeconds: startSeconds,
            endSeconds: max(startSeconds, endSeconds),
            tokenTimestampsMilliseconds: tokenTimestamps,
            eouTimestampsMilliseconds: eouTimestamps
        )
    }

    private func drainBufferedChunks() throws -> [LiveCaptionUpdate] {
        var updates: [LiveCaptionUpdate] = []
        while audioBuffer.count >= profile.chunkSamples {
            try Task.checkCancellation()
            let chunk = Array(audioBuffer.prefix(profile.chunkSamples))
            let confirmedEOU = try processChunkAndDecode(chunk, emitUpdatesInto: &updates)

            let shiftedCount = min(profile.shiftSamples, audioBuffer.count)
            let shifted = audioBuffer.prefix(shiftedCount)
            if eouFirstDetectedAt != nil {
                replayTail.record(shifted)
            } else {
                replayTail.clear()
            }
            audioBuffer.removeFirst(shiftedCount)

            if confirmedEOU && resetOnEndOfUtterance {
                try rearmAfterEOU(keepTranscript: false)
            }
        }
        return updates
    }

    /// Returns `true` when EOU has been debounced and confirmed on this chunk.
    private func processChunkAndDecode(
        _ samples: [Float],
        emitUpdatesInto updates: inout [LiveCaptionUpdate]
    ) throws -> Bool {
        let decodeResult: EouDecodeResult = try autoreleasepool {
            let (melFlat, melLength, numFrames) = melProcessor.computeFlat(audio: samples)
            let mel = try MLMultiArray(shape: [1, 128, NSNumber(value: numFrames)], dataType: .float32)
            let melPtr = mel.dataPointer.bindMemory(to: Float.self, capacity: mel.count)
            melPtr.update(from: melFlat, count: melFlat.count)

            let melLen = try MLMultiArray(shape: [1], dataType: .int32)
            melLen[0] = NSNumber(value: melLength)

            let encoderInput = try MLDictionaryFeatureProvider(dictionary: [
                "audio_signal": MLFeatureValue(multiArray: mel),
                "audio_length": MLFeatureValue(multiArray: melLen),
                "pre_cache": MLFeatureValue(multiArray: preCache),
                "cache_last_channel": MLFeatureValue(multiArray: cacheLastChannel),
                "cache_last_time": MLFeatureValue(multiArray: cacheLastTime),
                "cache_last_channel_len": MLFeatureValue(multiArray: cacheLastChannelLen),
            ])
            let encoderOutput = try models.streamingEncoder.prediction(from: encoderInput)

            if let newPreCache = encoderOutput.featureValue(for: "new_pre_cache")?.multiArrayValue {
                self.preCache = newPreCache
            }
            if let newChannel = encoderOutput.featureValue(for: "new_cache_last_channel")?.multiArrayValue {
                self.cacheLastChannel = newChannel
            }
            if let newTime = encoderOutput.featureValue(for: "new_cache_last_time")?.multiArrayValue {
                self.cacheLastTime = newTime
            }
            if let newLen = encoderOutput.featureValue(for: "new_cache_last_channel_len")?.multiArrayValue {
                self.cacheLastChannelLen = newLen
            }

            guard let encoded = encoderOutput.featureValue(for: "encoded_output")?.multiArrayValue else {
                throw BuilderHelmAudioError.modelLoadFailed("Parakeet EOU encoder missing encoded_output")
            }

            return try rnntDecoder.decodeWithEOU(
                encoderOutput: encoded,
                validOutLen: profile.validOutputLength
            )
        }

        let chunkStartMs = Int((currentTimelineSeconds * 1_000).rounded())
        let frameDurationMs = profile.frameDurationMilliseconds
        if !decodeResult.tokenFrames.isEmpty {
            for frame in decodeResult.tokenFrames {
                accumulatedTokenTimestampsMs.append(chunkStartMs + frame * frameDurationMs)
            }
        }

        samplesSinceAnchor += profile.shiftSamples
        totalSamplesProcessed += profile.shiftSamples
        processedChunks += 1
        let nowSeconds = currentTimelineSeconds

        if !decodeResult.tokenIds.isEmpty {
            accumulatedTokenIds.append(contentsOf: decodeResult.tokenIds)
            let partialText = models.tokenizer.decode(ids: accumulatedTokenIds)
            if !partialText.isEmpty && partialText != lastEmittedPartial {
                let utteranceID = activeUtteranceID ?? UUID()
                if activeUtteranceID == nil {
                    activeUtteranceID = utteranceID
                    activeUtteranceStartSeconds = max(
                        timelineAnchorSeconds,
                        nowSeconds - Double(profile.durationMilliseconds) / 1_000
                    )
                }
                lastEmittedPartial = partialText
                let startSeconds = activeUtteranceStartSeconds ?? nowSeconds
                updates.append(
                    LiveCaptionUpdate(
                        track: track,
                        utteranceID: utteranceID,
                        kind: .partial,
                        text: partialText,
                        startSeconds: startSeconds,
                        endSeconds: max(startSeconds, nowSeconds),
                        tokenTimestampsMilliseconds: accumulatedTokenTimestampsMs,
                        eouTimestampsMilliseconds: accumulatedEouTimestampsMs
                    )
                )
            }
        }

        let decision = Self.evaluateEouDebounce(
            hasNewTokens: !decodeResult.tokenIds.isEmpty,
            eouSignal: decodeResult.eouDetected,
            totalSamplesProcessed: totalSamplesProcessed,
            anchorSamples: eouFirstDetectedAt,
            alreadyConfirmed: eouDetected,
            debounceMs: eouDebounceMilliseconds
        )
        eouFirstDetectedAt = decision.anchorSamples

        if decision.confirmed {
            eouDetected = true
            let eouTimestampMs = Int((nowSeconds * 1_000).rounded())
            accumulatedEouTimestampsMs.append(eouTimestampMs)
            let finalText = models.tokenizer.decode(ids: accumulatedTokenIds)
            if !finalText.isEmpty {
                let utteranceID = activeUtteranceID ?? UUID()
                let startSeconds = activeUtteranceStartSeconds ?? max(
                    timelineAnchorSeconds,
                    nowSeconds - Double(profile.durationMilliseconds) / 1_000
                )
                updates.append(
                    LiveCaptionUpdate(
                        track: track,
                        utteranceID: utteranceID,
                        kind: .final,
                        text: finalText,
                        startSeconds: startSeconds,
                        endSeconds: max(startSeconds, nowSeconds),
                        tokenTimestampsMilliseconds: accumulatedTokenTimestampsMs,
                        eouTimestampsMilliseconds: accumulatedEouTimestampsMs
                    )
                )
            }
            return true
        }
        return false
    }

    private func rearmAfterEOU(keepTranscript: Bool) throws {
        let caches = try Self.makeInitialCaches(preCacheSize: profile.preCacheSize)
        self.preCache = caches.preCache
        self.cacheLastChannel = caches.channel
        self.cacheLastTime = caches.time
        self.cacheLastChannelLen = caches.len
        try rnntDecoder.resetState()

        let replay = replayTail.take()
        audioBuffer.insert(contentsOf: replay.samples, at: 0)
        samplesSinceAnchor = max(0, samplesSinceAnchor - replay.samples.count)
        totalSamplesProcessed = max(0, totalSamplesProcessed - replay.samples.count)
        processedChunks = max(0, processedChunks - replay.chunkCount)

        eouDetected = false
        eouFirstDetectedAt = nil
        if !keepTranscript {
            clearActiveUtterance()
        }
    }

    private func clearActiveUtterance() {
        accumulatedTokenIds.removeAll(keepingCapacity: true)
        accumulatedTokenTimestampsMs.removeAll(keepingCapacity: true)
        accumulatedEouTimestampsMs.removeAll(keepingCapacity: true)
        lastEmittedPartial = ""
        activeUtteranceID = nil
        activeUtteranceStartSeconds = nil
    }

    private func resetInternalState(newAnchorSeconds: Double) throws {
        let caches = try Self.makeInitialCaches(preCacheSize: profile.preCacheSize)
        self.preCache = caches.preCache
        self.cacheLastChannel = caches.channel
        self.cacheLastTime = caches.time
        self.cacheLastChannelLen = caches.len
        try rnntDecoder.resetState()
        audioBuffer.removeAll(keepingCapacity: true)
        replayTail.clear()
        clearActiveUtterance()
        timelineAnchorSeconds = newAnchorSeconds
        samplesSinceAnchor = 0
        totalSamplesProcessed = 0
        processedChunks = 0
        eouDetected = false
        eouFirstDetectedAt = nil
    }

    struct EouDebounceDecision: Equatable {
        let anchorSamples: Int?
        let confirmed: Bool
    }

    static func evaluateEouDebounce(
        hasNewTokens: Bool,
        eouSignal: Bool,
        totalSamplesProcessed: Int,
        anchorSamples: Int?,
        alreadyConfirmed: Bool,
        debounceMs: Int,
        sampleRate: Int = 16_000
    ) -> EouDebounceDecision {
        if hasNewTokens {
            return EouDebounceDecision(anchorSamples: nil, confirmed: false)
        }
        var anchor = anchorSamples
        if anchor == nil, eouSignal {
            anchor = totalSamplesProcessed
        }
        guard let firstDetected = anchor, !alreadyConfirmed else {
            return EouDebounceDecision(anchorSamples: anchor, confirmed: false)
        }
        let elapsedMs = ((totalSamplesProcessed - firstDetected) * 1_000) / sampleRate
        return EouDebounceDecision(anchorSamples: anchor, confirmed: elapsedMs >= debounceMs)
    }

    private static func makeInitialCaches(
        preCacheSize: Int
    ) throws -> (preCache: MLMultiArray, channel: MLMultiArray, time: MLMultiArray, len: MLMultiArray) {
        let preCache = try zeroArray(shape: [1, 128, preCacheSize], dataType: .float32)
        let channel = try zeroArray(shape: [17, 1, 70, 512], dataType: .float32)
        let time = try zeroArray(shape: [17, 1, 512, 8], dataType: .float32)
        let len = try zeroArray(shape: [1], dataType: .int32)
        return (preCache, channel, time, len)
    }

    private static func zeroArray(shape: [Int], dataType: MLMultiArrayDataType) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: dataType)
        switch dataType {
        case .float32:
            array.withUnsafeMutableBufferPointer(ofType: Float.self) { ptr, _ in
                ptr.baseAddress?.update(repeating: 0, count: ptr.count)
            }
        case .int32:
            array.withUnsafeMutableBufferPointer(ofType: Int32.self) { ptr, _ in
                ptr.baseAddress?.update(repeating: 0, count: ptr.count)
            }
        default:
            for i in 0..<array.count { array[i] = 0 }
        }
        return array
    }
}
