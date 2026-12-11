import AVFoundation
import CoreMedia
import CoreML
import Foundation
import ParakeetRuntime

/// Which capture stream in a saved meeting produced a speaker turn.
public enum MeetingTrack: String, Codable, Equatable, Hashable, Sendable {
    case microphone
    case callAudio
    case mixed
}

/// One contiguous audio segment captured on a meeting track, anchored on the meeting timeline.
public struct MeetingAudioSegment: Equatable, Sendable {
    public enum Source: Equatable, Sendable {
        case file(URL)
        case samples([Float])
    }

    public let source: Source
    public let meetingStartSeconds: Double

    public init(file: URL, meetingStartSeconds: Double = 0) {
        self.source = .file(file)
        self.meetingStartSeconds = meetingStartSeconds
    }

    public init(samples: [Float], meetingStartSeconds: Double = 0) {
        self.source = .samples(samples)
        self.meetingStartSeconds = meetingStartSeconds
    }
}

/// Audio recorded on a single track of a saved meeting.
/// Multiple segments represent capture interruptions or restarts on that track.
public struct MeetingTrackInput: Equatable, Sendable {
    public let track: MeetingTrack
    public let segments: [MeetingAudioSegment]

    public init(track: MeetingTrack, segments: [MeetingAudioSegment]) {
        self.track = track
        self.segments = segments
    }

    public init(track: MeetingTrack, file: URL, meetingStartSeconds: Double = 0) {
        self.track = track
        self.segments = [MeetingAudioSegment(file: file, meetingStartSeconds: meetingStartSeconds)]
    }

    public init(track: MeetingTrack, samples: [Float], meetingStartSeconds: Double = 0) {
        self.track = track
        self.segments = [MeetingAudioSegment(samples: samples, meetingStartSeconds: meetingStartSeconds)]
    }
}

/// A speech turn attributed to a meeting-local speaker on the unified meeting timeline.
/// Turns from different speakers (including across microphone and call-audio tracks) can overlap.
public struct MeetingSpeakerTurn: Equatable, Sendable {
    /// Meeting-wide 1-based speaker ID, numbered in order of first appearance.
    /// Speakers from distinct tracks never share an ID.
    public let speaker: Int
    /// Capture track that produced this turn.
    public let track: MeetingTrack
    /// 1-based speaker ID local to `track`, preserved across capture interruptions.
    public let trackSpeaker: Int
    public let startSeconds: Double
    public let endSeconds: Double

    public init(
        speaker: Int,
        track: MeetingTrack,
        trackSpeaker: Int,
        startSeconds: Double,
        endSeconds: Double
    ) {
        self.speaker = speaker
        self.track = track
        self.trackSpeaker = trackSpeaker
        self.startSeconds = startSeconds
        self.endSeconds = endSeconds
    }
}

/// Incremental update emitted for each processed Nemotron 3 chunk during live streaming diarization.
public struct MeetingDiarizationChunkUpdate: Equatable, Sendable {
    /// Number of 10 ms probability frames produced by this chunk.
    public let frameCount: Int
    /// Number of speaker probability slots per frame (8 for Nemotron 3).
    public let numSpeakers: Int
    /// Start time (seconds) of this chunk on the session timeline.
    public let startSeconds: Double
    /// End time (seconds) of this chunk on the session timeline.
    public let endSeconds: Double
    /// Flattened `[frameCount * numSpeakers]` 10 ms speaker activity probabilities.
    public let probabilities: [Float]
    /// Cumulative snapshot of speaker turns detected up to `endSeconds`, numbered 1..N in order of first appearance.
    public let turns: [SpeakerTurn]

    public init(
        frameCount: Int,
        numSpeakers: Int,
        startSeconds: Double,
        endSeconds: Double,
        probabilities: [Float],
        turns: [SpeakerTurn]
    ) {
        self.frameCount = frameCount
        self.numSpeakers = numSpeakers
        self.startSeconds = startSeconds
        self.endSeconds = endSeconds
        self.probabilities = probabilities
        self.turns = turns
    }
}

/// Stateful live streaming diarization session for a single audio stream.
///
/// Created via `MeetingDiarizer.makeStreamingSession(...)`. Each session maintains isolated
/// Core ML I/O scratch buffers, speaker cache, FIFO, and mel frontend while sharing the immutable
/// compiled `MLModel` from its parent `MeetingDiarizer`.
public actor MeetingDiarizationSession {
    public let preset: Nemotron3Preset
    private let diarizer: Nemotron3Diarizer
    private var accumulator: Nemotron3SegmentAccumulator
    private var emittedFrames = 0
    private var finished = false

    init(
        preset: Nemotron3Preset,
        handle: Nemotron3ModelHandle,
        threshold: Float,
        minDurationSeconds: Float
    ) throws {
        self.preset = preset
        let runner = try Nemotron3Models(handle: handle)
        self.diarizer = Nemotron3Diarizer(config: handle.config, models: runner)
        self.accumulator = Nemotron3SegmentAccumulator(
            numSpeakers: handle.config.numSpeakers,
            threshold: threshold,
            minDurationSeconds: minDurationSeconds
        )
    }

    /// Appends mono 16 kHz Float32 PCM samples and returns one update per completed streaming chunk.
    public func append(samples: [Float]) async throws -> [MeetingDiarizationChunkUpdate] {
        try Task.checkCancellation()
        guard !samples.isEmpty else { return [] }
        guard !finished else {
            throw BuilderHelmAudioError.unsupportedAudio("Cannot append audio after finish(); call reset() first")
        }
        guard samples.allSatisfy(\.isFinite) else {
            throw BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")
        }
        diarizer.appendAudio(samples)
        let chunks = try diarizer.processBufferedAudio()
        return makeUpdates(from: chunks)
    }

    /// Flushes any remaining buffered audio, finalizes speaker turns, and returns the complete turn timeline.
    public func finish() async throws -> [SpeakerTurn] {
        try Task.checkCancellation()
        if !finished {
            finished = true
            let chunks = try diarizer.finishStream()
            for chunk in chunks {
                accumulator.append(probabilities: chunk.probabilities, frameCount: chunk.frameCount)
                emittedFrames += chunk.frameCount
            }
        }
        return Self.renumber(accumulator.finish())
    }

    /// Resets the session's speaker cache, FIFO, mel buffer, and turn accumulator for reuse.
    public func reset() {
        diarizer.reset()
        accumulator = Nemotron3SegmentAccumulator(
            numSpeakers: diarizer.config.numSpeakers,
            threshold: accumulator.threshold,
            frameSeconds: accumulator.frameSeconds,
            minDurationSeconds: accumulator.minDurationSeconds
        )
        emittedFrames = 0
        finished = false
    }

    private func makeUpdates(from chunks: [Nemotron3ChunkResult]) -> [MeetingDiarizationChunkUpdate] {
        let frameSec = Double(diarizer.config.outputFrameSeconds)
        var updates: [MeetingDiarizationChunkUpdate] = []
        updates.reserveCapacity(chunks.count)
        for chunk in chunks {
            let startFrame = emittedFrames
            accumulator.append(probabilities: chunk.probabilities, frameCount: chunk.frameCount)
            emittedFrames += chunk.frameCount
            let turns = Self.renumber(accumulator.snapshot())
            updates.append(
                MeetingDiarizationChunkUpdate(
                    frameCount: chunk.frameCount,
                    numSpeakers: chunk.numSpeakers,
                    startSeconds: Double(startFrame) * frameSec,
                    endSeconds: Double(emittedFrames) * frameSec,
                    probabilities: chunk.probabilities,
                    turns: turns
                )
            )
        }
        return updates
    }

    private static func renumber(_ segments: [Nemotron3Segment]) -> [SpeakerTurn] {
        var mapping: [Int: Int] = [:]
        return segments.compactMap { seg in
            let start = Double(seg.startSeconds)
            let end = Double(seg.endSeconds)
            guard end > start else { return nil }
            let id = mapping[seg.speakerIndex] ?? (mapping.count + 1)
            mapping[seg.speakerIndex] = id
            return SpeakerTurn(speaker: id, startSeconds: start, endSeconds: end)
        }
    }
}

/// On-device meeting diarizer powered by NVIDIA Nemotron 3 Diarization (8-speaker Sortformer).
///
/// Supports all 7 presets (`.offline`, `.fast128`, `.fast32`, `.fast`, `.low`, `.c128SplitW8A8`,
/// `.fast32SplitW8A8`), streams audio files in O(1) bounded memory, tracks independent speaker state
/// per capture track, and creates isolated `MeetingDiarizationSession` instances for live streaming.
public actor MeetingDiarizer {
    public let preset: Nemotron3Preset
    private let modelHandle: Nemotron3ModelHandle
    private let diarizer: Nemotron3Diarizer

    /// Silence inserted between capture segments of the same track so voice identities persist
    /// across a capture interruption without bridging a turn across the gap.
    static let interruptionSeparatorSeconds: Double = 1.0
    private static let sampleRate: Double = 16_000
    private static let streamBlockSamples = 32_768

    /// Verifies and caches the pinned Nemotron 3 preset before opening it locally.
    /// When `computeUnits` is `nil`, uses `preset.recommendedComputeUnits` (`.gpu` for `.offline`,
    /// `.neuralEngine` for all streaming & split-graph presets).
    public static func load(
        preset: Nemotron3Preset = .offline,
        computeUnits: ComputeUnits? = nil,
        store: ModelStore = .shared,
        progress: (@Sendable (DownloadProgress) -> Void)? = nil
    ) async throws -> MeetingDiarizer {
        let resolvedCompute = computeUnits ?? preset.recommendedComputeUnits
        let directory = try await store.download(Nemotron3Assets.download(for: preset), progress: progress)
        return try await runOnQueue(.global(qos: .userInitiated)) { _ in
            try MeetingDiarizer(modelDirectory: directory, preset: preset, computeUnits: resolvedCompute)
        }
    }

    /// Opens a directory containing the compiled Nemotron 3 Core ML model, `learnable_sil_emb.bin`,
    /// and (for split-graph presets) `pre_encode_proj_t.bin`.
    public init(
        modelDirectory: URL,
        preset: Nemotron3Preset = .offline,
        computeUnits: ComputeUnits? = nil
    ) throws {
        let resolvedCompute = computeUnits ?? preset.recommendedComputeUnits
        let config = preset.config
        let handle = try Nemotron3ModelHandle(
            config: config,
            directory: modelDirectory,
            computeUnits: resolvedCompute.coreML
        )
        let models = try Nemotron3Models(handle: handle)
        self.preset = preset
        self.modelHandle = handle
        self.diarizer = Nemotron3Diarizer(config: config, models: models)
    }

    /// Creates an isolated live streaming diarization session sharing this diarizer's compiled model.
    public nonisolated func makeStreamingSession(
        threshold: Float = 0.5,
        minDurationSeconds: Float = 0.2
    ) throws -> MeetingDiarizationSession {
        try MeetingDiarizationSession(
            preset: preset,
            handle: modelHandle,
            threshold: threshold,
            minDurationSeconds: minDurationSeconds
        )
    }

    /// Streams an audio file in bounded blocks and returns speaker turns on its original timeline.
    public func diarize(file: URL) async throws -> [SpeakerTurn] {
        let turns = try await diarize(tracks: [MeetingTrackInput(track: .mixed, file: file)])
        return turns.map { SpeakerTurn(speaker: $0.speaker, startSeconds: $0.startSeconds, endSeconds: $0.endSeconds) }
    }

    /// Accepts mono 16 kHz Float32 PCM and returns speaker turns on its original timeline.
    public func diarize(samples: [Float]) async throws -> [SpeakerTurn] {
        let turns = try await diarize(tracks: [MeetingTrackInput(track: .mixed, samples: samples)])
        return turns.map { SpeakerTurn(speaker: $0.speaker, startSeconds: $0.startSeconds, endSeconds: $0.endSeconds) }
    }

    /// Diarizes one or more saved meeting tracks using an independent Nemotron 3 model state per
    /// track, maps all turns back onto the unified meeting timeline, and preserves overlapping turns.
    public func diarize(tracks: [MeetingTrackInput]) async throws -> [MeetingSpeakerTurn] {
        try Task.checkCancellation()
        var rawTurns: [(track: MeetingTrack, rawSlot: Int, startSeconds: Double, endSeconds: Double)] = []
        for trackInput in tracks {
            try Task.checkCancellation()
            let pieces = try await diarizeSingleTrack(trackInput)
            rawTurns.append(contentsOf: pieces)
        }
        return Self.assignMeetingSpeakers(rawTurns)
    }

    private struct MappedPiece {
        let meetingStartSeconds: Double
        let streamStartSeconds: Double
        let durationSeconds: Double
        var streamEndSeconds: Double { streamStartSeconds + durationSeconds }
    }

    private func diarizeSingleTrack(
        _ input: MeetingTrackInput
    ) async throws -> [(track: MeetingTrack, rawSlot: Int, startSeconds: Double, endSeconds: Double)] {
        let orderedSegments = input.segments.sorted { $0.meetingStartSeconds < $1.meetingStartSeconds }
        guard !orderedSegments.isEmpty else { return [] }
        for segment in orderedSegments {
            guard segment.meetingStartSeconds.isFinite, segment.meetingStartSeconds >= 0 else {
                throw BuilderHelmAudioError.unsupportedAudio("Meeting segment start time must be finite and non-negative")
            }
        }

        // Independent streaming state for this track.
        diarizer.reset()
        var accumulator = Nemotron3SegmentAccumulator(numSpeakers: diarizer.config.numSpeakers)
        var pieces: [MappedPiece] = []
        var totalStreamSamples = 0
        let separatorSamples = Int(Self.interruptionSeparatorSeconds * Self.sampleRate)
        let separatorSilence = [Float](repeating: 0, count: separatorSamples)

        func feed(_ block: [Float]) throws {
            guard !block.isEmpty else { return }
            try Task.checkCancellation()
            diarizer.appendAudio(block)
            for chunk in try diarizer.processBufferedAudio() {
                accumulator.append(probabilities: chunk.probabilities, frameCount: chunk.frameCount)
            }
        }

        for segment in orderedSegments {
            try Task.checkCancellation()
            var insertedSeparator = false
            var streamStartSamples = totalStreamSamples
            var segmentSamples = 0

            func feedSegmentBlock(_ block: [Float]) throws {
                guard !block.isEmpty else { return }
                if !insertedSeparator {
                    insertedSeparator = true
                    if !pieces.isEmpty {
                        try feed(separatorSilence)
                        totalStreamSamples += separatorSamples
                    }
                    streamStartSamples = totalStreamSamples
                }
                try feed(block)
                segmentSamples += block.count
                totalStreamSamples += block.count
            }

            switch segment.source {
            case .samples(let pcm):
                guard pcm.allSatisfy(\.isFinite) else {
                    throw BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")
                }
                var offset = 0
                while offset < pcm.count {
                    let end = min(offset + Self.streamBlockSamples, pcm.count)
                    try feedSegmentBlock(Array(pcm[offset..<end]))
                    offset = end
                }
            case .file(let url):
                let reader = try await AudioBlockReader.open(url, blockSize: Self.streamBlockSamples)
                while let block = try reader.nextBlock() {
                    try feedSegmentBlock(block)
                }
            }
            if segmentSamples > 0 {
                pieces.append(
                    MappedPiece(
                        meetingStartSeconds: segment.meetingStartSeconds,
                        streamStartSeconds: Double(streamStartSamples) / Self.sampleRate,
                        durationSeconds: Double(segmentSamples) / Self.sampleRate
                    )
                )
            }
        }

        guard !pieces.isEmpty else { return [] }
        for chunk in try diarizer.finishStream() {
            accumulator.append(probabilities: chunk.probabilities, frameCount: chunk.frameCount)
        }
        let streamSegments = accumulator.finish()
        return Self.mapStreamSegmentsToMeeting(track: input.track, streamSegments: streamSegments, pieces: pieces)
    }

    static func mapStreamSegmentsToMeeting(
        track: MeetingTrack,
        streamSegments: [Nemotron3Segment],
        pieces: [(meetingStartSeconds: Double, streamStartSeconds: Double, durationSeconds: Double)]
    ) -> [(track: MeetingTrack, rawSlot: Int, startSeconds: Double, endSeconds: Double)] {
        mapStreamSegmentsToMeeting(
            track: track,
            streamSegments: streamSegments,
            pieces: pieces.map {
                MappedPiece(
                    meetingStartSeconds: $0.meetingStartSeconds,
                    streamStartSeconds: $0.streamStartSeconds,
                    durationSeconds: $0.durationSeconds
                )
            }
        )
    }

    private static func mapStreamSegmentsToMeeting(
        track: MeetingTrack,
        streamSegments: [Nemotron3Segment],
        pieces: [MappedPiece]
    ) -> [(track: MeetingTrack, rawSlot: Int, startSeconds: Double, endSeconds: Double)] {
        var mapped: [(track: MeetingTrack, rawSlot: Int, startSeconds: Double, endSeconds: Double)] = []
        for piece in pieces {
            for segment in streamSegments {
                let rawStart = Double(segment.startSeconds)
                let rawEnd = Double(segment.endSeconds)
                let localStart = max(rawStart, piece.streamStartSeconds) - piece.streamStartSeconds
                let localEnd = min(rawEnd, piece.streamEndSeconds) - piece.streamStartSeconds
                guard localEnd > localStart else { continue }
                mapped.append((
                    track: track,
                    rawSlot: segment.speakerIndex,
                    startSeconds: piece.meetingStartSeconds + localStart,
                    endSeconds: piece.meetingStartSeconds + localEnd
                ))
            }
        }
        return mapped
    }

    static func assignMeetingSpeakers(
        _ rawTurns: [(track: MeetingTrack, rawSlot: Int, startSeconds: Double, endSeconds: Double)]
    ) -> [MeetingSpeakerTurn] {
        struct TrackSpeakerKey: Hashable {
            let track: MeetingTrack
            let rawSlot: Int
        }
        let ordered = rawTurns.sorted {
            ($0.startSeconds, $0.endSeconds, $0.track.rawValue, $0.rawSlot)
                < ($1.startSeconds, $1.endSeconds, $1.track.rawValue, $1.rawSlot)
        }
        var meetingIDs: [TrackSpeakerKey: Int] = [:]
        var trackIDs: [MeetingTrack: [Int: Int]] = [:]
        return ordered.compactMap { turn in
            guard turn.endSeconds > turn.startSeconds else { return nil }
            let key = TrackSpeakerKey(track: turn.track, rawSlot: turn.rawSlot)
            let meetingID = meetingIDs[key] ?? (meetingIDs.count + 1)
            meetingIDs[key] = meetingID

            var perTrack = trackIDs[turn.track] ?? [:]
            let localID = perTrack[turn.rawSlot] ?? (perTrack.count + 1)
            perTrack[turn.rawSlot] = localID
            trackIDs[turn.track] = perTrack

            return MeetingSpeakerTurn(
                speaker: meetingID,
                track: turn.track,
                trackSpeaker: localID,
                startSeconds: turn.startSeconds,
                endSeconds: turn.endSeconds
            )
        }
    }

    /// Streams mono 16 kHz Float32 PCM blocks from an audio file without holding the whole file in memory.
    private final class AudioBlockReader: @unchecked Sendable {
        private let parakeetReader: ParakeetAudio.Reader?
        private let assetReader: AVAssetReader?
        private let assetOutput: AVAssetReaderTrackOutput?
        private let blockSize: Int

        private init(parakeetReader: ParakeetAudio.Reader, blockSize: Int) {
            self.parakeetReader = parakeetReader
            self.assetReader = nil
            self.assetOutput = nil
            self.blockSize = blockSize
        }

        private init(assetReader: AVAssetReader, assetOutput: AVAssetReaderTrackOutput, blockSize: Int) {
            self.parakeetReader = nil
            self.assetReader = assetReader
            self.assetOutput = assetOutput
            self.blockSize = blockSize
        }

        deinit {
            if let assetReader, assetReader.status == .reading {
                assetReader.cancelReading()
            }
        }

        static func open(_ file: URL, blockSize: Int) async throws -> AudioBlockReader {
            if let reader = try? ParakeetAudio.Reader(file) {
                return AudioBlockReader(parakeetReader: reader, blockSize: blockSize)
            }
            let asset = AVURLAsset(url: file)
            guard let track = try await asset.loadTracks(withMediaType: .audio).first else {
                throw BuilderHelmAudioError.unsupportedAudio("The file has no audio track")
            }
            let reader = try AVAssetReader(asset: asset)
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: 16_000,
                AVNumberOfChannelsKey: 1,
                AVLinearPCMBitDepthKey: 32,
                AVLinearPCMIsFloatKey: true,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false,
            ])
            output.alwaysCopiesSampleData = false
            guard reader.canAdd(output) else {
                throw BuilderHelmAudioError.unsupportedAudio("Cannot decode the audio track")
            }
            reader.add(output)
            guard reader.startReading() else {
                throw reader.error ?? BuilderHelmAudioError.unsupportedAudio("Cannot read the audio track")
            }
            return AudioBlockReader(assetReader: reader, assetOutput: output, blockSize: blockSize)
        }

        func nextBlock() throws -> [Float]? {
            try Task.checkCancellation()
            if let parakeetReader {
                let samples = try parakeetReader.read(blockSize)
                return samples.isEmpty ? nil : samples
            }
            guard let assetReader, let assetOutput else { return nil }
            while let sample = assetOutput.copyNextSampleBuffer() {
                try Task.checkCancellation()
                guard let block = CMSampleBufferGetDataBuffer(sample) else { continue }
                let byteCount = CMBlockBufferGetDataLength(block)
                let floatCount = byteCount / MemoryLayout<Float>.stride
                guard floatCount > 0 else { continue }
                var samples = [Float](repeating: 0, count: floatCount)
                let status = samples.withUnsafeMutableBytes { bytes in
                    CMBlockBufferCopyDataBytes(
                        block, atOffset: 0, dataLength: floatCount * MemoryLayout<Float>.stride,
                        destination: bytes.baseAddress!
                    )
                }
                guard status == kCMBlockBufferNoErr else {
                    throw BuilderHelmAudioError.unsupportedAudio("Cannot copy decoded audio")
                }
                return samples
            }
            try Task.checkCancellation()
            guard assetReader.status == .completed else {
                throw assetReader.error ?? BuilderHelmAudioError.unsupportedAudio("Audio decoding stopped early")
            }
            return nil
        }
    }
}
