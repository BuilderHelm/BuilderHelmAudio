import Foundation
import Testing
@testable import BuilderHelmAudio

@Test func nemotron3ManifestHasPinnedSHA256Checksums() {
    let download = Nemotron3Assets.offlineDownload
    #expect(download.id == "nemotron-3-diarization-offline")
    #expect(download.repository == "BuilderHelm/Nemotron-3-Diarization-CoreML")
    #expect(download.revision.count == 40)
    #expect(download.variant == "offline")
    #expect(download.files.count == 6)
    let paths = Set(download.files.map(\.path))
    #expect(paths.contains("learnable_sil_emb.bin"))
    #expect(paths.contains("monolithic/v2/Nemotron3Diarizer_offline.mlmodelc/weights/weight.bin"))
    for file in download.files {
        #expect(file.size > 0)
        #expect(file.sha256.count == 64)
        #expect(file.sha256.allSatisfy { $0.isHexDigit })
    }
}

@Test func nemotron3StreamingFrontendMatchesBatchMel() {
    let sampleCount = 16_000 * 5 + 321
    var samples = [Float](repeating: 0, count: sampleCount)
    for i in 0..<sampleCount {
        let t = Float(i) / 16_000
        samples[i] = 0.4 * sinf(2 * .pi * 220 * t) + 0.25 * cosf(2 * .pi * 660 * t)
    }

    let batchMel = AudioMelSpectrogram()
    let (batchFeat, batchLen, _) = batchMel.computeFlatTransposed(audio: samples)

    let config = Nemotron3Config(
        chunkLen: 16, chunkRightContext: 4, fifoLen: 40, spkcacheUpdatePeriod: 40, modelFileName: "test.mlmodelc"
    )
    var frontend = Nemotron3StreamingFrontend(config: config)
    var streamed = [Float]()
    var offset = 0
    let step = 2_048
    while offset < samples.count {
        let end = min(offset + step, samples.count)
        frontend.append(Array(samples[offset..<end]))
        while let chunk = frontend.nextChunk(final: false) {
            let coreFrames = chunk.length - chunk.leftOffset - chunk.rightOffset
            let start = chunk.leftOffset * config.melFeatures
            streamed.append(contentsOf: chunk.features[start..<(start + coreFrames * config.melFeatures)])
        }
        offset = end
    }
    while let chunk = frontend.nextChunk(final: true) {
        let coreFrames = chunk.length - chunk.leftOffset - chunk.rightOffset
        let start = chunk.leftOffset * config.melFeatures
        streamed.append(contentsOf: chunk.features[start..<(start + coreFrames * config.melFeatures)])
    }

    #expect(frontend.melFramesComputed == batchLen)
    #expect(streamed.count == batchLen * config.melFeatures)
    var maxDiff: Float = 0
    for i in 0..<streamed.count {
        maxDiff = max(maxDiff, abs(streamed[i] - batchFeat[i]))
    }
    #expect(maxDiff < 1e-4)
}

@Test func nemotron3SegmentAccumulatorMatchesBatchAndPreservesOverlap() {
    let frames = 100
    let speakers = 8
    var probs = [Float](repeating: 0, count: frames * speakers)
    // Speaker 0 active [10, 60) -> 0.50 s
    for f in 10..<60 { probs[f * speakers + 0] = 0.9 }
    // Speaker 1 overlaps [30, 80) -> 0.50 s
    for f in 30..<80 { probs[f * speakers + 1] = 0.85 }
    // Speaker 2 brief blip [5, 15) -> 0.10 s (below 0.20 s minDuration, filtered out)
    for f in 5..<15 { probs[f * speakers + 2] = 0.95 }
    // Speaker 3 active through end [75, 100) -> 0.25 s
    for f in 75..<100 { probs[f * speakers + 3] = 0.8 }

    let batch = Nemotron3Diarizer.segments(probabilities: probs, frameCount: frames)

    var accumulator = Nemotron3SegmentAccumulator(numSpeakers: speakers)
    var pos = 0
    for chunkFrames in [17, 29, 31, 23] {
        let slice = Array(probs[(pos * speakers)..<((pos + chunkFrames) * speakers)])
        accumulator.append(probabilities: slice, frameCount: chunkFrames)
        pos += chunkFrames
    }
    let streamed = accumulator.finish()

    #expect(streamed == batch)
    #expect(streamed.count == 3)
    #expect(streamed[0].speakerIndex == 0 && abs(streamed[0].startSeconds - 0.10) < 1e-5 && abs(streamed[0].endSeconds - 0.60) < 1e-5)
    #expect(streamed[1].speakerIndex == 1 && abs(streamed[1].startSeconds - 0.30) < 1e-5 && abs(streamed[1].endSeconds - 0.80) < 1e-5)
    #expect(streamed[2].speakerIndex == 3 && abs(streamed[2].startSeconds - 0.75) < 1e-5 && abs(streamed[2].endSeconds - 1.00) < 1e-5)
}

@Test func meetingTimelineMappingIsolatesTracksAndHandlesCaptureInterruptions() {
    // Track 1 (microphone): two capture segments separated by a 5 s interruption gap on the
    // meeting timeline ([0, 10) and [15, 25)), concatenated with a 1 s silence separator in
    // the Nemotron stream ([0, 10) and [11, 21)).
    let micStreamSegments = [
        Nemotron3Segment(speakerIndex: 0, startSeconds: 1.0, endSeconds: 6.0),
        // Bleeds slightly into the 1 s separator [10, 11); must clip cleanly to segment bounds.
        Nemotron3Segment(speakerIndex: 0, startSeconds: 9.5, endSeconds: 11.4),
        Nemotron3Segment(speakerIndex: 0, startSeconds: 12.0, endSeconds: 17.0),
    ]
    let micPieces: [(meetingStartSeconds: Double, streamStartSeconds: Double, durationSeconds: Double)] = [
        (meetingStartSeconds: 0.0, streamStartSeconds: 0.0, durationSeconds: 10.0),
        (meetingStartSeconds: 15.0, streamStartSeconds: 11.0, durationSeconds: 10.0),
    ]
    let micMapped = MeetingDiarizer.mapStreamSegmentsToMeeting(
        track: .microphone, streamSegments: micStreamSegments, pieces: micPieces
    )

    // Track 2 (call audio): overlaps microphone on [3.0, 7.0) with its own slot 0 and slot 1.
    let callStreamSegments = [
        Nemotron3Segment(speakerIndex: 0, startSeconds: 3.0, endSeconds: 7.0),
        Nemotron3Segment(speakerIndex: 1, startSeconds: 8.0, endSeconds: 14.0),
    ]
    let callPieces: [(meetingStartSeconds: Double, streamStartSeconds: Double, durationSeconds: Double)] = [
        (meetingStartSeconds: 0.0, streamStartSeconds: 0.0, durationSeconds: 20.0),
    ]
    let callMapped = MeetingDiarizer.mapStreamSegmentsToMeeting(
        track: .callAudio, streamSegments: callStreamSegments, pieces: callPieces
    )

    let turns = MeetingDiarizer.assignMeetingSpeakers(micMapped + callMapped)
    #expect(turns.count == 6)

    // Distinct tracks must never share a meeting speaker ID even though both used slot 0.
    let micTurns = turns.filter { $0.track == .microphone }
    let callTurns = turns.filter { $0.track == .callAudio }
    #expect(Set(micTurns.map(\.speaker)) == [1])
    #expect(Set(micTurns.map(\.trackSpeaker)) == [1])
    #expect(Set(callTurns.map(\.speaker)) == [2, 3])
    #expect(Set(callTurns.map(\.trackSpeaker)) == [1, 2])

    // Capture interruption gap [10, 15) must remain clean; segment 2 starts at 15.0.
    let clippedBeforeGap = micTurns.first { abs($0.startSeconds - 9.5) < 1e-4 }
    #expect(clippedBeforeGap != nil)
    #expect(abs((clippedBeforeGap?.endSeconds ?? 0) - 10.0) < 1e-4)

    let afterGap = micTurns.last
    #expect(abs((afterGap?.startSeconds ?? 0) - 16.0) < 1e-4)
    #expect(abs((afterGap?.endSeconds ?? 0) - 21.0) < 1e-4)

    // Overlapping speech between mic [1, 6) and call [3, 7) is preserved.
    let overlappingCall = callTurns.first
    #expect(abs((overlappingCall?.startSeconds ?? 0) - 3.0) < 1e-4)
    #expect(abs((overlappingCall?.endSeconds ?? 0) - 7.0) < 1e-4)
}

@Test func nemotron3StateUpdaterCompressesCacheAndPreservesCapacity() throws {
    let config = Nemotron3Config(
        chunkLen: 4, chunkRightContext: 1, fifoLen: 4, spkcacheLen: 16, spkcacheUpdatePeriod: 4,
        modelFileName: "test.mlmodelc"
    )
    let silEmb = [Float](repeating: 0.25, count: config.preEncoderDims)
    let updater = Nemotron3StateUpdater(config: config, silenceEmbedding: silEmb)
    var state = Nemotron3StreamingState(config: config)

    for stepIdx in 0..<8 {
        let embs = [Float](repeating: Float(stepIdx + 1) * 0.1, count: config.chunkEncFrames * config.preEncoderDims)
        var preds = [Float](repeating: 0.05, count: config.packedFrames * config.numSpeakers)
        let activeSpk = stepIdx % 2
        let validLen = state.spkcacheLength + state.fifoLength + config.chunkEncFrames
        for f in 0..<validLen {
            preds[f * config.numSpeakers + activeSpk] = 0.9
        }
        let hires = [Float](repeating: 0.8, count: config.packedFrames * config.upsampleFactor * config.numSpeakers)
        let res = try updater.update(
            state: &state,
            chunkEmbeddings: embs,
            chunkEncLength: config.chunkEncFrames,
            predictions: preds,
            highResPredictions: hires,
            lc: 0,
            rc: config.chunkRightContext
        )
        #expect(res.frameCount == config.chunkLen * config.upsampleFactor)
        #expect(state.spkcacheLength <= config.spkcacheLen)
        #expect(state.fifoLength <= config.fifoLen)
    }
    #expect(state.spkcacheCompressed)
    #expect(state.spkcacheLength == config.spkcacheLen)
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["BUILDERHELM_INTEGRATION"] == "1"))
func meetingDiarizerMatchesFileAndPCMHandlesDualTrackAndWorksOffline() async throws {
    let compute: ComputeUnits = ProcessInfo.processInfo.environment["BUILDERHELM_TEST_COMPUTE"] == "cpu" ? .cpu : .gpu
    let diarizer = try await MeetingDiarizer.load(computeUnits: compute)
    let file = try #require(Bundle.module.url(forResource: "speech", withExtension: "wav", subdirectory: "Fixtures"))
    let speech = try SpeechRecognizer.loadAudio(file)

    let fromFile = try await diarizer.diarize(file: file)
    let fromSamples = try await diarizer.diarize(samples: speech)
    #expect(!fromFile.isEmpty)
    #expect(fromFile == fromSamples)
    #expect(fromFile.allSatisfy { $0.speaker == 1 && $0.startSeconds >= 0 && $0.endSeconds > $0.startSeconds })

    // Dual-track saved meeting: microphone with a capture interruption gap + overlapping call audio.
    let tracks: [MeetingTrackInput] = [
        MeetingTrackInput(
            track: .microphone,
            segments: [
                MeetingAudioSegment(samples: speech, meetingStartSeconds: 0.0),
                MeetingAudioSegment(samples: speech, meetingStartSeconds: 12.0),
            ]
        ),
        MeetingTrackInput(
            track: .callAudio,
            segments: [
                MeetingAudioSegment(samples: speech, meetingStartSeconds: 2.0),
            ]
        ),
    ]
    let meetingTurns = try await diarizer.diarize(tracks: tracks)
    let micTurns = meetingTurns.filter { $0.track == .microphone }
    let callTurns = meetingTurns.filter { $0.track == .callAudio }
    #expect(!micTurns.isEmpty)
    #expect(!callTurns.isEmpty)
    #expect(Set(micTurns.map(\.speaker)).isDisjoint(with: Set(callTurns.map(\.speaker))))
    // Microphone has speech both before and after the 12.0 s capture restart with stable speaker ID.
    #expect(micTurns.contains { $0.endSeconds <= 6.5 })
    #expect(micTurns.contains { $0.startSeconds >= 12.0 })
    #expect(Set(micTurns.map(\.speaker)).count == 1)
    // Call audio overlaps microphone between 2.0 s and 6.0 s.
    #expect(callTurns.contains { $0.startSeconds < 6.0 && $0.endSeconds > 2.0 })

    // Reopen from cached store with network disabled.
    let offlineStore = ModelStore(
        root: await ModelStore.shared.root,
        baseURL: FileManager.default.temporaryDirectory.appendingPathComponent("unavailable-\(UUID().uuidString)")
    )
    let offlineDiarizer = try await MeetingDiarizer.load(computeUnits: compute, store: offlineStore)
    let offlineTurns = try await offlineDiarizer.diarize(file: file)
    #expect(offlineTurns == fromFile)

    // Empty, silence, and invalid PCM.
    #expect(try await diarizer.diarize(samples: []).isEmpty)
    #expect(try await diarizer.diarize(samples: [Float](repeating: 0, count: 32_000)).isEmpty)
    await #expect(throws: BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")) {
        try await diarizer.diarize(samples: [.nan])
    }
}
