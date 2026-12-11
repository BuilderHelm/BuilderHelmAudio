// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

import Foundation

/// Represents a segment of speech from a specific speaker with timing information
/// This is used for diarization results - "who spoke when"
/// For speaker profiles, see Speaker struct in SpeakerTypes.swift
struct TimedSpeakerSegment: Sendable, Identifiable {
    let id = UUID()
    let speakerId: String
    let embedding: [Float]
    let startTimeSeconds: Float
    let endTimeSeconds: Float
    let qualityScore: Float

    var durationSeconds: Float {
        endTimeSeconds - startTimeSeconds
    }

    init(
        speakerId: String, embedding: [Float], startTimeSeconds: Float, endTimeSeconds: Float,
        qualityScore: Float
    ) {
        self.speakerId = speakerId
        self.embedding = embedding
        self.startTimeSeconds = startTimeSeconds
        self.endTimeSeconds = endTimeSeconds
        self.qualityScore = qualityScore
    }
}
