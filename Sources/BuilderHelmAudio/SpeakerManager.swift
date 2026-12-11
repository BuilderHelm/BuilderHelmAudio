import Accelerate
import Foundation

/// A persistent enrolled speaker profile with a normalized voiceprint embedding (e.g. 256-dim WeSpeaker).
public struct KnownSpeaker: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public var name: String
    public var embedding: [Float]
    public var sampleCount: Int
    public var updatedAt: Date

    public init(
        id: String = UUID().uuidString,
        name: String,
        embedding: [Float],
        sampleCount: Int = 1,
        updatedAt: Date = Date()
    ) {
        self.id = id
        self.name = name
        self.embedding = SpeakerManager.l2Normalize(embedding)
        self.sampleCount = max(1, sampleCount)
        self.updatedAt = updatedAt
    }
}

/// Result of matching a speaker embedding against enrolled `KnownSpeaker` profiles.
public struct SpeakerMatch: Equatable, Sendable {
    public let speakerID: String
    public let name: String
    /// Cosine similarity in `[-1, 1]` (higher is closer).
    public let similarity: Float
    /// Cosine distance `1 - similarity` in `[0, 2]` (lower is closer).
    public let distance: Float

    public init(speakerID: String, name: String, similarity: Float) {
        self.speakerID = speakerID
        self.name = name
        self.similarity = similarity
        self.distance = 1.0 - similarity
    }
}

/// A diarized turn resolved against known enrolled speakers (when matched) or left recording-local.
public struct NamedSpeakerTurn: Equatable, Sendable {
    public let speaker: Int
    public let knownSpeakerID: String?
    public let knownSpeakerName: String?
    public let similarity: Float?
    public let startSeconds: Double
    public let endSeconds: Double

    public init(
        speaker: Int,
        knownSpeakerID: String?,
        knownSpeakerName: String?,
        similarity: Float?,
        startSeconds: Double,
        endSeconds: Double
    ) {
        self.speaker = speaker
        self.knownSpeakerID = knownSpeakerID
        self.knownSpeakerName = knownSpeakerName
        self.similarity = similarity
        self.startSeconds = startSeconds
        self.endSeconds = endSeconds
    }
}

/// Manages persistent speaker voiceprint profiles across meetings.
public actor SpeakerManager {
    private var profiles: [String: KnownSpeaker] = [:]
    /// Default cosine distance threshold (`<= 0.45` corresponds to cosine similarity `>= 0.55`).
    public var defaultDistanceThreshold: Float

    public init(
        speakers: [KnownSpeaker] = [],
        defaultDistanceThreshold: Float = 0.45
    ) {
        self.defaultDistanceThreshold = defaultDistanceThreshold
        for s in speakers {
            self.profiles[s.id] = s
        }
    }

    public var speakerCount: Int { profiles.count }

    public func allSpeakers() -> [KnownSpeaker] {
        profiles.values.sorted { ($0.name, $0.id) < ($1.name, $1.id) }
    }

    public func speaker(id: String) -> KnownSpeaker? {
        profiles[id]
    }

    /// Enrolls or replaces a known speaker voiceprint.
    @discardableResult
    public func enroll(id: String = UUID().uuidString, name: String, embedding: [Float]) -> KnownSpeaker {
        let profile = KnownSpeaker(id: id, name: name, embedding: embedding)
        profiles[id] = profile
        return profile
    }

    /// Updates an enrolled speaker's centroid via exponential / weighted running mean.
    @discardableResult
    public func update(id: String, embedding: [Float], weight: Float? = nil) -> KnownSpeaker? {
        guard var profile = profiles[id], profile.embedding.count == embedding.count, !embedding.isEmpty else {
            return nil
        }
        let normalizedNew = Self.l2Normalize(embedding)
        let alpha = weight ?? (1.0 / Float(profile.sampleCount + 1))
        let clampedAlpha = max(0.01, min(1.0, alpha))
        var blended = [Float](repeating: 0, count: embedding.count)
        for i in 0..<embedding.count {
            blended[i] = (1.0 - clampedAlpha) * profile.embedding[i] + clampedAlpha * normalizedNew[i]
        }
        profile.embedding = Self.l2Normalize(blended)
        profile.sampleCount += 1
        profile.updatedAt = Date()
        profiles[id] = profile
        return profile
    }

    /// Renames an enrolled speaker.
    @discardableResult
    public func rename(id: String, to newName: String) -> KnownSpeaker? {
        guard var profile = profiles[id] else { return nil }
        profile.name = newName
        profile.updatedAt = Date()
        profiles[id] = profile
        return profile
    }

    /// Merges `sourceID` into `targetID` using sample-count-weighted centroid averaging and removes `sourceID`.
    @discardableResult
    public func merge(sourceID: String, into targetID: String) -> KnownSpeaker? {
        guard sourceID != targetID,
              let source = profiles[sourceID],
              var target = profiles[targetID],
              source.embedding.count == target.embedding.count else {
            return nil
        }
        let total = Float(source.sampleCount + target.sampleCount)
        let wSrc = Float(source.sampleCount) / total
        let wTgt = Float(target.sampleCount) / total
        var merged = [Float](repeating: 0, count: target.embedding.count)
        for i in 0..<target.embedding.count {
            merged[i] = wTgt * target.embedding[i] + wSrc * source.embedding[i]
        }
        target.embedding = Self.l2Normalize(merged)
        target.sampleCount += source.sampleCount
        target.updatedAt = Date()
        profiles[targetID] = target
        profiles.removeValue(forKey: sourceID)
        return target
    }

    /// Removes an enrolled speaker profile.
    public func remove(id: String) {
        profiles.removeValue(forKey: id)
    }

    /// Clears all enrolled speakers.
    public func reset() {
        profiles.removeAll()
    }

    /// Finds the closest enrolled speaker within `distanceThreshold` (cosine distance = `1 - cosineSimilarity`).
    public func match(
        embedding: [Float],
        distanceThreshold: Float? = nil
    ) -> SpeakerMatch? {
        guard !profiles.isEmpty, !embedding.isEmpty else { return nil }
        let threshold = distanceThreshold ?? defaultDistanceThreshold
        let query = Self.l2Normalize(embedding)
        var best: SpeakerMatch? = nil
        for profile in profiles.values where profile.embedding.count == query.count {
            let sim = Self.cosineSimilarity(query, profile.embedding)
            let dist = 1.0 - sim
            if dist <= threshold {
                if let current = best {
                    if sim > current.similarity {
                        best = SpeakerMatch(speakerID: profile.id, name: profile.name, similarity: sim)
                    }
                } else {
                    best = SpeakerMatch(speakerID: profile.id, name: profile.name, similarity: sim)
                }
            }
        }
        return best
    }

    /// Assigns known speakers 1-to-1 (highest similarity first, no duplicate assignments within one recording)
    /// to an `OfflineDiarizationResult`, returning `NamedSpeakerTurn`s.
    public func assignSpeakers(
        to result: OfflineDiarizationResult,
        distanceThreshold: Float? = nil,
        updateMatchedProfiles: Bool = false
    ) -> [NamedSpeakerTurn] {
        let threshold = distanceThreshold ?? defaultDistanceThreshold
        var candidates: [(localSpeaker: Int, profileID: String, name: String, similarity: Float)] = []
        for (localSpeaker, rawEmb) in result.speakerEmbeddings where !rawEmb.isEmpty {
            let query = Self.l2Normalize(rawEmb)
            for profile in profiles.values where profile.embedding.count == query.count {
                let sim = Self.cosineSimilarity(query, profile.embedding)
                if (1.0 - sim) <= threshold {
                    candidates.append((localSpeaker, profile.id, profile.name, sim))
                }
            }
        }
        candidates.sort { $0.similarity > $1.similarity }

        var matchedByLocal: [Int: SpeakerMatch] = [:]
        var usedProfiles: Set<String> = []
        for c in candidates {
            guard matchedByLocal[c.localSpeaker] == nil, !usedProfiles.contains(c.profileID) else { continue }
            matchedByLocal[c.localSpeaker] = SpeakerMatch(
                speakerID: c.profileID, name: c.name, similarity: c.similarity
            )
            usedProfiles.insert(c.profileID)
            if updateMatchedProfiles, let emb = result.speakerEmbeddings[c.localSpeaker] {
                _ = update(id: c.profileID, embedding: emb)
            }
        }

        return result.turns.map { turn in
            let m = matchedByLocal[turn.speaker]
            return NamedSpeakerTurn(
                speaker: turn.speaker,
                knownSpeakerID: m?.speakerID,
                knownSpeakerName: m?.name,
                similarity: m?.similarity,
                startSeconds: turn.startSeconds,
                endSeconds: turn.endSeconds
            )
        }
    }

    /// Persists all enrolled speakers as JSON.
    public func save(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(allSpeakers())
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    /// Loads enrolled speakers from a previously saved JSON file.
    public func load(from url: URL) throws {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let list = try decoder.decode([KnownSpeaker].self, from: Data(contentsOf: url))
        profiles = Dictionary(uniqueKeysWithValues: list.map { ($0.id, $0) })
    }

    public static func l2Normalize(_ vector: [Float]) -> [Float] {
        guard !vector.isEmpty else { return [] }
        var sumSq: Float = 0
        vDSP_svesq(vector, 1, &sumSq, vDSP_Length(vector.count))
        guard sumSq > 1e-12 else { return vector }
        var invNorm = 1.0 / sqrtf(sumSq)
        var out = [Float](repeating: 0, count: vector.count)
        vDSP_vsmul(vector, 1, &invNorm, &out, 1, vDSP_Length(vector.count))
        return out
    }

    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var dot: Float = 0
        vDSP_dotpr(a, 1, b, 1, &dot, vDSP_Length(a.count))
        return max(-1.0, min(1.0, dot))
    }
}
