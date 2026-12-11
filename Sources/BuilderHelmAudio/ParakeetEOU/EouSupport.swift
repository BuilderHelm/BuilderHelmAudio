// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

import Foundation

/// Audio shifted out of the streaming buffer since the EOU debounce anchor.
struct EouReplayTail: Equatable, Sendable {
    private(set) var samples: [Float] = []
    var chunkCount: Int { shiftLengths.count }

    private var shiftLengths: [Int] = []
    private let maxSamples: Int

    init(maxSamples: Int) {
        self.maxSamples = maxSamples
    }

    mutating func record(_ shifted: ArraySlice<Float>) {
        samples.append(contentsOf: shifted)
        shiftLengths.append(shifted.count)
        while samples.count > maxSamples, let oldest = shiftLengths.first {
            samples.removeFirst(oldest)
            shiftLengths.removeFirst()
        }
    }

    mutating func take() -> (samples: [Float], chunkCount: Int) {
        let taken = (samples: samples, chunkCount: chunkCount)
        clear()
        return taken
    }

    mutating func clear() {
        samples.removeAll()
        shiftLengths.removeAll()
    }
}

struct EouTokenizer: Sendable {
    private let idToToken: [Int: String]

    init(vocabURL: URL) throws {
        let data = try Data(contentsOf: vocabURL)
        guard let json = try JSONSerialization.jsonObject(with: data, options: []) as? [String: String] else {
            throw BuilderHelmAudioError.modelLoadFailed("Invalid vocab.json format at \(vocabURL.path)")
        }
        var map: [Int: String] = [:]
        map.reserveCapacity(json.count)
        for (key, value) in json {
            if let id = Int(key) {
                map[id] = value
            }
        }
        self.idToToken = map
    }

    func rawToken(for id: Int) -> String? {
        idToToken[id]
    }

    func decode(ids: [Int]) -> String {
        var text = ""
        for id in ids {
            if let token = idToToken[id] {
                text += token
            }
        }
        return text
            .replacingOccurrences(of: "\u{2581}", with: " ")
            .trimmingCharacters(in: .whitespaces)
    }
}
