import Foundation

/// Search-time score for user phrases. Each phrase is credited at most once,
/// and credit for an abandoned prefix disappears when the path diverges.
struct PhraseBoost {
    struct State {
        var active: [Int] = []
        var completed: Set<Int> = []
    }

    private struct Node {
        var transitions: [Int: Int] = [:]
        var terminal: Int?
        var progress: [Int: Float] = [:]
    }

    struct Vocabulary {
        var ids: [String: [Int]] = [:]
        var boundaries: Set<Int> = []

        init(pieces: [String]) {
            for (id, piece) in pieces.enumerated() where id > 0 && !piece.isEmpty {
                let normalized = PhraseBoost.normalize(piece)
                ids[normalized, default: []].append(id)
                if let first = normalized.first,
                   first == "▁" || (first.isPunctuation && first != "'" && first != "-") {
                    boundaries.insert(id)
                }
            }
        }
    }

    private let vocabulary: Vocabulary
    private var nodes = [Node()]
    private let strength: Float
    let maxTokenGap: Float = 6

    private static func normalize(_ text: String) -> String {
        text.precomposedStringWithCanonicalMapping.lowercased()
            .replacingOccurrences(of: "’", with: "'")
    }

    init(phrases: [String], vocabulary: Vocabulary, strength: Float) {
        self.vocabulary = vocabulary
        self.strength = strength
        let surfaces = Set(phrases.map {
            "▁" + Self.normalize($0).split(whereSeparator: \.isWhitespace).joined(separator: "▁")
        }).filter { $0 != "▁" }.sorted()

        // Build a character trie, then collapse paths into actual SentencePiece
        // transitions to admit multiple tokenizations of the same spelling.
        var children = [[Character: Int]()]
        for (id, surface) in surfaces.enumerated() {
            var node = 0
            let length = surface.count
            for (offset, char) in surface.enumerated() {
                if let existing = children[node][char] {
                    node = existing
                } else {
                    let child = nodes.count
                    children[node][char] = child
                    children.append([:])
                    nodes.append(Node())
                    node = child
                }
                let fraction = Float(offset + 1) / Float(length)
                nodes[node].progress[id] = 0.35 + 0.65 * fraction
            }
            nodes[node].terminal = id
        }

        func collect(_ origin: Int, _ current: Int, _ surface: String) {
            for (character, child) in children[current] {
                let next = surface + String(character)
                for id in vocabulary.ids[next] ?? [] {
                    nodes[origin].transitions[id] = child
                }
                collect(origin, child, next)
            }
        }
        for node in nodes.indices {
            collect(node, node, "")
        }
    }

    func extraTokens(_ state: State) -> Set<Int> {
        var ids = Set<Int>()
        for node in [0] + state.active {
            for (token, target) in nodes[node].transitions
                where nodes[target].progress.keys.contains(where: { !state.completed.contains($0) }) {
                ids.insert(token)
            }
        }
        return ids
    }

    func advance(_ state: State, token: Int) -> State {
        var next = state
        next.active = []
        if vocabulary.boundaries.contains(token) {
            for node in state.active {
                if let term = nodes[node].terminal { next.completed.insert(term) }
            }
        }
        for node in [0] + state.active {
            guard let target = nodes[node].transitions[token], !next.active.contains(target),
                  nodes[target].progress.keys.contains(where: { !next.completed.contains($0) }) else { continue }
            next.active.append(target)
        }
        return next
    }

    func credit(_ state: State, final: Bool = false) -> Float {
        if final {
            let terminals = state.active.compactMap { nodes[$0].terminal }
            return strength * Float(state.completed.union(terminals).count)
        }
        var partial: Float = 0
        for node in state.active {
            for (term, progress) in nodes[node].progress where !state.completed.contains(term) {
                partial = max(partial, progress)
            }
        }
        return strength * (Float(state.completed.count) + partial)
    }
}
