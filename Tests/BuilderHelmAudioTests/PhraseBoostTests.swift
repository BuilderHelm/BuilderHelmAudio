import Testing
@testable import ParakeetRuntime

@Test func phraseBoostCreditsCompletedPhraseOnceAndDropsAbandonedPrefixes() {
    let pieces = ["<unk>", "▁zen", "voice", "▁other", "▁hello"]
    let vocab = PhraseBoost.Vocabulary(pieces: pieces)
    let boost = PhraseBoost(phrases: ["ZenVoice"], vocabulary: vocab, strength: 2.0)

    let start = PhraseBoost.State()
    #expect(boost.extraTokens(start) == [1])
    #expect(boost.credit(start) == 0)

    let partial = boost.advance(start, token: 1) // "▁zen"
    #expect(boost.credit(partial) > 0 && boost.credit(partial) < 2.0)
    #expect(boost.extraTokens(partial).contains(2))

    // Diverging drops partial credit.
    let diverged = boost.advance(partial, token: 3)
    #expect(boost.credit(diverged) == 0)

    // Completing "▁zen" + "voice" grants full credit at end or next boundary, at most once.
    let matched = boost.advance(partial, token: 2)
    #expect(boost.credit(matched, final: true) == 2.0)
    let afterBoundary = boost.advance(matched, token: 4) // "▁hello"
    #expect(boost.credit(afterBoundary) == 2.0)
    let repeated = boost.advance(boost.advance(afterBoundary, token: 1), token: 2)
    #expect(boost.credit(repeated, final: true) == 2.0)
}
