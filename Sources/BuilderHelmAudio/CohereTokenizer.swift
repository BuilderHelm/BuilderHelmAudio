import Foundation

/// Transcript formatting mode supported by Cohere Transcribe 2 models.
public enum CohereTranscriptMode: String, Sendable, Hashable, CaseIterable {
    /// Preserves filler words, hesitations, and spoken phrasing verbatim.
    case verbatim
    /// Produces cleaned dictation text with disfluencies removed.
    case clean
}

/// Parses unmodified upstream `config.json` and `tokenizer.json` for Cohere Transcribe 2 (Nano & 2.0).
struct CohereTokenizer: Sendable {
    static let supportedLanguages: [String] = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
    ]
    static let supportedLanguageSet: Set<String> = Set(supportedLanguages)

    let vocabSize: Int
    let decoderLayers: Int
    let decoderStartTokenID: Int32
    let eosTokenID: Int32
    let startOfContextID: Int32
    let startOfTranscriptID: Int32
    let pncID: Int32
    let verbatimID: Int32
    let cleanID: Int32
    let unklangID: Int32
    let languageTokenIDs: [String: Int32]

    private let idToToken: [String]
    private let specialTokenIDs: Set<Int>
    private let byteTokens: [Int: UInt8]

    private struct ModelConfigJSON: Decodable {
        struct DecoderConfig: Decodable {
            let num_hidden_layers: Int
            let vocab_size: Int
        }
        let decoder_config: DecoderConfig
        let vocab_size: Int
        let eos_token_id: Int
        let decoder_start_token_id: Int
    }

    private struct TokenizerJSON: Decodable {
        struct AddedToken: Decodable {
            let id: Int
            let content: String
            let special: Bool
        }
        struct ModelSection: Decodable {
            let vocab: [String: Int]
        }
        let added_tokens: [AddedToken]
        let model: ModelSection
    }

    init(directory: URL) throws {
        let configURL = directory.appendingPathComponent("config.json")
        let tokenizerURL = directory.appendingPathComponent("tokenizer.json")
        let config: ModelConfigJSON
        let tok: TokenizerJSON
        do {
            config = try JSONDecoder().decode(ModelConfigJSON.self, from: Data(contentsOf: configURL))
            tok = try JSONDecoder().decode(TokenizerJSON.self, from: Data(contentsOf: tokenizerURL))
        } catch {
            throw BuilderHelmAudioError.modelLoadFailed("Failed to decode Cohere config/tokenizer: \(error)")
        }

        let vocabSize = config.vocab_size
        guard vocabSize > 0, config.decoder_config.vocab_size == vocabSize,
              config.decoder_config.num_hidden_layers > 0 else {
            throw BuilderHelmAudioError.invalidModelConfiguration("Invalid Cohere decoder config")
        }

        var pieces = [String](repeating: "", count: vocabSize)
        var tokenToID: [String: Int] = [:]
        tokenToID.reserveCapacity(vocabSize)
        for (token, id) in tok.model.vocab where id >= 0 && id < vocabSize {
            pieces[id] = token
            tokenToID[token] = id
        }

        var specials: Set<Int> = []
        for added in tok.added_tokens where added.id >= 0 && added.id < vocabSize {
            pieces[added.id] = added.content
            tokenToID[added.content] = added.id
            if added.special {
                specials.insert(added.id)
            }
        }
        // Always treat EOS and decoder start as special when decoding text.
        specials.insert(config.eos_token_id)

        var bytes: [Int: UInt8] = [:]
        for (id, piece) in pieces.enumerated() {
            if piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">") {
                let hex = piece.dropFirst(3).dropLast(1)
                if let value = UInt8(hex, radix: 16) {
                    bytes[id] = value
                }
            }
        }

        func requireToken(_ name: String) throws -> Int32 {
            guard let id = tokenToID[name] else {
                throw BuilderHelmAudioError.invalidModelConfiguration("Missing required Cohere token \(name)")
            }
            return Int32(id)
        }

        var langIDs: [String: Int32] = [:]
        for code in Self.supportedLanguages {
            langIDs[code] = try requireToken("<|\(code)|>")
        }

        self.vocabSize = vocabSize
        self.decoderLayers = config.decoder_config.num_hidden_layers
        self.decoderStartTokenID = Int32(config.decoder_start_token_id)
        self.eosTokenID = Int32(config.eos_token_id)
        self.startOfContextID = try requireToken("<|startofcontext|>")
        self.startOfTranscriptID = try requireToken("<|startoftranscript|>")
        self.pncID = try requireToken("<|pnc|>")
        self.verbatimID = try requireToken("<|verbatim|>")
        self.cleanID = try requireToken("<|clean|>")
        self.unklangID = try requireToken("<|unklang|>")
        self.languageTokenIDs = langIDs
        self.idToToken = pieces
        self.specialTokenIDs = specials
        self.byteTokens = bytes
    }

    /// Builds the exact 6-token decoder prompt matching `CohereAsrV2Processor.apply_transcription_request`.
    /// Pass `language: nil` for automatic language detection (`<|unklang|>`).
    func prompt(language: String?, mode: CohereTranscriptMode) throws -> [Int32] {
        let langID: Int32
        if let raw = language?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !raw.isEmpty, raw != "auto" {
            let normalized = raw.split(separator: "-").first.map(String.init) ?? raw
            guard let id = languageTokenIDs[normalized] else {
                throw BuilderHelmAudioError.invalidModelConfiguration(
                    "Unsupported Cohere language '\(raw)'. Supported: \(Self.supportedLanguages.joined(separator: ", "))"
                )
            }
            langID = id
        } else {
            langID = unklangID
        }
        let modeID = mode == .verbatim ? verbatimID : cleanID
        return [decoderStartTokenID, startOfContextID, startOfTranscriptID, pncID, modeID, langID]
    }

    /// Decodes generated token IDs matching Hugging Face's SentencePiece-style BPE + ByteFallback decoder:
    /// `Replace("▁" -> " ") -> ByteFallback -> Fuse -> Strip(" ", start: 1, stop: 0)`.
    func decode(_ tokenIDs: [Int32], skipSpecialTokens: Bool = true) -> String {
        var output = ""
        var pendingBytes: [UInt8] = []

        func flushBytes() {
            if !pendingBytes.isEmpty {
                output.append(String(decoding: pendingBytes, as: UTF8.self))
                pendingBytes.removeAll(keepingCapacity: true)
            }
        }

        for rawID in tokenIDs {
            let id = Int(rawID)
            guard id >= 0 && id < idToToken.count else { continue }
            if skipSpecialTokens && specialTokenIDs.contains(id) {
                continue
            }
            if let byte = byteTokens[id] {
                pendingBytes.append(byte)
            } else {
                flushBytes()
                let piece = idToToken[id].replacingOccurrences(of: "\u{2581}", with: " ")
                output.append(piece)
            }
        }
        flushBytes()

        if output.hasPrefix(" ") {
            output.removeFirst()
        }
        return output
    }
}
