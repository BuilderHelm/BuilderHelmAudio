import CoreML
import Foundation
import ParakeetRuntime

/// Local, whole-clip inference with the BuilderHelm Indic-Transcribe Flex packages.
public actor IndicTranscribeFlex {
    public enum OutputMode: String, Sendable {
        case native, mixed, romanized
    }

    public struct Transcript: Sendable {
        public let text: String
        public let language: String
    }

    public enum InferenceError: Error {
        case invalidAudioLength
        case invalidAudioSamples
        case unsupportedLanguage(String)
        case invalidTokenizer
        case invalidModelOutput(String)
        case tokenLimitReached
    }

    public struct Tokenizer: Decodable, Sendable {
        public let pieces: [String]
        public let prompts: [String: [String: [Int32]]]
        public let endTokenIDs: Set<Int>
        public let languageDetectionPrefix: [Int32]
        public let languageTokenIDs: [String: Int]

        public func text(for ids: some Sequence<Int32>) -> String {
            ids.map { pieces[Int($0)] }.joined().replacingOccurrences(of: "▁", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }

        public func detectedLanguage(hints: Set<String>, score: (Int) -> Float) throws -> String {
            let scores = languageTokenIDs.filter { $0.key != "bgc" && $0.key != "bhb" }
                .map { (language: $0.key, token: $0.value, score: score($0.value)) }
            let ranked = scores.sorted { $0.score == $1.score ? $0.token < $1.token : $0.score > $1.score }
                .map(\.language)
            guard !ranked.isEmpty else { throw InferenceError.invalidModelOutput("language") }
            return IndicTranscribeFlex.resolveDetectedLanguage(ranked: ranked, hints: hints)
        }
    }

    public struct EncodedAudio: Sendable {
        public let values: [Float16]
        public let shape: [Int]
    }

    private let frontend: MLModel
    private let encoder: MLModel
    private var decoder: MLModel?
    private let loadDecoder: () throws -> MLModel
    private let usesCachedDecoder: Bool
    public nonisolated let tokenizer: Tokenizer

    /// - Parameters:
    ///   - compiledModelsDirectory: where each `.mlpackage` is compiled once and reused. Without
    ///     it every load compiles about 2.4 GB of packages into a temporary folder again.
    ///   - manifest: directory-relative path → SHA-256 for every package file. With a cache, the
    ///     files are checked against it (only re-hashed when they change) and it names the
    ///     compiled entries without reading the packages.
    public init(
        modelDirectory: URL,
        useCachedDecoder: Bool = false,
        compiledModelsDirectory: URL? = nil,
        manifest: [String: String]? = nil,
        deferDecoderLoad: Bool = false
    ) throws {
        if let cache = compiledModelsDirectory, let manifest {
            try ParakeetTdtV3.verify(manifest, in: modelDirectory, cache: cache)
        }
        let tokenizerURL = modelDirectory.appendingPathComponent("tokenizer.json")
        let metadata = try JSONDecoder().decode(Tokenizer.self, from: Data(contentsOf: tokenizerURL))
        let tokenIndices = metadata.pieces.indices
        let modes: Set<String> = ["native", "mixed", "romanized"]
        let validPrompts = metadata.prompts.values.allSatisfy { languagePrompts in
            Set(languagePrompts.keys) == modes && languagePrompts.values.allSatisfy { prompt in
                prompt.count == 10 && prompt.allSatisfy { tokenIndices.contains(Int($0)) }
            }
        }
        guard metadata.pieces.count == 7_152,
              !metadata.endTokenIDs.isEmpty, metadata.endTokenIDs.allSatisfy(tokenIndices.contains),
              metadata.languageDetectionPrefix.count == 3,
              metadata.languageDetectionPrefix.allSatisfy({ tokenIndices.contains(Int($0)) }),
              metadata.languageTokenIDs.count == 27,
              Set(metadata.languageTokenIDs.keys) == Set(metadata.prompts.keys),
              metadata.languageTokenIDs.values.allSatisfy(tokenIndices.contains),
              validPrompts else {
            throw InferenceError.invalidTokenizer
        }
        tokenizer = metadata
        func load(_ name: String, _ units: MLComputeUnits) throws -> MLModel {
            try Self.load(name, from: modelDirectory, units: units, cache: compiledModelsDirectory, manifest: manifest)
        }
        frontend = try load("frontend", .cpuOnly)
        encoder = try load("encoder", Self.encoderComputeUnits)
        usesCachedDecoder = useCachedDecoder
        let decoderName = useCachedDecoder ? "decoder_cached" : "decoder"
        loadDecoder = { try load(decoderName, .cpuAndGPU) }
        decoder = deferDecoderLoad ? nil : try load(decoderName, .cpuAndGPU)
    }

    private static var encoderComputeUnits: MLComputeUnits {
        #if os(macOS)
        // The macOS 27 GPU backend can abort on the encoder's dynamic reshape.
        if #available(macOS 27, *) {
            return .cpuOnly
        }
        #endif
        return .cpuAndGPU
    }

    public var supportedLanguages: [String] { tokenizer.prompts.keys.sorted() }

    /// Reads a whole clip using the SDK's shared 16 kHz mono audio conversion.
    public func transcribe(
        file: URL,
        language: String? = nil,
        mode: OutputMode = .native
    ) throws -> Transcript {
        try Task.checkCancellation()
        let reader = try ParakeetAudio.read(file, maximumSamples: 480_001)
        return try transcribe(samples: reader, language: language, mode: mode)
    }

    /// Accepts mono 16 kHz samples, up to 30 seconds. Omit language for detection.
    ///
    /// `languageHints` are languages the speaker is known to use, such as the device's
    /// preferred languages and keyboards. Detection cannot separate Hindi from Urdu, or
    /// reliably from Bhojpuri, Maithili and Chhattisgarhi, so a hint decides between them.
    public func transcribe(
        samples: [Float],
        language: String? = nil,
        mode: OutputMode = .native,
        languageHints: Set<String> = []
    ) throws -> Transcript {
        if let language, tokenizer.prompts[language] == nil {
            throw InferenceError.unsupportedLanguage(language)
        }
        let states = try encodeStates(samples)
        if decoder == nil {
            decoder = try loadDecoder()
        }
        let selected: String
        if let language {
            selected = language
        } else {
            selected = try detectLanguage(states, hints: languageHints)
        }
        guard var ids = tokenizer.prompts[selected]?[mode.rawValue] else {
            throw InferenceError.unsupportedLanguage(selected)
        }
        let promptCount = ids.count
        let state = usesCachedDecoder ? decoder?.makeState() : nil
        for step in 0..<512 {
            try Task.checkCancellation()
            let logits: MLMultiArray
            if let state, step > 0, let token = ids.last {
                logits = try nextLogits([token], states: states, state: state, offset: ids.count - 1)
            } else {
                logits = try prefill(ids, states: states, state: state)
            }
            let token = Self.greedyToken(logits)
            if tokenizer.endTokenIDs.contains(token) {
                let text = tokenizer.text(for: ids.dropFirst(promptCount))
                return Transcript(text: text, language: selected)
            }
            ids.append(Int32(token))
        }
        throw InferenceError.tokenLimitReached
    }

    public func encode(samples: [Float]) throws -> EncodedAudio {
        let states = try encodeStates(samples)
        let shape = states.shape.map(\.intValue)
        guard shape.count == 3, shape[0] == 1, (1...376).contains(shape[1]), shape[2] == 1024 else {
            throw InferenceError.invalidModelOutput("encoder_states")
        }
        let strides = states.strides.map(\.intValue)
        func copy<T>(_ buffer: UnsafeBufferPointer<T>, convert: (T) -> Float16) -> [Float16] {
            (0..<shape[1]).flatMap { row in
                (0..<shape[2]).map { column in convert(buffer[row * strides[1] + column * strides[2]]) }
            }
        }
        let values: [Float16]
        switch states.dataType {
        case .float16:
            values = states.withUnsafeBufferPointer(ofType: Float16.self) { copy($0, convert: { $0 }) }
        case .float32:
            values = states.withUnsafeBufferPointer(ofType: Float.self) { copy($0, convert: Float16.init) }
        default:
            throw InferenceError.invalidModelOutput("encoder_states")
        }
        return EncodedAudio(values: values, shape: shape)
    }

    private func encodeStates(_ samples: [Float]) throws -> MLMultiArray {
        guard (1...480_000).contains(samples.count) else { throw InferenceError.invalidAudioLength }
        guard samples.allSatisfy(\.isFinite) else { throw InferenceError.invalidAudioSamples }
        try Task.checkCancellation()
        let padding = max(0, 16_000 - samples.count)
        let left = Int((Double(padding) / 2).rounded(.toNearestOrEven))
        let audio = try MLMultiArray(shape: [1, NSNumber(value: samples.count + padding)], dataType: .float32)
        audio.withUnsafeMutableBufferPointer(ofType: Float.self) { destination, _ in
            guard let address = destination.baseAddress else { return }
            address.update(repeating: 0, count: left)
            samples.withUnsafeBufferPointer { source in
                if let base = source.baseAddress {
                    address.advanced(by: left).update(from: base, count: source.count)
                }
            }
            address.advanced(by: left + samples.count).update(repeating: 0, count: padding - left)
        }
        let features = try Self.predict(frontend, ["audio": audio], output: "features")
        try Task.checkCancellation()
        return try Self.predict(encoder, ["features": features], output: "encoder_states")
    }

    /// The decoder returns a vocabulary vector with leading singleton axes.
    /// Read it directly to avoid boxing every logit in an NSNumber per token.
    private static func greedyToken(_ logits: MLMultiArray) -> Int {
        let vocabularyIsContiguous = zip(logits.shape, logits.strides)
            .allSatisfy { size, stride in size.intValue == 1 || stride.intValue == 1 }
        if vocabularyIsContiguous {
            switch logits.dataType {
            case .float32:
                return logits.withUnsafeBufferPointer(ofType: Float.self) { maxIndex($0, count: logits.count) }
            case .float16:
                return logits.withUnsafeBufferPointer(ofType: Float16.self) { maxIndex($0, count: logits.count) }
            default:
                break
            }
        }
        return (0..<logits.count).max { logits[$0].floatValue < logits[$1].floatValue } ?? 0
    }

    private static func maxIndex<T: BinaryFloatingPoint>(_ values: UnsafeBufferPointer<T>, count: Int) -> Int {
        var best = 0
        for index in 1..<count where values[index] > values[best] {
            best = index
        }
        return best
    }

    /// Bodhan's weakest detections, which a neighbour in this group absorbs: Hindi and Urdu
    /// overlap heavily in speech, and the detector can confuse Hindi with Bhojpuri,
    /// Maithili or Chhattisgarhi.
    private static let confusableLanguages: Set<String> = ["hi", "ur", "bho", "mai", "hne"]

    private func detectLanguage(_ states: MLMultiArray, hints: Set<String>) throws -> String {
        let state = usesCachedDecoder ? decoder?.makeState() : nil
        let logits = try prefill(tokenizer.languageDetectionPrefix, states: states, state: state)
        return try tokenizer.detectedLanguage(hints: hints) { logits[$0].floatValue }
    }

    /// Resolve an ambiguous detection using the user's language and keyboard settings.
    /// Use the Hindi script for ambiguous Hindi–Urdu speech when no hint is available.
    public static func resolveDetectedLanguage(ranked: [String], hints: Set<String>) -> String {
        guard let top = ranked.first else { return "" }
        guard confusableLanguages.contains(top) else { return top }
        if let hinted = ranked.first(where: { confusableLanguages.contains($0) && hints.contains($0) }) {
            return hinted
        }
        return top == "ur" ? "hi" : top
    }

    private func prefill(_ ids: [Int32], states: MLMultiArray, state: MLState?) throws -> MLMultiArray {
        guard let state else { return try nextLogits(ids, states: states) }
        var logits: MLMultiArray?
        for (offset, token) in ids.enumerated() {
            try Task.checkCancellation()
            logits = try nextLogits([token], states: states, state: state, offset: offset)
        }
        guard let logits else { throw InferenceError.invalidTokenizer }
        return logits
    }

    private func nextLogits(
        _ ids: [Int32], states: MLMultiArray, state: MLState? = nil, offset: Int = 0
    ) throws -> MLMultiArray {
        let length = NSNumber(value: ids.count)
        let maskWidth = state == nil ? ids.count : 544
        let tokens = try MLMultiArray(shape: [1, length], dataType: .int32)
        let positions = try MLMultiArray(shape: [1, length], dataType: .int32)
        let mask = try MLMultiArray(shape: [1, 1, length, NSNumber(value: maskWidth)], dataType: .float32)
        for (row, token) in ids.enumerated() {
            tokens[row] = NSNumber(value: token)
            let position = offset + row
            positions[row] = NSNumber(value: position)
        }
        mask.withUnsafeMutableBufferPointer(ofType: Float.self) { values, strides in
            for row in ids.indices {
                for column in 0..<maskWidth {
                    values[row * strides[2] + column * strides[3]] = column > offset + row ? -10_000 : 0
                }
            }
        }
        guard let decoder else { throw InferenceError.invalidModelOutput("decoder") }
        let logits = try Self.predict(
            decoder, ["ids": tokens, "positions": positions, "mask": mask, "encoder_states": states],
            output: "logits", state: state
        )
        guard logits.count == tokenizer.pieces.count else {
            throw InferenceError.invalidModelOutput("logits")
        }
        return logits
    }

    private static func load(
        _ name: String, from directory: URL, units: MLComputeUnits, cache: URL?, manifest: [String: String]?
    ) throws -> MLModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        guard let cache else {
            let compiled = directory.appendingPathComponent("\(name).mlmodelc")
            let url = FileManager.default.fileExists(atPath: compiled.path)
                ? compiled : try MLModel.compileModel(at: directory.appendingPathComponent("\(name).mlpackage"))
            return try MLModel(contentsOf: url, configuration: configuration)
        }
        return try ParakeetTdtCtc110M.withLoadLock(cache) {
            let url = try ParakeetTdtCtc110M.modelURL(
                directory, name, cache: cache, allowBundledCompiled: manifest == nil, manifest: manifest
            )
            return try MLModel(contentsOf: url, configuration: configuration)
        }
    }

    private static func predict(
        _ model: MLModel,
        _ inputs: [String: MLMultiArray],
        output: String,
        state: MLState? = nil
    ) throws -> MLMultiArray {
        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        let result = try state.map { try model.prediction(from: provider, using: $0) }
            ?? model.prediction(from: provider)
        guard let value = result.featureValue(for: output)?.multiArrayValue else {
            throw InferenceError.invalidModelOutput(output)
        }
        return value
    }
}
