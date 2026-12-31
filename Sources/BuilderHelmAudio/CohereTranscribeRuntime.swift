import Accelerate
import CoreML
import CryptoKit
import Foundation
import ParakeetRuntime

/// Core ML runtime for Cohere Transcribe 2 (Nano 450M and 2.0 2.15B).
///
/// Runs the 128-mel 16 kHz frontend in Swift/Accelerate, the 35-second encoder on Core ML
/// (Neural Engine for INT8), and an autoregressive decoder with an n-gram repetition guard and
/// energy-based chunk stitching for audio longer than 35 seconds. Packages that also ship shorter
/// windows run each clip in the smallest one that fits (see `CohereShortWindows`).
final class CohereTranscribeRuntime: AsrRuntime {
    static let windowFrames = CohereMelFrontend.windowFrames // 3500
    static let melBins = CohereMelFrontend.melBins // 128
    static let encoderFrames = (windowFrames + 7) / 8 // 438
    static let hiddenSize = 1_024
    static let kvHeads = 4
    static let headSize = 128
    static let cacheSlots = 512
    /// Upper bound on tokens per audio second before a runaway loop is cut off.
    static let maxTokensPerAudioSecond = 16.0
    static let durationTokenHeadroom = 48
    static let cleanDecoderName = "CleanDecoderINT8"

    let mode: DecodingMode = .tdt
    let capabilities: AsrCapabilities = .cohereTranscribe2
    let keywordSpotter: KeywordSpotter? = nil

    private let frontend = CohereMelFrontend()
    private let tokenizer: CohereTokenizer
    private let encoder: MLModel
    /// One-token decoder with host-managed caches. Nil when the package ships `FastDecoder`.
    private let decoder: MLModel?
    /// Stateful decoder: `prefill` caches cross-attention and runs the prompt, `step` runs one token.
    private let fast: CohereFastDecoder?
    /// Second stateful decoder used only for `.clean`. Nil when one decoder serves both modes.
    private let cleanFast: CohereFastDecoder?
    private let decoderLayers: Int
    /// Shorter windows, loaded in the background. Nil when the package has only the 35 s window.
    private let shortWindows: CohereShortWindows?

    // Scratch MLMultiArrays reused across calls on the recognizer's serial queue.
    private let inputFeaturesArray: MLMultiArray
    private let featureLengthArray: MLMultiArray
    private let tokenIDArray: MLMultiArray
    private let positionIDArray: MLMultiArray
    private let encoderLengthArray: MLMultiArray
    private let keyCacheArray: MLMultiArray
    private let valueCacheArray: MLMultiArray

    init(
        directory: URL,
        model: AsrModel? = nil,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        decoderComputeUnits: MLComputeUnits? = nil,
        cache: URL
    ) throws {
        let tokenizer = try CohereTokenizer(directory: directory)
        self.tokenizer = tokenizer
        self.decoderLayers = tokenizer.decoderLayers

        let manifestHashes: [String: String]? = model.flatMap { descriptor in
            guard !descriptor.files.isEmpty else { return nil }
            return Dictionary(uniqueKeysWithValues: descriptor.files.map { ($0.path, $0.sha256) })
        }

        let encoderName = try Self.resolvePackageName(
            in: directory,
            preferred: ["Encoder", "Transcribe2EncoderINT8", "NanoEncoderINT8", "Transcribe2EncoderFP16", "NanoEncoderFP16"]
        )
        let decoderName = try Self.resolvePackageName(
            in: directory,
            preferred: ["FastDecoderFP16", "FastDecoderINT8", "FastDecoder6Bit", "Decoder", "Transcribe2DecoderFP16", "NanoDecoderFP16"]
        )

        let encoderURL = try Self.compiledModelURL(
            directory: directory, packageName: encoderName, cache: cache, manifestHashes: manifestHashes
        )
        let decoderURL = try Self.compiledModelURL(
            directory: directory, packageName: decoderName, cache: cache, manifestHashes: manifestHashes
        )

        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        self.encoder = try MLModel(contentsOf: encoderURL, configuration: config)
        var shortWindows: CohereShortWindows?
        if decoderName.hasPrefix("FastDecoder") {
            // FP16 is fastest on the CPU, INT8 and 6-bit on the Neural Engine.
            let units = decoderComputeUnits ?? (decoderName.hasSuffix("FP16") && computeUnits == .cpuAndNeuralEngine ? .cpuOnly : computeUnits)
            self.fast = try CohereFastDecoder(url: decoderURL, computeUnits: units)
            var cleanURL: URL?
            if Self.packageExists(Self.cleanDecoderName, in: directory) {
                let url = try Self.compiledModelURL(
                    directory: directory, packageName: Self.cleanDecoderName, cache: cache, manifestHashes: manifestHashes
                )
                self.cleanFast = try CohereFastDecoder(url: url, computeUnits: units)
                cleanURL = url
            } else {
                self.cleanFast = nil
            }
            self.decoder = nil
            let seconds = CohereShortWindows.seconds(in: encoder.modelDescription)
            if !seconds.isEmpty {
                shortWindows = CohereShortWindows(
                    seconds: seconds, encoder: encoderURL, verbatim: decoderURL, clean: cleanURL,
                    encoderUnits: computeUnits, decoderUnits: units
                )
            }
        } else {
            let decoderConfig = MLModelConfiguration()
            decoderConfig.computeUnits = decoderComputeUnits ?? computeUnits
            self.decoder = try MLModel(contentsOf: decoderURL, configuration: decoderConfig)
            self.fast = nil
            self.cleanFast = nil
        }
        self.shortWindows = shortWindows

        let layers = NSNumber(value: tokenizer.decoderLayers)
        self.inputFeaturesArray = try MLMultiArray(
            shape: [1, NSNumber(value: Self.windowFrames), NSNumber(value: Self.melBins)],
            dataType: .float32
        )
        self.featureLengthArray = try MLMultiArray(shape: [1], dataType: .int32)
        self.tokenIDArray = try MLMultiArray(shape: [1, 1], dataType: .int32)
        self.positionIDArray = try MLMultiArray(shape: [1], dataType: .int32)
        self.encoderLengthArray = try MLMultiArray(shape: [1], dataType: .int32)
        self.keyCacheArray = try MLMultiArray(
            shape: [layers, 1, NSNumber(value: Self.kvHeads), NSNumber(value: Self.cacheSlots), NSNumber(value: Self.headSize)],
            dataType: .float32
        )
        self.valueCacheArray = try MLMultiArray(
            shape: [layers, 1, NSNumber(value: Self.kvHeads), NSNumber(value: Self.cacheSlots), NSNumber(value: Self.headSize)],
            dataType: .float32
        )
    }

    func transcribe(file: URL, request: RuntimeRequest) throws -> RuntimeResult {
        try request.cancellation.check()
        let samples: [Float]
        do {
            samples = try ParakeetAudio.read(file)
        } catch {
            throw BuilderHelmAudioError.unsupportedAudio(String(describing: error))
        }
        return try transcribe(samples: samples, language: nil, transcriptMode: .verbatim, cancellation: request.cancellation)
    }

    func transcribe(samples: [Float], request: RuntimeRequest) throws -> RuntimeResult {
        try transcribe(samples: samples, language: nil, transcriptMode: .verbatim, cancellation: request.cancellation)
    }

    func transcribe(
        samples: [Float],
        language: String?,
        transcriptMode: CohereTranscriptMode,
        cancellation: CancellationSignal
    ) throws -> RuntimeResult {
        try cancellation.check()
        guard samples.allSatisfy(\.isFinite) else {
            throw BuilderHelmAudioError.unsupportedAudio("PCM samples must be finite")
        }
        guard !samples.isEmpty else {
            return RuntimeResult(text: "", ctcText: nil, tokens: [], ctcLogProbabilities: nil)
        }

        let prompt = try tokenizer.prompt(language: language, mode: transcriptMode)
        let chunks = CohereMelFrontend.splitChunks(samples)
        var chunkTexts: [String] = []
        chunkTexts.reserveCapacity(chunks.count)

        for chunk in chunks {
            try cancellation.check()
            let text = try transcribeChunk(
                chunk, prompt: prompt, mode: transcriptMode, cancellation: cancellation
            )
            if !text.isEmpty {
                chunkTexts.append(text)
            }
        }

        // After the first result, so background compilation never delays it.
        shortWindows?.start()

        let combined = Self.joinChunkTexts(chunkTexts, language: language)
        return RuntimeResult(text: combined, ctcText: nil, tokens: [], ctcLogProbabilities: nil)
    }

    /// Warms the 35 s window, and with `allWindows` also waits for the shorter ones. Throws if one failed to load.
    func warmUp(allWindows: Bool = false) throws {
        // Run one short silence clip through both encoder and decoder to trigger ANE specialization.
        let silence = [Float](repeating: 0, count: CohereMelFrontend.sampleRate)
        _ = try transcribe(samples: silence, language: "en", transcriptMode: .verbatim, cancellation: CancellationSignal())
        if cleanFast != nil {
            _ = try transcribe(samples: silence, language: "en", transcriptMode: .clean, cancellation: CancellationSignal())
        }
        if allWindows { try shortWindows?.wait() }
    }

    // MARK: - Single-chunk inference

    private func transcribeChunk(
        _ chunk: ArraySlice<Float>,
        prompt: [Int32],
        mode: CohereTranscriptMode,
        cancellation: CancellationSignal
    ) throws -> String {
        let (features, validFrames) = frontend.extractFeatures(samples: chunk, applyDither: true)
        guard validFrames > 0 else { return "" }

        // The smallest loaded window that holds the clip, else the 35 s one.
        let window = shortWindows?.smallest(holding: validFrames)
        let encoder = window?.encoder ?? encoder
        let inputFeaturesArray = window?.input ?? inputFeaturesArray
        let verbatim = window?.verbatim ?? fast, clean = window.map { $0.clean ?? $0.verbatim } ?? cleanFast ?? fast
        let fast = mode == .clean ? clean : verbatim

        // 1. Copy mel features into the window's (1, frames, 128) zero-padded buffer.
        let totalFloats = (window?.frames ?? Self.windowFrames) * Self.melBins
        let featPtr = inputFeaturesArray.dataPointer.assumingMemoryBound(to: Float.self)
        let copyCount = min(features.count, totalFloats)
        features.withUnsafeBufferPointer { src in
            guard let base = src.baseAddress else { return }
            featPtr.update(from: base, count: copyCount)
        }
        if copyCount < totalFloats {
            memset(featPtr.advanced(by: copyCount), 0, (totalFloats - copyCount) * MemoryLayout<Float>.stride)
        }
        featureLengthArray.dataPointer.assumingMemoryBound(to: Int32.self)[0] = Int32(validFrames)

        // 2. Run encoder.
        let encInputs = try MLDictionaryFeatureProvider(dictionary: [
            "input_features": MLFeatureValue(multiArray: inputFeaturesArray),
            "feature_length": MLFeatureValue(multiArray: featureLengthArray),
        ])
        let encOutput = try encoder.prediction(from: encInputs)
        guard let encoderStates = encOutput.featureValue(for: "encoder_hidden_states")?.multiArrayValue else {
            throw BuilderHelmAudioError.modelLoadFailed("Cohere encoder did not return encoder_hidden_states")
        }

        // 3. Prepare decoder KV cache and budgets.
        let validEncoderFrames = min(Self.encoderFrames, (validFrames + 7) / 8)
        guard validEncoderFrames >= 1 else { return "" }
        encoderLengthArray.dataPointer.assumingMemoryBound(to: Int32.self)[0] = Int32(validEncoderFrames)

        if let fast {
            let seconds = Double(chunk.count) / Double(CohereMelFrontend.sampleRate)
            let budget = Self.maxNewTokens(promptCount: prompt.count, audioSeconds: seconds)
            let limit = min(fast.slots - 1, prompt.count + budget)
            var generated: [Int32] = []
            generated.reserveCapacity(min(128, budget))
            var next = try fast.prefill(prompt: prompt, encoderStates: encoderStates, encoderLength: encoderLengthArray)
            // `position` is the slot whose logits produced `next`, matching the one-token loop below.
            var position = prompt.count - 1
            while next != tokenizer.eosTokenID {
                generated.append(next)
                if let repeated = Self.detectedLoop(in: generated) {
                    let trimCount = repeated.period * (repeated.repeats - 1)
                    if trimCount > 0 && trimCount < generated.count { generated.removeLast(trimCount) }
                    break
                }
                position += 1
                guard position < limit else { break }
                if position & 7 == 0 { try cancellation.check() }
                next = try fast.step(token: next, position: position)
            }
            return tokenizer.decode(generated, skipSpecialTokens: true).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard let decoder else { throw BuilderHelmAudioError.modelLoadFailed("Cohere decoder is not loaded") }

        let cacheByteCount = decoderLayers * Self.kvHeads * Self.cacheSlots * Self.headSize * MemoryLayout<Float>.stride
        memset(keyCacheArray.dataPointer, 0, cacheByteCount)
        memset(valueCacheArray.dataPointer, 0, cacheByteCount)

        let chunkSeconds = Double(chunk.count) / Double(CohereMelFrontend.sampleRate)
        let maxNewTokens = Self.maxNewTokens(promptCount: prompt.count, audioSeconds: chunkSeconds)
        let maxTotalPosition = min(Self.cacheSlots - 1, prompt.count + maxNewTokens)

        let tokenPtr = tokenIDArray.dataPointer.assumingMemoryBound(to: Int32.self)
        let posPtr = positionIDArray.dataPointer.assumingMemoryBound(to: Int32.self)

        let decProvider = try MLDictionaryFeatureProvider(dictionary: [
            "token_id": MLFeatureValue(multiArray: tokenIDArray),
            "position_id": MLFeatureValue(multiArray: positionIDArray),
            "encoder_hidden_states": MLFeatureValue(multiArray: encoderStates),
            "encoder_length": MLFeatureValue(multiArray: encoderLengthArray),
            "key_cache": MLFeatureValue(multiArray: keyCacheArray),
            "value_cache": MLFeatureValue(multiArray: valueCacheArray),
        ])

        var generated: [Int32] = []
        generated.reserveCapacity(min(128, maxNewTokens))

        var currentToken = prompt[0]
        for position in 0..<maxTotalPosition {
            if position & 7 == 0 {
                try cancellation.check()
            }
            tokenPtr[0] = currentToken
            posPtr[0] = Int32(position)

            let decOutput = try decoder.prediction(from: decProvider)
            guard let logits = decOutput.featureValue(for: "logits")?.multiArrayValue,
                  let keyUpdate = decOutput.featureValue(for: "key_update")?.multiArrayValue,
                  let valueUpdate = decOutput.featureValue(for: "value_update")?.multiArrayValue else {
                throw BuilderHelmAudioError.modelLoadFailed("Cohere decoder missing required outputs")
            }

            Self.scatterKVUpdate(from: keyUpdate, into: keyCacheArray, position: position, layers: decoderLayers)
            Self.scatterKVUpdate(from: valueUpdate, into: valueCacheArray, position: position, layers: decoderLayers)

            if position + 1 < prompt.count {
                currentToken = prompt[position + 1]
                continue
            }

            let nextToken = try Self.argmaxToken(logits: logits, vocabSize: tokenizer.vocabSize)
            if nextToken == tokenizer.eosTokenID {
                break
            }
            generated.append(nextToken)

            if let repeated = Self.detectedLoop(in: generated) {
                // Trim the redundant repeated cycles, keeping one clean occurrence.
                let trimCount = repeated.period * (repeated.repeats - 1)
                if trimCount > 0 && trimCount < generated.count {
                    generated.removeLast(trimCount)
                }
                break
            }
            currentToken = nextToken
        }

        return tokenizer.decode(generated, skipSpecialTokens: true).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Helpers (exposed internally for unit tests)

    static func maxNewTokens(promptCount: Int, audioSeconds: Double) -> Int {
        let contextRemaining = max(1, cacheSlots - 1 - promptCount)
        let byDuration = Int((max(0.0, audioSeconds) * maxTokensPerAudioSecond).rounded(.up)) + durationTokenHeadroom
        return max(1, min(contextRemaining, byDuration))
    }

    /// Detects a stuck n-gram repetition cycle at the tail of `tokens`:
    /// 8 consecutive copies of a single token, or 4 consecutive copies of a 2–16 token phrase.
    static func detectedLoop(in tokens: [Int32]) -> (period: Int, repeats: Int)? {
        let count = tokens.count
        guard count >= 8 else { return nil }
        for period in 1...16 {
            let repeats = period == 1 ? 8 : 4
            let needed = period * repeats
            guard count >= needed else { continue }
            let cycleStart = count - period
            var matched = true
            for r in 1..<repeats {
                let compareStart = count - period * (r + 1)
                for offset in 0..<period {
                    if tokens[compareStart + offset] != tokens[cycleStart + offset] {
                        matched = false
                        break
                    }
                }
                if !matched { break }
            }
            if matched {
                return (period, repeats)
            }
        }
        return nil
    }

    static func joinChunkTexts(_ chunks: [String], language: String?) -> String {
        guard chunks.count > 1 else { return chunks.first ?? "" }
        let normalizedLang = language?.lowercased().split(separator: "-").first.map(String.init)
        let noSpace: Bool
        if normalizedLang == "zh" || normalizedLang == "ja" {
            noSpace = true
        } else if normalizedLang == nil || normalizedLang == "auto" {
            let joined = chunks.joined()
            noSpace = isMostlyCJKOrKana(joined)
        } else {
            noSpace = false
        }
        return chunks.joined(separator: noSpace ? "" : " ")
    }

    private static func isMostlyCJKOrKana(_ text: String) -> Bool {
        var cjk = 0
        var total = 0
        for scalar in text.unicodeScalars {
            if CharacterSet.whitespacesAndNewlines.contains(scalar) || CharacterSet.punctuationCharacters.contains(scalar) {
                continue
            }
            total += 1
            let v = scalar.value
            if (0x3040...0x30FF).contains(v) || (0x3400...0x4DBF).contains(v) || (0x4E00...0x9FFF).contains(v) {
                cjk += 1
            }
        }
        return total > 0 && cjk * 2 >= total
    }

    private static func argmaxToken(logits: MLMultiArray, vocabSize: Int) throws -> Int32 {
        guard logits.count >= vocabSize else {
            throw BuilderHelmAudioError.modelLoadFailed("Unexpected logits length \(logits.count)")
        }
        let ptr = logits.dataPointer.assumingMemoryBound(to: Float.self)
        var maxVal: Float = -.infinity
        var maxIdx: vDSP_Length = 0
        vDSP_maxvi(ptr, 1, &maxVal, &maxIdx, vDSP_Length(vocabSize))
        guard maxVal.isFinite else {
            throw BuilderHelmAudioError.modelLoadFailed("Non-finite logits returned by Cohere decoder")
        }
        return Int32(maxIdx)
    }

    /// Copies `(L, 1, 4, 1, 128)` update into `(L, 1, 4, 512, 128)` cache at slot `position`.
    private static func scatterKVUpdate(from update: MLMultiArray, into cache: MLMultiArray, position: Int, layers: Int) {
        let src = update.dataPointer.assumingMemoryBound(to: Float.self)
        let dst = cache.dataPointer.assumingMemoryBound(to: Float.self)

        let srcLayerStride = update.strides[0].intValue
        let srcHeadStride = update.strides[2].intValue
        let dstLayerStride = cache.strides[0].intValue
        let dstHeadStride = cache.strides[2].intValue
        let dstPosStride = cache.strides[3].intValue
        let bytesPerHead = headSize * MemoryLayout<Float>.stride

        for layer in 0..<layers {
            let srcLayerBase = layer * srcLayerStride
            let dstLayerBase = layer * dstLayerStride + position * dstPosStride
            for head in 0..<kvHeads {
                let s = src.advanced(by: srcLayerBase + head * srcHeadStride)
                let d = dst.advanced(by: dstLayerBase + head * dstHeadStride)
                memcpy(d, s, bytesPerHead)
            }
        }
    }

    // MARK: - Package resolution & content-hashed persistent .mlmodelc cache

    static func packageExists(_ name: String, in directory: URL) -> Bool {
        ["mlpackage", "mlmodelc"].contains {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent("\(name).\($0)").path)
        }
    }

    private static func resolvePackageName(in directory: URL, preferred: [String]) throws -> String {
        if let name = preferred.first(where: { packageExists($0, in: directory) }) {
            return name
        }
        throw BuilderHelmAudioError.modelLoadFailed(
            "Missing Cohere Core ML package in \(directory.lastPathComponent) (expected one of \(preferred.joined(separator: ", ")))"
        )
    }

    private static func compiledModelURL(
        directory: URL,
        packageName: String,
        cache: URL,
        manifestHashes: [String: String]?
    ) throws -> URL {
        let fm = FileManager.default
        let precompiled = directory.appendingPathComponent("\(packageName).mlmodelc")
        if fm.fileExists(atPath: precompiled.path) {
            return precompiled
        }
        let package = directory.appendingPathComponent("\(packageName).mlpackage")
        guard fm.fileExists(atPath: package.path) else {
            throw BuilderHelmAudioError.modelLoadFailed("Missing \(packageName).mlpackage")
        }

        let hash = try packageHash(package: package, packageName: packageName, manifestHashes: manifestHashes)
        let prefix = "\(packageName)-\(hash)-"
        let entry = cache.appendingPathComponent(prefix + osBuild(), isDirectory: true)
        let cachedURL = entry.appendingPathComponent("\(packageName).mlmodelc")
        if fm.fileExists(atPath: cachedURL.path) {
            return cachedURL
        }

        try fm.createDirectory(at: cache, withIntermediateDirectories: true)
        let staging = cache.appendingPathComponent(".staging-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: staging) }

        let compiled = try MLModel.compileModel(at: package)
        defer { try? fm.removeItem(at: compiled) }
        try fm.moveItem(at: compiled, to: staging.appendingPathComponent("\(packageName).mlmodelc"))
        do {
            try fm.moveItem(at: staging, to: entry)
        } catch where fm.fileExists(atPath: cachedURL.path) {
            // Another process compiled the exact same package concurrently.
        }

        // Remove stale compilations from previous OS builds for the same package hash.
        for old in (try? fm.contentsOfDirectory(atPath: cache.path)) ?? []
        where old.hasPrefix(prefix) && old != entry.lastPathComponent {
            try? fm.removeItem(at: cache.appendingPathComponent(old))
        }
        return cachedURL
    }

    private static func packageHash(package: URL, packageName: String, manifestHashes: [String: String]?) throws -> String {
        let requiredSubpaths = [
            "Data/com.apple.CoreML/model.mlmodel",
            "Data/com.apple.CoreML/weights/weight.bin",
            "Manifest.json",
        ]
        if let manifestHashes {
            var hasher = SHA256()
            var allPresent = true
            for sub in requiredSubpaths {
                let key = "\(packageName).mlpackage/\(sub)"
                guard let digest = manifestHashes[key] else {
                    allPresent = false
                    break
                }
                hasher.update(data: Data("\(sub)\u{0}\(digest)\u{0}".utf8))
            }
            if allPresent {
                return hasher.finalize().prefix(8).map { String(format: "%02x", $0) }.joined()
            }
        }
        // Fallback for local directories without a pinned manifest: hash small metadata + weight size/head/tail.
        var hasher = SHA256()
        for sub in requiredSubpaths {
            let url = package.appendingPathComponent(sub)
            guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                  let size = (attrs[.size] as? NSNumber)?.int64Value else { continue }
            hasher.update(data: Data("\(sub)\u{0}\(size)\u{0}".utf8))
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            if size <= 16 << 20 {
                while try autoreleasepool(invoking: { () throws -> Bool in
                    guard let chunk = try handle.read(upToCount: 4 << 20), !chunk.isEmpty else { return false }
                    hasher.update(data: chunk)
                    return true
                }) {}
            } else if size <= 512 << 20 {
                // Hash decoder-sized weights fully: fine-tunes can differ only in the middle of the file.
                while try autoreleasepool(invoking: { () throws -> Bool in
                    guard let chunk = try handle.read(upToCount: 4 << 20), !chunk.isEmpty else { return false }
                    hasher.update(data: chunk)
                    return true
                }) {}
            } else {
                // Hash first 4 MB and last 4 MB of multi-GB weight files to keep warm launches instant.
                if let head = try handle.read(upToCount: 4 << 20) { hasher.update(data: head) }
                try handle.seek(toOffset: UInt64(size - (4 << 20)))
                if let tail = try handle.read(upToCount: 4 << 20) { hasher.update(data: tail) }
            }
        }
        return hasher.finalize().prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    private static func osBuild() -> String {
        var size = 0
        sysctlbyname("kern.osversion", nil, &size, nil, 0)
        guard size > 0 else { return "unknown" }
        var bytes = [UInt8](repeating: 0, count: size)
        sysctlbyname("kern.osversion", &bytes, &size, nil, 0)
        if let nul = bytes.firstIndex(of: 0) {
            bytes.removeSubrange(nul...)
        }
        let value = String(decoding: bytes, as: UTF8.self).filter { $0.isLetter || $0.isNumber }
        return value.isEmpty ? "unknown" : value
    }
}

/// Multilingual offline speech recognition with Cohere Transcribe 2 (Nano 450M and 2.0 2.15B) on Core ML.
///
/// Supports explicit language selection across all 14 languages, automatic language detection (`language: nil`),
/// `verbatim` and `clean` transcript modes, and automatic chunking for recordings longer than 35 seconds.
public final class CohereTranscribe: @unchecked Sendable {
    public let model: AsrModel?
    public var supportedLanguages: [String] { model?.supportedLanguages ?? CohereTokenizer.supportedLanguages }

    private let runtime: CohereTranscribeRuntime
    private let queue = DispatchQueue(label: "BuilderHelmAudio.CohereTranscribe", qos: .userInitiated, autoreleaseFrequency: .workItem)

    /// Downloads the pinned Cohere Transcribe 2 model if needed, compiles it once to the store's cache, and loads it.
    public static func load(
        _ model: AsrModel = .cohereTranscribe2Nano,
        computeUnits: ComputeUnits = .neuralEngine,
        store: ModelStore = .shared,
        progress: (@Sendable (DownloadProgress) -> Void)? = nil
    ) async throws -> CohereTranscribe {
        try Task.checkCancellation()
        guard model.architecture == .cohereTranscribe2 else {
            throw BuilderHelmAudioError.unsupportedArchitecture(model.architecture.rawValue)
        }
        guard !model.repository.isEmpty else {
            throw BuilderHelmAudioError.invalidModelConfiguration("Local-only models cannot be downloaded; use CohereTranscribe(directory:model:)")
        }
        let directory = try await store.download(model, progress: progress)
        let compiled = store.compiledModelsDirectory
        return try await runOnQueue(.global(qos: .userInitiated)) { _ in
            try CohereTranscribe(directory: directory, model: model, computeUnits: computeUnits, compiledModelsDirectory: compiled)
        }
    }

    /// Loads a Cohere Transcribe 2 folder you manage yourself (for example a local release staging directory).
    public init(
        directory: URL,
        model: AsrModel? = nil,
        computeUnits: ComputeUnits = .neuralEngine,
        decoderComputeUnits: ComputeUnits? = nil,
        compiledModelsDirectory: URL? = nil
    ) throws {
        if let model, model.architecture != .cohereTranscribe2 {
            throw BuilderHelmAudioError.unsupportedArchitecture(model.architecture.rawValue)
        }
        self.model = model
        let cache = compiledModelsDirectory ?? ModelStore.defaultRoot.appendingPathComponent("CompiledModels", isDirectory: true)
        self.runtime = try CohereTranscribeRuntime(directory: directory, model: model, computeUnits: computeUnits.coreML, decoderComputeUnits: decoderComputeUnits?.coreML, cache: cache)
    }

    /// Runs a short warm-up pass so first-time Neural Engine compilation happens up front.
    ///
    /// Models with shorter windows can transcribe as soon as this returns, and get faster on clips up to
    /// 20 seconds once those windows finish loading in the background. The first launch after a download
    /// can take a few minutes for that; later launches 1–2 seconds. Pass `allWindows: true` to wait
    /// for them, for example before a benchmark.
    @discardableResult
    public func prepare(allWindows: Bool = false) async throws -> Double {
        try await runOnQueue(queue) { _ in
            let start = DispatchTime.now().uptimeNanoseconds
            try self.runtime.warmUp(allWindows: allWindows)
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        }
    }

    /// Transcribes an audio file (converted to 16 kHz mono). Pass `language: nil` for automatic detection.
    public func transcribe(
        file: URL,
        language: String? = nil,
        mode: CohereTranscriptMode = .verbatim
    ) async throws -> Transcript {
        let samples = try SpeechRecognizer.loadAudio(file)
        return try await transcribe(samples: samples, language: language, mode: mode)
    }

    /// Transcribes 16 kHz mono PCM samples in −1…1. Pass `language: nil` for automatic detection.
    public func transcribe(
        samples: [Float],
        language: String? = nil,
        mode: CohereTranscriptMode = .verbatim
    ) async throws -> Transcript {
        try await runOnQueue(queue) { cancellation in
            let start = DispatchTime.now().uptimeNanoseconds
            let result = try self.runtime.transcribe(
                samples: samples,
                language: language,
                transcriptMode: mode,
                cancellation: cancellation
            )
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            return Transcript(
                text: result.text,
                ctcTranscript: nil,
                tokens: [],
                words: [],
                duration: Double(samples.count) / Double(CohereMelFrontend.sampleRate),
                processingTime: elapsed,
                ctcLogProbabilities: nil
            )
        }
    }
}
