import CoreML
import Foundation

/// One encoder window shorter than 35 seconds, with decoders sized to match.
struct CohereWindow {
    let frames: Int
    let encoder: MLModel
    let verbatim: CohereFastDecoder
    let clean: CohereFastDecoder?
    let input: MLMultiArray
}

/// Loads the shorter windows of a Cohere package in the background, shortest first.
///
/// A 35 s encoder pass costs the same for a 5 s clip as for a full one, so shorter windows are what make
/// dictation fast. The Neural Engine compiles each one the first time it loads, which takes several
/// seconds to a minute, so the 35 s window serves every clip until they are ready.
final class CohereShortWindows: @unchecked Sendable {
    private let lock = NSLock()
    private let finished = DispatchGroup()
    private let load: @Sendable (Int) throws -> CohereWindow
    private let seconds: [Int]
    // Guarded by `lock`.
    private var ready: [CohereWindow] = []
    private var failure: Error?
    private var started = false

    /// The windows a package declares in its `windows` metadata, such as "10,20,35", without the 35 s one.
    static func seconds(in description: MLModelDescription) -> [Int] {
        seconds(metadata: (description.metadata[.creatorDefinedKey] as? [String: String])?["windows"])
    }

    static func seconds(metadata: String?) -> [Int] {
        (metadata ?? "").split(separator: ",")
            .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
            .filter { $0 > 0 && $0 * 100 < CohereTranscribeRuntime.windowFrames }
            .sorted()
    }

    convenience init(
        seconds: [Int], encoder: URL, verbatim: URL, clean: URL?,
        encoderUnits: MLComputeUnits, decoderUnits: MLComputeUnits
    ) {
        self.init(seconds: seconds) { seconds in
            let config = MLModelConfiguration()
            config.computeUnits = encoderUnits
            config.functionName = "w\(seconds)"
            let window = CohereWindow(
                frames: seconds * 100,
                encoder: try MLModel(contentsOf: encoder, configuration: config),
                verbatim: try CohereFastDecoder(url: verbatim, computeUnits: decoderUnits, seconds: seconds),
                clean: try clean.map { try CohereFastDecoder(url: $0, computeUnits: decoderUnits, seconds: seconds) },
                input: try MLMultiArray(
                    shape: [1, NSNumber(value: seconds * 100), NSNumber(value: CohereTranscribeRuntime.melBins)], dataType: .float32
                )
            )
            try window.warmUp()
            return window
        }
    }

    init(seconds: [Int], load: @escaping @Sendable (Int) throws -> CohereWindow) {
        self.seconds = seconds
        self.load = load
    }

    /// Starts loading. Later calls do nothing.
    func start() {
        lock.lock()
        defer { lock.unlock() }
        guard !started else { return }
        started = true
        finished.enter()
        DispatchQueue.global(qos: .utility).async { [weak self, seconds, load, finished] in
            defer { finished.leave() }
            for seconds in seconds {
                // Stop between windows once the recognizer is gone.
                guard self != nil else { return }
                let result = Result { try load(seconds) }
                self?.add(result)
            }
        }
    }

    /// Waits for every window, and throws if one could not be loaded.
    func wait() throws {
        start()
        finished.wait()
        lock.lock()
        defer { lock.unlock() }
        if let failure { throw failure }
    }

    /// The smallest loaded window that holds `frames` mel frames.
    func smallest(holding frames: Int) -> CohereWindow? {
        lock.lock()
        defer { lock.unlock() }
        return ready.first { $0.frames >= frames }
    }

    private func add(_ result: Result<CohereWindow, Error>) {
        lock.lock()
        defer { lock.unlock() }
        switch result {
        case .success(let window): ready = (ready + [window]).sorted { $0.frames < $1.frames }
        case .failure(let error): failure = failure ?? error
        }
    }
}

extension CohereWindow {
    /// One silent pass, so the first real clip does not pay for the models' first run.
    func warmUp() throws {
        memset(input.dataPointer, 0, input.count * MemoryLayout<Float>.stride)
        let length = try MLMultiArray(shape: [1], dataType: .int32), states = try MLMultiArray(shape: [1], dataType: .int32)
        length[0] = 100
        states[0] = 13
        let output = try encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "input_features": MLFeatureValue(multiArray: input), "feature_length": MLFeatureValue(multiArray: length),
        ]))
        guard let hidden = output.featureValue(for: "encoder_hidden_states")?.multiArrayValue else {
            throw BuilderHelmAudioError.modelLoadFailed("Cohere encoder did not return encoder_hidden_states")
        }
        for decoder in [verbatim, clean].compactMap({ $0 }) {
            let token = try decoder.prefill(
                prompt: [Int32](repeating: 0, count: CohereFastDecoder.promptLength), encoderStates: hidden, encoderLength: states
            )
            _ = try decoder.step(token: token, position: CohereFastDecoder.promptLength)
        }
    }
}
