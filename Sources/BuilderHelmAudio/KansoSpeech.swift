import Foundation

/// On-device English dictation with Kanso-Speech-1.
///
/// One shared encoder feeds two decoders: `.verbatim` writes what was said word for word, and `.clean`
/// removes fillers and restarts. Recordings longer than 35 seconds are split automatically.
///
/// Kanso-Speech-1 is fine-tuned from Cohere Transcribe 2 Nano and runs on the same Core ML runtime.
public final class KansoSpeech: Sendable {
    public typealias Mode = CohereTranscriptMode

    /// Core ML packages every Kanso-Speech-1 folder must contain.
    static let requiredPackages = ["NanoEncoderINT8", "FastDecoderINT8", CohereTranscribeRuntime.cleanDecoderName]

    private let recognizer: CohereTranscribe

    /// Loads a downloaded Kanso-Speech-1 folder, compiling its models once to the cache.
    ///
    /// Throws if any package is missing, so `.clean` can never run on the Verbatim decoder by mistake.
    public init(
        directory: URL,
        computeUnits: ComputeUnits = .neuralEngine,
        compiledModelsDirectory: URL? = nil
    ) throws {
        let missing = Self.requiredPackages.filter { !CohereTranscribeRuntime.packageExists($0, in: directory) }
        guard missing.isEmpty else {
            throw BuilderHelmAudioError.modelLoadFailed(
                "\(directory.lastPathComponent) is not a complete Kanso-Speech-1 folder (missing \(missing.joined(separator: ", ")))"
            )
        }
        recognizer = try CohereTranscribe(
            directory: directory, computeUnits: computeUnits, compiledModelsDirectory: compiledModelsDirectory
        )
    }

    /// Warms up both decoders so the first real transcription is fast. Returns the seconds it took.
    ///
    /// Shorter, faster windows keep loading in the background; `allWindows: true` waits for them.
    @discardableResult
    public func prepare(allWindows: Bool = false) async throws -> Double {
        try await recognizer.prepare(allWindows: allWindows)
    }

    /// Transcribes an English audio file (converted to 16 kHz mono).
    public func transcribe(file: URL, mode: Mode = .verbatim) async throws -> Transcript {
        try await recognizer.transcribe(file: file, language: "en", mode: mode)
    }

    /// Transcribes English 16 kHz mono PCM samples in −1…1.
    public func transcribe(samples: [Float], mode: Mode = .verbatim) async throws -> Transcript {
        try await recognizer.transcribe(samples: samples, language: "en", mode: mode)
    }
}
