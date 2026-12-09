import Foundation

/// Runtime family, independent of the model's download repository or decoding mode.
/// Only registered SDK runtime families can be loaded.
public struct AsrArchitecture: RawRepresentable, Hashable, Sendable {
    public let rawValue: String
    public init(rawValue: String) { self.rawValue = rawValue }

    public static let parakeetV3 = Self(rawValue: "parakeet-tdt-0.6b-v3")

    /// Parakeet Unified EN 0.6B in offline mode: RNN-T decoding on the v3 runtime.
    public static let parakeetUnifiedEn = Self(rawValue: "parakeet-unified-en-0.6b")

    public static let parakeet110M = Self(rawValue: "parakeet-tdt-ctc-110m")

    /// Cohere Transcribe 2 (Nano 450M and 2.0 2.15B): fixed 35-second encoder + 512-slot external-KV FP16 decoder.
    public static let cohereTranscribe2 = Self(rawValue: "cohere-transcribe-2")
}

/// Outputs and operations a model/runtime supports. TDT does not imply CTC or keyword support.
public struct AsrCapabilities: OptionSet, Hashable, Sendable {
    public let rawValue: UInt16
    public init(rawValue: UInt16) { self.rawValue = rawValue }

    public static let tdt = Self(rawValue: 1 << 0)
    public static let ctc = Self(rawValue: 1 << 1)
    public static let tokenTimestamps = Self(rawValue: 1 << 2)
    public static let wordTimestamps = Self(rawValue: 1 << 3)
    public static let segmentTimestamps = Self(rawValue: 1 << 4)
    public static let keywordSpotting = Self(rawValue: 1 << 5)
    /// Ranked TDT beam-search alternatives (`SpeechRecognizer.alternatives`).
    public static let rankedAlternatives = Self(rawValue: 1 << 6)
    /// RNN-T transcript (selected with `DecodingMode.tdt`, the transducer mode).
    public static let rnnt = Self(rawValue: 1 << 7)
    /// Autoregressive encoder-decoder speech recognition (e.g. Cohere Transcribe 2).
    public static let encoderDecoder = Self(rawValue: 1 << 8)

    static let parakeet110MTdt: Self = [.tdt, .ctc, .tokenTimestamps, .keywordSpotting]
    static let parakeet110MCtc: Self = [.ctc, .keywordSpotting]
    static let parakeetV3Tdt: Self = [.tdt, .tokenTimestamps, .wordTimestamps, .rankedAlternatives]
    static let parakeetUnifiedRnnt: Self = [.rnnt, .tokenTimestamps, .wordTimestamps]
    static let cohereTranscribe2: Self = [.encoderDecoder]
}

/// Layout of one model's CTC frames. Vocabulary pieces omit the blank class.
public struct CtcConfiguration: Hashable, Sendable {
    public let classCount: Int
    public let blank: Int
    public let frameDuration: Double

    public init(classCount: Int, blank: Int, frameDuration: Double) throws {
        guard classCount > 1, (0..<classCount).contains(blank), frameDuration.isFinite, frameDuration > 0 else {
            throw BuilderHelmAudioError.invalidCtcConfiguration("Expected at least two classes, a valid blank ID and a finite positive frame duration")
        }
        self.classCount = classCount
        self.blank = blank
        self.frameDuration = frameDuration
    }

    private init() { classCount = 1025; blank = 1024; frameDuration = 0.08 }
    public static let parakeet110M = Self()
}
