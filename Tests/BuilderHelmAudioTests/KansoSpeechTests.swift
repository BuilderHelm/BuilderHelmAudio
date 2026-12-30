import Foundation
import Testing
@testable import BuilderHelmAudio

@Test(arguments: KansoSpeech.requiredPackages)
func kansoSpeechRefusesFolderWithMissingPackage(missing: String) throws {
    let folder = FileManager.default.temporaryDirectory
        .appendingPathComponent("bhaudio-kanso-\(UUID().uuidString)", isDirectory: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    for name in KansoSpeech.requiredPackages where name != missing {
        try FileManager.default.createDirectory(
            at: folder.appendingPathComponent("\(name).mlpackage"), withIntermediateDirectories: true
        )
    }
    #expect {
        try KansoSpeech(directory: folder)
    } throws: { error in
        (error as? BuilderHelmAudioError)?.errorDescription?.contains("missing \(missing))") == true
    }
}

/// Set `BHAUDIO_KANSO_DIR` to a Kanso-Speech-1 folder and `BHAUDIO_KANSO_CASES` to a JSON array of
/// `{"audio", "clean", "verbatim"}` with the transcripts that build is known to produce.
@Test(.timeLimit(.minutes(5))) func kansoSpeechMatchesKnownTranscriptsIfLocalModelProvided() async throws {
    let env = ProcessInfo.processInfo.environment
    guard let model = env["BHAUDIO_KANSO_DIR"], let casesPath = env["BHAUDIO_KANSO_CASES"] else { return }

    struct Case: Decodable {
        let audio: String
        let clean: String
        let verbatim: String
    }
    let cases = try JSONDecoder().decode([Case].self, from: Data(contentsOf: URL(fileURLWithPath: casesPath)))
    #expect(cases.contains { $0.clean != $0.verbatim })

    let kanso = try KansoSpeech(directory: URL(fileURLWithPath: model, isDirectory: true))
    try await kanso.prepare()
    for item in cases {
        let audio = URL(fileURLWithPath: item.audio)
        #expect(try await kanso.transcribe(file: audio, mode: .clean).text == item.clean)
        #expect(try await kanso.transcribe(file: audio, mode: .verbatim).text == item.verbatim)
    }
}
