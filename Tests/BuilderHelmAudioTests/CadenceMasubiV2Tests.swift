import Foundation
import Testing
@testable import BuilderHelmAudio

@Test func cadenceMasubiV2DescriptorsPinInt8AndFp16VariantsOfOneRevision() throws {
    let int8 = AsrModel.cadenceMasubiV2Multilingual
    let fp16 = AsrModel.cadenceMasubiV2MultilingualFp16

    #expect(AsrModel.all.contains(int8) && AsrModel.named("cadence-masubi-v2-multilingual") == int8)
    #expect(AsrModel.all.contains(fp16) && AsrModel.named("cadence-masubi-v2-multilingual-fp16") == fp16)
    #expect(int8.repository == "BuilderHelm/Cadence-Masubi-V2-Multilingual-CoreML")
    #expect(fp16.repository == int8.repository)
    #expect(int8.revision.count == 40 && fp16.revision == int8.revision)
    #expect(int8.variant == "int8" && fp16.variant == "fp16")
    #expect(int8.architecture == .parakeetV3 && fp16.architecture == .parakeetV3)
    #expect(int8.supportedLanguages == AsrModel.parakeetTdtV3.supportedLanguages)
    #expect(fp16.supportedLanguages == AsrModel.parakeetTdtV3.supportedLanguages)
    #expect(int8.ctcConfiguration == nil && fp16.ctcConfiguration == nil)

    let multilingual = try RuntimeSelection.resolve(model: .parakeetTdtV3, mode: .tdt)
    for model in [int8, fp16] {
        let selection = try RuntimeSelection.resolve(model: model, mode: .tdt)
        #expect(selection.capabilities == multilingual.capabilities)
        #expect(throws: BuilderHelmAudioError.self) { try RuntimeSelection.resolve(model: model, mode: .ctc) }
        #expect(model.files.count == 17 && Set(model.files.map(\.path)).count == 17)
        #expect(Set(AsrModel.parakeetTdtV3.files.map(\.path)) == Set(model.files.map(\.path)))
        #expect(model.files.allSatisfy {
            $0.repositoryPath == "variants/\(model.variant!)/" + $0.path
                && $0.sha256.count == 64
                && $0.size > 0
        })
    }

    // INT8 payload (~658 MB) is nearly half of FP16 (~1.27 GB), stored in isolated variant directories.
    #expect((655_000_000...660_000_000).contains(int8.totalBytes))
    #expect((1_260_000_000...1_275_000_000).contains(fp16.totalBytes))
    let store = ModelStore(root: FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString))
    #expect(store.directory(for: int8) != store.directory(for: fp16))
    #expect(store.directory(for: int8) != store.directory(for: .cadenceMasubiMultilingual))
    #expect(store.directory(for: int8) != store.directory(for: .parakeetUltra))
}
