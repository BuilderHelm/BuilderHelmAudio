// Pinned preset artifacts from BuilderHelm/Nemotron-3-Diarization-CoreML.
// Upstream weights: nvidia/Nemotron-3-Diarization@52a43267 (OpenMDW-1.1).
enum Nemotron3Assets {
    static let offlineModelRelativePath = "monolithic/v2/Nemotron3Diarizer_offline.mlmodelc"
    static let silenceEmbeddingFile = "learnable_sil_emb.bin"
    static let preEncodeProjectionFile = "pre_encode_proj_t.bin"

    private static let repository = "BuilderHelm/Nemotron-3-Diarization-CoreML"
    private static let revision = "915680eccdbc294aa7d045e797cfe0857a28edfc"

    private static let silenceEmbeddingEntry = AsrModel.File(
        path: silenceEmbeddingFile,
        size: 2048,
        sha256: "d4417b3c0eabdf7c47032fac2b5b5a7ee83d819a6ddda8fd8eaf74e2b5cc4ac7"
    )

    private static let preEncodeProjectionEntry = AsrModel.File(
        path: preEncodeProjectionFile,
        size: 2097152,
        sha256: "eb15b89e7af9813331a7d8db02e83e30bf97463d272c748e72086bafd4e81c60"
    )

    static func download(for preset: Nemotron3Preset) -> ModelDownload {
        switch preset {
        case .offline: offlineDownload
        case .fast128: fast128Download
        case .fast32: fast32Download
        case .fast: fastDownload
        case .low: lowDownload
        case .c128SplitW8A8: c128SplitW8A8Download
        case .fast32SplitW8A8: fast32SplitW8A8Download
        }
    }

    static let offlineDownload = ModelDownload(
        id: "nemotron-3-diarization-offline",
        repository: repository,
        revision: revision,
        variant: "offline",
        files: [
            silenceEmbeddingEntry,
            .init(path: "monolithic/v2/Nemotron3Diarizer_offline.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "7b52b63685745d7bebfeaecc67396aa65eee5bcbab94fa29f3ca1a1c40ddc0b1"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_offline.mlmodelc/coremldata.bin", size: 1284,
                  sha256: "48f96a9932f923241a0e6e2f874cfe60f5b17b73362c799090030e51fff0f015"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_offline.mlmodelc/metadata.json", size: 5437,
                  sha256: "5d59d0b312f826ecb8b2fd267ccefda620ff086b97bc671eac837ded5edb99bc"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_offline.mlmodelc/model.mil", size: 536641,
                  sha256: "2e661c79e4bfb110ba53370b63b2c509a668cf6d978146a253530c4162cc8130"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_offline.mlmodelc/weights/weight.bin", size: 198654080,
                  sha256: "bab76e5f190d0e4a4e174e7fcb1e9beea58c6b2be56e665e2cac8fba6d10f7f1"),
        ]
    )

    static let fast128Download = ModelDownload(
        id: "nemotron-3-diarization-fast128",
        repository: repository,
        revision: revision,
        variant: "fast128",
        files: [
            silenceEmbeddingEntry,
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast128.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "ca258ff7a8670a6ce540d28af612ac677ac8fb9b14aa49dedc7e94210a240293"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast128.mlmodelc/coremldata.bin", size: 1284,
                  sha256: "382621790feb585d3876d4f1aadfd4ccd4fa58cde90dd58ef8090cc709b7208f"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast128.mlmodelc/metadata.json", size: 5437,
                  sha256: "d6cc3a8a1f7f3d2d08e38925457e77b8e26b91a6f92f1c35205d6d64fe60f1e0"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast128.mlmodelc/model.mil", size: 534161,
                  sha256: "d35e73ddb37a9e45ca9d075c056d904ce74cfae929abdde60ee6078142c41de0"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast128.mlmodelc/weights/weight.bin", size: 198590592,
                  sha256: "e8c90d2d0e16787a420de6805fd5b7a95c116fac0163208b5bc4d8a9ae459ca4"),
        ]
    )

    static let fast32Download = ModelDownload(
        id: "nemotron-3-diarization-fast32",
        repository: repository,
        revision: revision,
        variant: "fast32",
        files: [
            silenceEmbeddingEntry,
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast32.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "90ffb3b9f99e7aacd26fe706fa44f7a020cb2acd7c68d9723a52764a8e88163d"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast32.mlmodelc/coremldata.bin", size: 1281,
                  sha256: "a0911489e59325c796940defd7789d9623257629d2c1787610b3e7db4650fc01"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast32.mlmodelc/metadata.json", size: 5430,
                  sha256: "e9a4bf842438beaea6417c4a8655a7220d5203b66f007ddcb229871aedc52681"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast32.mlmodelc/model.mil", size: 533197,
                  sha256: "946aa4e4abd7def23ff086db369700a109ccca1d6a6a0cf087f8a2b2709e779f"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast32.mlmodelc/weights/weight.bin", size: 198566016,
                  sha256: "7353d8e7a5d29a8d15edf86dbf40bed4e82b7b8f456f302d5cdcbf850ed25358"),
        ]
    )

    static let fastDownload = ModelDownload(
        id: "nemotron-3-diarization-fast",
        repository: repository,
        revision: revision,
        variant: "fast",
        files: [
            silenceEmbeddingEntry,
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "aaebcac9b4cf57619b161b1374eeedcad012d3d2a8a0f58701ee9e35fae74b72"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast.mlmodelc/coremldata.bin", size: 1276,
                  sha256: "ffc1f58fa2cc59c9bc9ff711aeb0a8f1480946aeaedabe93a6cd0d372ac64360"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast.mlmodelc/metadata.json", size: 5424,
                  sha256: "14f6967d0a5c918a65e1774e657fc06e727494d80019ed468c837e7adb851319"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast.mlmodelc/model.mil", size: 532967,
                  sha256: "bcec545ff781fdce3acab70d16802c0ce6cd99cadfc869f2dfcb29fe2a2bd09a"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_fast.mlmodelc/weights/weight.bin", size: 198560128,
                  sha256: "5efb213341eb1d772d662d852a9a9cf9f45372a599862e16035880742c491967"),
        ]
    )

    static let lowDownload = ModelDownload(
        id: "nemotron-3-diarization-low",
        repository: repository,
        revision: revision,
        variant: "low",
        files: [
            silenceEmbeddingEntry,
            .init(path: "monolithic/v2/Nemotron3Diarizer_low.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "18aec50db803af6a2b7f28a4d2fbc43e62429f23bc5129eb2a4fa5dc657a626a"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_low.mlmodelc/coremldata.bin", size: 1275,
                  sha256: "49e487d41b68517aa14302be675971a0209880d82364ca32464f6c4d17c52ae4"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_low.mlmodelc/metadata.json", size: 5423,
                  sha256: "959953e1dbf617b91c40f4c1faf4feb61e61744ce5a4b85ef8ce278ba27d2092"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_low.mlmodelc/model.mil", size: 535209,
                  sha256: "00b51516b78d2c55968789ff98a8d516a34850c4cf655ec72a19f8ff6a8b25fa"),
            .init(path: "monolithic/v2/Nemotron3Diarizer_low.mlmodelc/weights/weight.bin", size: 198617472,
                  sha256: "88307e2c51d1877de59803299354f689e70cad7f8892a197764d5f3626089495"),
        ]
    )

    static let c128SplitW8A8Download = ModelDownload(
        id: "nemotron-3-diarization-c128-split-w8a8",
        repository: repository,
        revision: revision,
        variant: "c128-split-w8a8",
        files: [
            silenceEmbeddingEntry,
            preEncodeProjectionEntry,
            .init(path: "split/Nemotron3Diarizer_c128_split_w8a8.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "a1a9c7e45c49d5ec245d3d94687a9ce2669ebb729df207da8c0b94aa634a9648"),
            .init(path: "split/Nemotron3Diarizer_c128_split_w8a8.mlmodelc/coremldata.bin", size: 1135,
                  sha256: "65fb39ccd4f624c95b663450554a75e47c5662f69c668bbe9c6da4d653c70b67"),
            .init(path: "split/Nemotron3Diarizer_c128_split_w8a8.mlmodelc/metadata.json", size: 3913,
                  sha256: "7e58063a2056e403f1efa9d81557c339a1df9e16295a96a517641897e7d084c4"),
            .init(path: "split/Nemotron3Diarizer_c128_split_w8a8.mlmodelc/model.mil", size: 782020,
                  sha256: "64dbf57c363532b60f66721a6eb95bdc6ef6c5cffd01c304bb14550d9332adcd"),
            .init(path: "split/Nemotron3Diarizer_c128_split_w8a8.mlmodelc/weights/weight.bin", size: 99398144,
                  sha256: "e1f07a115ffd86cb4a295408a84c09a888b122e60ba562c3d0a6f1d40a603fb3"),
        ]
    )

    static let fast32SplitW8A8Download = ModelDownload(
        id: "nemotron-3-diarization-fast32-split-w8a8",
        repository: repository,
        revision: revision,
        variant: "fast32-split-w8a8",
        files: [
            silenceEmbeddingEntry,
            preEncodeProjectionEntry,
            .init(path: "split/Nemotron3Diarizer_s32_split_w8a8.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "7ba888d0e8e034b62d8c4337ffd5d58d8c3b47e1b60a42390b83c1e3fe65e569"),
            .init(path: "split/Nemotron3Diarizer_s32_split_w8a8.mlmodelc/coremldata.bin", size: 1133,
                  sha256: "267b14200ee9d41c03bd20ceab02d279e65a4258256fdea9ed3af1254b3971b4"),
            .init(path: "split/Nemotron3Diarizer_s32_split_w8a8.mlmodelc/metadata.json", size: 3910,
                  sha256: "64d8e78fc3d166bcb22eb31187954d685e9711ae7c93406ae865822b1903300d"),
            .init(path: "split/Nemotron3Diarizer_s32_split_w8a8.mlmodelc/model.mil", size: 782022,
                  sha256: "af727dc36b9fbe1c41644488d786b1983ff15e56649aa6e2fd81a37949aa4de5"),
            .init(path: "split/Nemotron3Diarizer_s32_split_w8a8.mlmodelc/weights/weight.bin", size: 99385856,
                  sha256: "f356d05dad600a72fc25ed4d2aebc3e5dd8adebc57d7978b75b3b736a4f98b1a"),
        ]
    )
}
