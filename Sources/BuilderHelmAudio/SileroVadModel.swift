import Foundation

// Compiled Core ML Silero VAD v6.2.1 artifact published by BuilderHelm.
// Upstream weights: snakers4/silero-vad v6.2.1 (MIT license).
enum SileroVadModel {
    static let chunkSize = 4096
    static let modelName = "silero-vad-unified-256ms-v6.2.1.mlmodelc"
    static let download = ModelDownload(
        id: "silero-vad-v6.2.1",
        repository: "BuilderHelm/Silero-VAD-CoreML",
        revision: "f954392c503c9d9dcc247b6bc68f794696eb61bf",
        variant: nil,
        files: [
            file("analytics/coremldata.bin", size: 243,
                 sha256: "784b36da86a8f0650ad1dedb85f37a03876ba1f14fbd716198e87ef180cec05e"),
            file("coremldata.bin", size: 670,
                 sha256: "881708f9b477b1f353bcdff51c12480b827cc45c6ff1792764022c394cc3eb17"),
            file("metadata.json", size: 3381,
                 sha256: "9c3cb1d6b15ee6f8a53c64489d7c3e65a49ff7d7ccd28167f318f026a19896e5"),
            file("model.mil", size: 174217,
                 sha256: "c98db8b486c69b1e017cb94b2494e48faa5d017d723dd6adb0d2785c9c798788"),
            file("weights/weight.bin", size: 882304,
                 sha256: "53ecc8b5081146140ab654c89109cf001f2183abddd7a2411c5081feeffff063"),
        ]
    )

    private static func file(_ path: String, size: Int64, sha256: String) -> AsrModel.File {
        AsrModel.File(path: "\(modelName)/\(path)", size: size, sha256: sha256)
    }
}
