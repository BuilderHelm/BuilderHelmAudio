// Pinned 160ms / 320ms / 1280ms profile artifacts from BuilderHelm/Parakeet-Realtime-EOU-120M-CoreML.
// Upstream weights: nvidia/parakeet_realtime_eou_120m-v1@a7e2b462 (NVIDIA Open Model License).
enum ParakeetEouAssets {
    static let ms160Subdirectory = "160ms"
    static let ms320Subdirectory = "320ms"
    static let ms1280Subdirectory = "1280ms"

    private static let repository = "BuilderHelm/Parakeet-Realtime-EOU-120M-CoreML"
    private static let revision = "5645d7f7f87d584a5e0c6431fcf3316a872712d1"

    static func download(for profile: LiveCaptionProfile) -> ModelDownload {
        switch profile {
        case .ms160: ms160Download
        case .ms320: ms320Download
        case .ms1280: ms1280Download
        }
    }

    static let ms160Download = ModelDownload(
        id: "parakeet-eou-120m-160ms",
        repository: repository,
        revision: revision,
        variant: "160ms",
        files: [
            .init(path: "160ms/decoder.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "01f3ee78dbf6ca19139dc2e558ed077021d9a72592491625e55533897ca95e7d"),
            .init(path: "160ms/decoder.mlmodelc/coremldata.bin", size: 1072,
                  sha256: "2e9206757daa99fcf26a252684e984922c42f21eeb72ca166debac7613576d1c"),
            .init(path: "160ms/decoder.mlmodelc/metadata.json", size: 4012,
                  sha256: "2ac19a24f45dc8f758f7bf044eb244b21234bf9d9b89cfad98d53ad02394db3b"),
            .init(path: "160ms/decoder.mlmodelc/model.mil", size: 8763,
                  sha256: "8c718b19d794d4266e6b740e1de6342b182325fb570fe20a1f696cda10d63edc"),
            .init(path: "160ms/decoder.mlmodelc/weights/weight.bin", size: 7873600,
                  sha256: "0b4cacecdcd9df79ab1e56de67230baf5a8664d2afe0bb8f3408eefa972cb2f4"),
            .init(path: "160ms/joint_decision.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "5ffc0fab20be1f98b6da9b0a4c6663b3c3c0af5b3a73079de3a57d439d621c5a"),
            .init(path: "160ms/joint_decision.mlmodelc/coremldata.bin", size: 1089,
                  sha256: "c231ff9af49bca4dbc9bf3a7a8bbcb97a10f18671395c7075776ef53a87c95d9"),
            .init(path: "160ms/joint_decision.mlmodelc/metadata.json", size: 3844,
                  sha256: "b8f585970bd75884f25424d1f07a49b6276770ddb0a4f4c3225b24c40d080a10"),
            .init(path: "160ms/joint_decision.mlmodelc/model.mil", size: 9449,
                  sha256: "e71c5b57d5a8ef044730963e3f0cf4cf9fc1c942120db844c64d0161fcae8f9c"),
            .init(path: "160ms/joint_decision.mlmodelc/weights/weight.bin", size: 2794182,
                  sha256: "7039b2010a269153f5a96edf28637f921a86ef8822f248f2d6712f7a6bce84b4"),
            .init(path: "160ms/streaming_encoder.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "301a19c6d504ec9cbeab15c63897a9e25a5609d186c28314c36ce801b94fada5"),
            .init(path: "160ms/streaming_encoder.mlmodelc/coremldata.bin", size: 1349,
                  sha256: "58cdfbec92ff5149d3e368e557d2f47d59b38cc3e869664254215a953278d9bb"),
            .init(path: "160ms/streaming_encoder.mlmodelc/metadata.json", size: 6142,
                  sha256: "0ba49133624417c75c537cd7157622406b27082924315c362ce5cbaf0fa28e07"),
            .init(path: "160ms/streaming_encoder.mlmodelc/model.mil", size: 640140,
                  sha256: "72731bc3c4de04c6b192021def1ee4ebcedc0271f23ff486f4e33cd880a88a92"),
            .init(path: "160ms/streaming_encoder.mlmodelc/weights/weight.bin", size: 212691776,
                  sha256: "12cd781a4300b52b6687587b7d8e37e0ce5c8ccb1dbea036008275e6abf5070c"),
            .init(path: "160ms/vocab.json", size: 17438,
                  sha256: "5cc141f578c7972d99833fdd1c8dd4fc253de8741c115eb3ded11c270051e0bc"),
        ]
    )

    static let ms320Download = ModelDownload(
        id: "parakeet-eou-120m-320ms",
        repository: repository,
        revision: revision,
        variant: "320ms",
        files: [
            .init(path: "320ms/decoder.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "01f3ee78dbf6ca19139dc2e558ed077021d9a72592491625e55533897ca95e7d"),
            .init(path: "320ms/decoder.mlmodelc/coremldata.bin", size: 1072,
                  sha256: "2e9206757daa99fcf26a252684e984922c42f21eeb72ca166debac7613576d1c"),
            .init(path: "320ms/decoder.mlmodelc/metadata.json", size: 4012,
                  sha256: "2ac19a24f45dc8f758f7bf044eb244b21234bf9d9b89cfad98d53ad02394db3b"),
            .init(path: "320ms/decoder.mlmodelc/model.mil", size: 8763,
                  sha256: "8c718b19d794d4266e6b740e1de6342b182325fb570fe20a1f696cda10d63edc"),
            .init(path: "320ms/decoder.mlmodelc/weights/weight.bin", size: 7873600,
                  sha256: "0b4cacecdcd9df79ab1e56de67230baf5a8664d2afe0bb8f3408eefa972cb2f4"),
            .init(path: "320ms/joint_decision.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "5ffc0fab20be1f98b6da9b0a4c6663b3c3c0af5b3a73079de3a57d439d621c5a"),
            .init(path: "320ms/joint_decision.mlmodelc/coremldata.bin", size: 1089,
                  sha256: "c231ff9af49bca4dbc9bf3a7a8bbcb97a10f18671395c7075776ef53a87c95d9"),
            .init(path: "320ms/joint_decision.mlmodelc/metadata.json", size: 3844,
                  sha256: "b8f585970bd75884f25424d1f07a49b6276770ddb0a4f4c3225b24c40d080a10"),
            .init(path: "320ms/joint_decision.mlmodelc/model.mil", size: 9449,
                  sha256: "e71c5b57d5a8ef044730963e3f0cf4cf9fc1c942120db844c64d0161fcae8f9c"),
            .init(path: "320ms/joint_decision.mlmodelc/weights/weight.bin", size: 2794182,
                  sha256: "7039b2010a269153f5a96edf28637f921a86ef8822f248f2d6712f7a6bce84b4"),
            .init(path: "320ms/streaming_encoder.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "d105a160d52712afebb3044f367ae4b2df0bc9cb04e1a71c3d918e7f73cbe5d7"),
            .init(path: "320ms/streaming_encoder.mlmodelc/coremldata.bin", size: 1355,
                  sha256: "c71bc5ff227356cb46d03befacb72caf2b86946a099cef3dba884c5471714925"),
            .init(path: "320ms/streaming_encoder.mlmodelc/metadata.json", size: 6144,
                  sha256: "83101f71e37d5f29db15ca3122b25a02b4f70f1e9eff58f6d002a8709c9f1ceb"),
            .init(path: "320ms/streaming_encoder.mlmodelc/model.mil", size: 643356,
                  sha256: "ecb57cb46c4010f8a32756d6f4c5b2ede0ffd726a4654131fc573d12eb5053ce"),
            .init(path: "320ms/streaming_encoder.mlmodelc/weights/weight.bin", size: 212865856,
                  sha256: "ff553fcb4f4560cfce1e558e16bb9d856e4b4f6a4c08f800d5c126fce4196822"),
            .init(path: "320ms/vocab.json", size: 17438,
                  sha256: "5cc141f578c7972d99833fdd1c8dd4fc253de8741c115eb3ded11c270051e0bc"),
        ]
    )

    static let ms1280Download = ModelDownload(
        id: "parakeet-eou-120m-1280ms",
        repository: repository,
        revision: revision,
        variant: "1280ms",
        files: [
            .init(path: "1280ms/decoder.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "01f3ee78dbf6ca19139dc2e558ed077021d9a72592491625e55533897ca95e7d"),
            .init(path: "1280ms/decoder.mlmodelc/coremldata.bin", size: 1072,
                  sha256: "2e9206757daa99fcf26a252684e984922c42f21eeb72ca166debac7613576d1c"),
            .init(path: "1280ms/decoder.mlmodelc/metadata.json", size: 4012,
                  sha256: "2ac19a24f45dc8f758f7bf044eb244b21234bf9d9b89cfad98d53ad02394db3b"),
            .init(path: "1280ms/decoder.mlmodelc/model.mil", size: 8763,
                  sha256: "8c718b19d794d4266e6b740e1de6342b182325fb570fe20a1f696cda10d63edc"),
            .init(path: "1280ms/decoder.mlmodelc/weights/weight.bin", size: 7873600,
                  sha256: "0b4cacecdcd9df79ab1e56de67230baf5a8664d2afe0bb8f3408eefa972cb2f4"),
            .init(path: "1280ms/joint_decision.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "5ffc0fab20be1f98b6da9b0a4c6663b3c3c0af5b3a73079de3a57d439d621c5a"),
            .init(path: "1280ms/joint_decision.mlmodelc/coremldata.bin", size: 1089,
                  sha256: "c231ff9af49bca4dbc9bf3a7a8bbcb97a10f18671395c7075776ef53a87c95d9"),
            .init(path: "1280ms/joint_decision.mlmodelc/metadata.json", size: 3844,
                  sha256: "b8f585970bd75884f25424d1f07a49b6276770ddb0a4f4c3225b24c40d080a10"),
            .init(path: "1280ms/joint_decision.mlmodelc/model.mil", size: 9449,
                  sha256: "e71c5b57d5a8ef044730963e3f0cf4cf9fc1c942120db844c64d0161fcae8f9c"),
            .init(path: "1280ms/joint_decision.mlmodelc/weights/weight.bin", size: 2794182,
                  sha256: "7039b2010a269153f5a96edf28637f921a86ef8822f248f2d6712f7a6bce84b4"),
            .init(path: "1280ms/streaming_encoder.mlmodelc/analytics/coremldata.bin", size: 243,
                  sha256: "0269ae06597ba9d9b33e21e6eba5fbe0183d9917c933a274883f26f7e93e831a"),
            .init(path: "1280ms/streaming_encoder.mlmodelc/coremldata.bin", size: 1356,
                  sha256: "d772df78ced730d7333d24a007b9b32a075a626c1e27e8151a05c392bb37c1ae"),
            .init(path: "1280ms/streaming_encoder.mlmodelc/metadata.json", size: 6152,
                  sha256: "eaf85012bf348226f44195ba9710605555927c79655aacadc3619a487ac3f8d4"),
            .init(path: "1280ms/streaming_encoder.mlmodelc/model.mil", size: 630585,
                  sha256: "83fb323e5873772944410789b34c427ce1763f744d9d985fd878193f82c59921"),
            .init(path: "1280ms/streaming_encoder.mlmodelc/weights/weight.bin", size: 213179200,
                  sha256: "6c71acb590ceb2af449de5c7e3516e76057eaf4589d1f16edba774831db74b17"),
            .init(path: "1280ms/vocab.json", size: 17438,
                  sha256: "5cc141f578c7972d99833fdd1c8dd4fc253de8741c115eb3ded11c270051e0bc"),
        ]
    )
}
