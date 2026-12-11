@preconcurrency import CoreML
import Foundation

struct Community1Models: Sendable {
    let segmentationModel: MLModel
    let fbankModel: MLModel
    let embeddingModel: MLModel
    let pldaRhoModel: MLModel
    let pldaPsi: [Double]

    init(directory: URL, computeUnits: MLComputeUnits) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        let fbankConfiguration = MLModelConfiguration()
        fbankConfiguration.computeUnits = .cpuOnly

        func load(_ name: String, configuration: MLModelConfiguration) throws -> MLModel {
            try MLModel(contentsOf: directory.appendingPathComponent(name, isDirectory: true),
                        configuration: configuration)
        }

        let parameters = try JSONDecoder().decode(
            PLDAParameters.self, from: Data(contentsOf: directory.appendingPathComponent("plda-parameters.json"))
        )
        guard let psi = parameters.tensors["psi"], psi.bytes.count == 128 * MemoryLayout<Float>.size else {
            throw BuilderHelmAudioError.invalidModelConfiguration("Community-1 PLDA requires 128 coefficients")
        }
        pldaPsi = psi.bytes.withUnsafeBytes { bytes in
            (0..<128).map { index in
                let bits = bytes.loadUnaligned(fromByteOffset: index * 4, as: UInt32.self)
                return Double(Float(bitPattern: UInt32(littleEndian: bits)))
            }
        }
        guard pldaPsi.allSatisfy({ $0.isFinite && $0 > 0 }) else {
            throw BuilderHelmAudioError.invalidModelConfiguration("Community-1 PLDA coefficients must be finite and positive")
        }

        segmentationModel = try load("Segmentation.mlmodelc", configuration: configuration)
        fbankModel = try load("FBank.mlmodelc", configuration: fbankConfiguration)
        embeddingModel = try load("Embedding.mlmodelc", configuration: configuration)
        pldaRhoModel = try load("PldaRho.mlmodelc", configuration: configuration)
    }

    private struct PLDAParameters: Decodable {
        struct Tensor: Decodable {
            let bytes: Data

            enum CodingKeys: String, CodingKey {
                case bytes = "data_base64"
            }
        }

        let tensors: [String: Tensor]
    }
}
