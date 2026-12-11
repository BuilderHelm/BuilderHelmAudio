// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

import Accelerate
@preconcurrency import CoreML
import Foundation

/// Immutable compiled Nemotron 3 model weights shared safely across independent streaming sessions.
struct Nemotron3ModelHandle: @unchecked Sendable {
    let config: Nemotron3Config
    let model: MLModel
    let silenceEmbedding: [Float]
    let preEncodeProjection: [Float]?

    init(config: Nemotron3Config, directory: URL, computeUnits: MLComputeUnits) throws {
        self.config = config
        let nestedURL = directory.appendingPathComponent(config.modelRelativePath)
        let flatURL = directory.appendingPathComponent(config.modelFileName)
        let modelURL: URL
        if FileManager.default.fileExists(atPath: nestedURL.path) {
            modelURL = nestedURL
        } else if FileManager.default.fileExists(atPath: flatURL.path) {
            modelURL = flatURL
        } else {
            throw BuilderHelmAudioError.modelLoadFailed(
                "Missing \(config.modelFileName) in \(directory.path)"
            )
        }

        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = computeUnits
        self.model = try MLModel(contentsOf: modelURL, configuration: mlConfig)

        let silURL = directory.appendingPathComponent(Nemotron3Assets.silenceEmbeddingFile)
        guard let silData = try? Data(contentsOf: silURL) else {
            throw BuilderHelmAudioError.modelLoadFailed(
                "Missing \(Nemotron3Assets.silenceEmbeddingFile) in \(directory.path)"
            )
        }
        let silCount = silData.count / MemoryLayout<Float>.size
        guard silCount == config.preEncoderDims else {
            throw BuilderHelmAudioError.modelLoadFailed(
                "\(Nemotron3Assets.silenceEmbeddingFile) has \(silCount) floats, expected \(config.preEncoderDims)"
            )
        }
        self.silenceEmbedding = silData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }

        if config.splitGraph {
            let projURL = directory.appendingPathComponent(Nemotron3Assets.preEncodeProjectionFile)
            let expectedBytes = 1024 * config.preEncoderDims * MemoryLayout<Float>.size
            guard let projData = try? Data(contentsOf: projURL), projData.count == expectedBytes else {
                throw BuilderHelmAudioError.modelLoadFailed(
                    "Split-graph preset requires \(Nemotron3Assets.preEncodeProjectionFile) ([1024,512] fp32) in \(directory.path)"
                )
            }
            self.preEncodeProjection = projData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        } else {
            self.preEncodeProjection = nil
        }
    }
}

/// Core ML runner for Nemotron 3 Diarization with preallocated per-session input/output buffers,
/// supporting both monolithic FP16 graphs and W8A8 split-graph ANE inference.
final class Nemotron3Models {
    let config: Nemotron3Config
    let model: MLModel
    let silenceEmbedding: [Float]
    let preEncodeProjection: [Float]?

    private let chunkArray: MLMultiArray
    private let chunkLengthArray: MLMultiArray
    private let spkcacheArray: MLMultiArray
    private let spkcacheLengthArray: MLMultiArray
    private let fifoArray: MLMultiArray
    private let fifoLengthArray: MLMultiArray
    private let packedArray: MLMultiArray?
    private let attnBiasArray: MLMultiArray?
    private let outputMaskArray: MLMultiArray?
    private let memoryOptimizer: ANEMemoryOptimizer

    private let predsBacking: MLMultiArray
    private let hiresBacking: MLMultiArray
    private let embsBacking: MLMultiArray?
    private let predictionOptions: MLPredictionOptions

    struct Output {
        let predictions: [Float]
        let highResPredictions: [Float]
        let chunkEmbeddings: [Float]
        let chunkLength: Int
    }

    convenience init(config: Nemotron3Config, directory: URL, computeUnits: MLComputeUnits) throws {
        let handle = try Nemotron3ModelHandle(config: config, directory: directory, computeUnits: computeUnits)
        try self.init(handle: handle)
    }

    init(handle: Nemotron3ModelHandle) throws {
        let config = handle.config
        self.config = config
        self.model = handle.model
        self.silenceEmbedding = handle.silenceEmbedding
        self.preEncodeProjection = handle.preEncodeProjection

        self.memoryOptimizer = ANEMemoryOptimizer()
        self.chunkArray = try memoryOptimizer.createAlignedArray(
            shape: [1, NSNumber(value: config.chunkMelFrames), NSNumber(value: config.melFeatures)],
            dataType: .float32
        )
        self.spkcacheArray = try memoryOptimizer.createAlignedArray(
            shape: [1, NSNumber(value: config.spkcacheLen), NSNumber(value: config.preEncoderDims)],
            dataType: .float32
        )
        self.fifoArray = try memoryOptimizer.createAlignedArray(
            shape: [1, NSNumber(value: config.fifoLen), NSNumber(value: config.preEncoderDims)],
            dataType: .float32
        )
        self.chunkLengthArray = try memoryOptimizer.createAlignedArray(shape: [1], dataType: .int32)
        self.spkcacheLengthArray = try memoryOptimizer.createAlignedArray(shape: [1], dataType: .int32)
        self.fifoLengthArray = try memoryOptimizer.createAlignedArray(shape: [1], dataType: .int32)

        let t = config.packedFrames
        let up = config.upsampleFactor
        let s = config.numSpeakers
        if config.splitGraph {
            // packed's innermost dim (512) is tile-aligned, while attn_bias [1,1,1,T] and
            // output_mask [1,T,1] must be plain contiguous MLMultiArrays so linear writes are not scrambled.
            self.packedArray = try memoryOptimizer.createAlignedArray(
                shape: [1, NSNumber(value: t), NSNumber(value: config.preEncoderDims)],
                dataType: .float32
            )
            self.attnBiasArray = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: t)], dataType: .float32)
            self.outputMaskArray = try MLMultiArray(shape: [1, NSNumber(value: t), 1], dataType: .float32)
        } else {
            self.packedArray = nil
            self.attnBiasArray = nil
            self.outputMaskArray = nil
        }

        self.predsBacking = try Self.outputBacking(model, "speaker_preds", shape: [1, t, s])
        self.hiresBacking = try Self.outputBacking(model, "speaker_preds_10ms", shape: [1, t * up, s])
        if config.splitGraph {
            self.embsBacking = nil
        } else {
            self.embsBacking = try Self.outputBacking(
                model, "chunk_pre_encode_embs", shape: [1, config.chunkEncFrames, config.preEncoderDims]
            )
        }

        let options = MLPredictionOptions()
        var backings: [String: MLMultiArray] = [
            "speaker_preds": predsBacking,
            "speaker_preds_10ms": hiresBacking,
        ]
        if let embsBacking {
            backings["chunk_pre_encode_embs"] = embsBacking
        }
        options.outputBackings = backings
        self.predictionOptions = options
    }

    private static func outputBacking(_ model: MLModel, _ name: String, shape: [Int]) throws -> MLMultiArray {
        let declared = model.modelDescription.outputDescriptionsByName[name]?.multiArrayConstraint?.dataType
        return try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: declared ?? .float16)
    }

    private func predict(_ inputs: MLFeatureProvider) throws -> MLFeatureProvider {
        do {
            return try model.prediction(from: inputs, options: predictionOptions)
        } catch {
            guard !predictionOptions.outputBackings.isEmpty else { throw error }
            predictionOptions.outputBackings = [:]
            return try model.prediction(from: inputs, options: predictionOptions)
        }
    }

    func run(chunk: [Float], chunkLength: Int, state: Nemotron3StreamingState) throws -> Output {
        if config.splitGraph {
            return try runSplit(chunk: chunk, chunkLength: chunkLength, state: state)
        }
        return try runMonolithic(chunk: chunk, chunkLength: chunkLength, state: state)
    }

    private func runMonolithic(chunk: [Float], chunkLength: Int, state: Nemotron3StreamingState) throws -> Output {
        memoryOptimizer.optimizedCopy(from: chunk, to: chunkArray, pad: true)
        memoryOptimizer.optimizedCopy(from: state.spkcache, to: spkcacheArray, pad: true)
        memoryOptimizer.optimizedCopy(from: state.fifo, to: fifoArray, pad: true)
        chunkLengthArray[0] = NSNumber(value: Int32(chunkLength))
        spkcacheLengthArray[0] = NSNumber(value: Int32(state.spkcacheLength))
        fifoLengthArray[0] = NSNumber(value: Int32(state.fifoLength))

        let inputs = try MLDictionaryFeatureProvider(dictionary: [
            "chunk": MLFeatureValue(multiArray: chunkArray),
            "chunk_lengths": MLFeatureValue(multiArray: chunkLengthArray),
            "spkcache": MLFeatureValue(multiArray: spkcacheArray),
            "spkcache_lengths": MLFeatureValue(multiArray: spkcacheLengthArray),
            "fifo": MLFeatureValue(multiArray: fifoArray),
            "fifo_lengths": MLFeatureValue(multiArray: fifoLengthArray),
        ])

        let output = try predict(inputs)
        let predsArray = output.featureValue(for: "speaker_preds")?.multiArrayValue ?? predsBacking
        let hiresArray = output.featureValue(for: "speaker_preds_10ms")?.multiArrayValue ?? hiresBacking
        let embsArray = output.featureValue(for: "chunk_pre_encode_embs")?.multiArrayValue ?? embsBacking!

        let chunkEncLength = (chunkLength + config.subsamplingFactor - 1) / config.subsamplingFactor
        return Output(
            predictions: Self.floats(from: predsArray),
            highResPredictions: Self.floats(from: hiresArray),
            chunkEmbeddings: Self.floats(from: embsArray),
            chunkLength: chunkEncLength
        )
    }

    /// Runs one streaming step through the split graph: host executes FeatureStacking + 1024->512
    /// projection (`cblas_sgemm`), state packing, and mask generation; Core ML runs the W8A8 transformer+head.
    private func runSplit(chunk: [Float], chunkLength: Int, state: Nemotron3StreamingState) throws -> Output {
        guard let packedArray, let attnBiasArray, let outputMaskArray,
              let projection = preEncodeProjection else {
            throw BuilderHelmAudioError.modelLoadFailed("Split-graph buffers not initialized")
        }
        let d = config.preEncoderDims
        let sub = config.subsamplingFactor
        let t = config.packedFrames

        let encCapacity = config.chunkMelFrames / sub
        var chunkEmbs = [Float](repeating: 0, count: encCapacity * d)
        chunk.withUnsafeBufferPointer { src in
            chunkEmbs.withUnsafeMutableBufferPointer { dst in
                projection.withUnsafeBufferPointer { proj in
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        Int32(encCapacity), Int32(d), Int32(1024),
                        1.0, src.baseAddress, Int32(1024),
                        proj.baseAddress, Int32(d),
                        0.0, dst.baseAddress, Int32(d)
                    )
                }
            }
        }
        let encLen = (chunkLength + sub - 1) / sub

        let packedPtr = packedArray.dataPointer.bindMemory(to: Float.self, capacity: t * d)
        var pos = 0
        for (buffer, n) in [
            (state.spkcache, state.spkcacheLength),
            (state.fifo, state.fifoLength),
            (chunkEmbs, encLen),
        ] {
            if n > 0 {
                buffer.withUnsafeBufferPointer { src in
                    packedPtr.advanced(by: pos * d).update(from: src.baseAddress!, count: n * d)
                }
                pos += n
            }
        }
        if pos < t {
            packedPtr.advanced(by: pos * d).update(repeating: 0, count: (t - pos) * d)
        }

        let biasPtr = attnBiasArray.dataPointer.bindMemory(to: Float.self, capacity: t)
        let maskPtr = outputMaskArray.dataPointer.bindMemory(to: Float.self, capacity: t)
        if pos > 0 {
            biasPtr.update(repeating: 0, count: pos)
            maskPtr.update(repeating: 1, count: pos)
        }
        if pos < t {
            biasPtr.advanced(by: pos).update(repeating: -30000.0, count: t - pos)
            maskPtr.advanced(by: pos).update(repeating: 0, count: t - pos)
        }

        let inputs = try MLDictionaryFeatureProvider(dictionary: [
            "packed": MLFeatureValue(multiArray: packedArray),
            "attn_bias": MLFeatureValue(multiArray: attnBiasArray),
            "output_mask": MLFeatureValue(multiArray: outputMaskArray),
        ])

        let output = try predict(inputs)
        let predsArray = output.featureValue(for: "speaker_preds")?.multiArrayValue ?? predsBacking
        let hiresArray = output.featureValue(for: "speaker_preds_10ms")?.multiArrayValue ?? hiresBacking
        return Output(
            predictions: Self.floats(from: predsArray),
            highResPredictions: Self.floats(from: hiresArray),
            chunkEmbeddings: chunkEmbs,
            chunkLength: encLen
        )
    }

    static func floats(from array: MLMultiArray) -> [Float] {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        let count = shape.reduce(1, *)
        guard count > 0 else { return [] }

        var rows = 1
        var cols = count
        var rowStride = count
        if let last = strides.last, last == 1 {
            if shape.count >= 2, shape.dropLast(2).allSatisfy({ $0 == 1 }) {
                rows = shape[shape.count - 2]
                cols = shape[shape.count - 1]
                rowStride = strides[strides.count - 2]
            } else if strides == (0..<shape.count).map({ d in shape[(d + 1)...].reduce(1, *) }) {
                rows = 1
                cols = count
                rowStride = count
            } else {
                return floatsViaSubscript(array, count: count)
            }
        } else {
            return floatsViaSubscript(array, count: count)
        }

        let paddedCount = (rows - 1) * rowStride + cols
        var result = [Float](repeating: 0, count: count)

        switch array.dataType {
        case .float32:
            let src = array.dataPointer.bindMemory(to: Float.self, capacity: paddedCount)
            result.withUnsafeMutableBufferPointer { dst in
                vDSP_mmov(
                    src, dst.baseAddress!, vDSP_Length(cols), vDSP_Length(rows),
                    vDSP_Length(rowStride), vDSP_Length(cols)
                )
            }
        #if arch(arm64)
        case .float16:
            let src = array.dataPointer.bindMemory(to: Float16.self, capacity: paddedCount)
            var scratch = [Float](repeating: 0, count: paddedCount)
            let srcBuffer = UnsafeBufferPointer(start: src, count: paddedCount)
            scratch.withUnsafeMutableBufferPointer { dst in
                vDSP.convertElements(of: srcBuffer, to: &dst)
            }
            scratch.withUnsafeBufferPointer { s in
                result.withUnsafeMutableBufferPointer { dst in
                    vDSP_mmov(
                        s.baseAddress!, dst.baseAddress!, vDSP_Length(cols), vDSP_Length(rows),
                        vDSP_Length(rowStride), vDSP_Length(cols)
                    )
                }
            }
        #endif
        default:
            return floatsViaSubscript(array, count: count)
        }
        return result
    }

    private static func floatsViaSubscript(_ array: MLMultiArray, count: Int) -> [Float] {
        var result = [Float](repeating: 0, count: count)
        for i in 0..<count {
            result[i] = array[i].floatValue
        }
        return result
    }
}
