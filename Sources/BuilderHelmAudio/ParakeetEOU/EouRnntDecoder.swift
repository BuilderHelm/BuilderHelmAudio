// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

@preconcurrency import CoreML
import Foundation

/// Immutable compiled Parakeet EOU 120M models shared safely across independent per-track sessions.
struct ParakeetEouModels: @unchecked Sendable {
    let streamingEncoder: MLModel
    let decoder: MLModel
    let joint: MLModel
    let tokenizer: EouTokenizer

    init(directory: URL, subdirectory: String, computeUnits: MLComputeUnits) throws {
        let nestedDir = directory.appendingPathComponent(subdirectory, isDirectory: true)
        let modelDir: URL
        if FileManager.default.fileExists(atPath: nestedDir.appendingPathComponent("streaming_encoder.mlmodelc").path) {
            modelDir = nestedDir
        } else if FileManager.default.fileExists(atPath: directory.appendingPathComponent("streaming_encoder.mlmodelc").path) {
            modelDir = directory
        } else {
            throw BuilderHelmAudioError.modelLoadFailed(
                "Missing streaming_encoder.mlmodelc in \(directory.path)"
            )
        }

        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        self.streamingEncoder = try MLModel(
            contentsOf: modelDir.appendingPathComponent("streaming_encoder.mlmodelc"),
            configuration: config
        )
        self.decoder = try MLModel(
            contentsOf: modelDir.appendingPathComponent("decoder.mlmodelc"),
            configuration: config
        )
        self.joint = try MLModel(
            contentsOf: modelDir.appendingPathComponent("joint_decision.mlmodelc"),
            configuration: config
        )
        self.tokenizer = try EouTokenizer(vocabURL: modelDir.appendingPathComponent("vocab.json"))
    }
}

struct EouDecodeResult: Sendable {
    let tokenIds: [Int]
    let tokenFrames: [Int]
    let eouDetected: Bool
}

/// Per-session greedy RNN-T decoder state for Parakeet EOU 120M.
final class EouRnntDecoder {
    private let decoderModel: MLModel
    private let jointModel: MLModel

    private var hState: MLMultiArray
    private var cState: MLMultiArray
    private var lastToken: Int32

    private let blankId: Int32 = 1026
    private let eouId: Int32 = 1024
    private let maxSymbolsPerStep = 2
    private let hiddenSize = 640
    private let layers = 1

    init(decoderModel: MLModel, jointModel: MLModel) throws {
        self.decoderModel = decoderModel
        self.jointModel = jointModel
        self.hState = try Self.makeZeroState(layers: layers, hiddenSize: hiddenSize)
        self.cState = try Self.makeZeroState(layers: layers, hiddenSize: hiddenSize)
        self.lastToken = blankId
    }

    private static func makeZeroState(layers: Int, hiddenSize: Int) throws -> MLMultiArray {
        let array = try MLMultiArray(
            shape: [NSNumber(value: layers), 1, NSNumber(value: hiddenSize)],
            dataType: .float32
        )
        array.withUnsafeMutableBufferPointer(ofType: Float.self) { ptr, _ in
            ptr.baseAddress?.update(repeating: 0, count: ptr.count)
        }
        return array
    }

    func resetState() throws {
        hState = try Self.makeZeroState(layers: layers, hiddenSize: hiddenSize)
        cState = try Self.makeZeroState(layers: layers, hiddenSize: hiddenSize)
        lastToken = blankId
    }

    func decodeWithEOU(encoderOutput: MLMultiArray, validOutLen: Int) throws -> EouDecodeResult {
        var predictedIds: [Int] = []
        var predictedFrames: [Int] = []
        var eouDetected = false

        let totalT = encoderOutput.shape[2].intValue
        let hiddenDim = encoderOutput.shape[1].intValue
        let maxT = min(validOutLen, totalT)

        outerLoop: for t in 0..<maxT {
            let encoderStep = try extractEncoderStep(from: encoderOutput, timeIndex: t, hiddenDim: hiddenDim)
            var symbolsAdded = 0
            while symbolsAdded < maxSymbolsPerStep {
                let step = try runStep(encoderStep: encoderStep)
                if step.tokenId == blankId {
                    break
                } else if step.tokenId == eouId {
                    eouDetected = true
                    break outerLoop
                } else {
                    predictedIds.append(Int(step.tokenId))
                    predictedFrames.append(t)
                    lastToken = step.tokenId
                    hState = step.hOut
                    cState = step.cOut
                    symbolsAdded += 1
                }
            }
        }
        return EouDecodeResult(tokenIds: predictedIds, tokenFrames: predictedFrames, eouDetected: eouDetected)
    }

    private func runStep(encoderStep: MLMultiArray) throws -> (tokenId: Int32, hOut: MLMultiArray, cOut: MLMultiArray) {
        let targets = try MLMultiArray(shape: [1, 1], dataType: .int32)
        targets[0] = NSNumber(value: lastToken)
        let targetLength = try MLMultiArray(shape: [1], dataType: .int32)
        targetLength[0] = 1

        let decoderInput = try MLDictionaryFeatureProvider(dictionary: [
            "targets": MLFeatureValue(multiArray: targets),
            "target_length": MLFeatureValue(multiArray: targetLength),
            "h_in": MLFeatureValue(multiArray: hState),
            "c_in": MLFeatureValue(multiArray: cState),
        ])
        let decoderOutput = try decoderModel.prediction(from: decoderInput)
        guard let decoderArray = decoderOutput.featureValue(for: "decoder")?.multiArrayValue,
              let hOut = decoderOutput.featureValue(for: "h_out")?.multiArrayValue,
              let cOut = decoderOutput.featureValue(for: "c_out")?.multiArrayValue else {
            throw BuilderHelmAudioError.modelLoadFailed("Parakeet EOU decoder missing expected outputs")
        }

        let decoderStep = (decoderArray.shape.count == 3 && decoderArray.shape[2].intValue > 1)
            ? try sliceLastFrame(decoderArray)
            : decoderArray

        let jointInput = try MLDictionaryFeatureProvider(dictionary: [
            "encoder_step": MLFeatureValue(multiArray: encoderStep),
            "decoder_step": MLFeatureValue(multiArray: decoderStep),
        ])
        let jointOutput = try jointModel.prediction(from: jointInput)
        guard let tokenArray = jointOutput.featureValue(for: "token_id")?.multiArrayValue else {
            throw BuilderHelmAudioError.modelLoadFailed("Parakeet EOU joint missing token_id output")
        }
        return (tokenId: tokenArray[0].int32Value, hOut: hOut, cOut: cOut)
    }

    private func extractEncoderStep(from encoderOutput: MLMultiArray, timeIndex: Int, hiddenDim: Int) throws -> MLMultiArray {
        let stepArray = try MLMultiArray(shape: [1, NSNumber(value: hiddenDim), 1], dataType: .float32)
        let dstPtr = stepArray.dataPointer.bindMemory(to: Float.self, capacity: hiddenDim)
        let stride1 = encoderOutput.strides[1].intValue
        let stride2 = encoderOutput.strides[2].intValue
        if encoderOutput.dataType == .float32 {
            let srcPtr = encoderOutput.dataPointer.bindMemory(to: Float.self, capacity: encoderOutput.count)
            for c in 0..<hiddenDim {
                dstPtr[c] = srcPtr[c * stride1 + timeIndex * stride2]
            }
        } else {
            for c in 0..<hiddenDim {
                dstPtr[c] = encoderOutput[[0, NSNumber(value: c), NSNumber(value: timeIndex)]].floatValue
            }
        }
        return stepArray
    }

    private func sliceLastFrame(_ input: MLMultiArray) throws -> MLMultiArray {
        let hiddenDim = input.shape[1].intValue
        let lastT = input.shape[2].intValue - 1
        let output = try MLMultiArray(shape: [1, NSNumber(value: hiddenDim), 1], dataType: .float32)
        let dstPtr = output.dataPointer.bindMemory(to: Float.self, capacity: hiddenDim)
        let stride1 = input.strides[1].intValue
        let stride2 = input.strides[2].intValue
        if input.dataType == .float32 {
            let srcPtr = input.dataPointer.bindMemory(to: Float.self, capacity: input.count)
            for c in 0..<hiddenDim {
                dstPtr[c] = srcPtr[c * stride1 + lastT * stride2]
            }
        } else {
            for c in 0..<hiddenDim {
                dstPtr[c] = input[[0, NSNumber(value: c), NSNumber(value: lastT)]].floatValue
            }
        }
        return output
    }
}
