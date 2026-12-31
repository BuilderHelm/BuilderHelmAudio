import CoreML
import Foundation

/// Stateful Cohere decoder. Cross-attention keys/values and the self-attention cache live in one
/// `MLState` shared by both functions. `prefill` overwrites every slot, so the state is safely reused.
/// Packages with shorter windows name their functions after them, such as `prefill10` and `step10`.
final class CohereFastDecoder {
    static let promptLength = 6

    /// Tokens the self-attention cache holds, prompt included.
    let slots: Int

    private let prefillModel: MLModel
    private let stepModel: MLModel
    private let state: MLState
    private let promptArray: MLMultiArray
    private let tokenArray: MLMultiArray
    private let positionArray: MLMultiArray
    private var stepInputs: MLDictionaryFeatureProvider?

    init(url: URL, computeUnits: MLComputeUnits, seconds: Int? = nil) throws {
        func load(_ function: String) throws -> MLModel {
            let config = MLModelConfiguration()
            config.computeUnits = computeUnits
            config.functionName = function
            return try MLModel(contentsOf: url, configuration: config)
        }
        let suffix = seconds.map(String.init) ?? ""
        prefillModel = try load("prefill" + suffix)
        stepModel = try load("step" + suffix)
        // (1, heads, slots, head size)
        let shape = stepModel.modelDescription.stateDescriptionsByName["self_key_0"]?.stateConstraint?.bufferShape ?? []
        guard shape.count == 4, shape[2] > Self.promptLength else {
            throw BuilderHelmAudioError.invalidModelConfiguration("FastDecoder has no usable self-attention cache")
        }
        slots = shape[2]
        state = prefillModel.makeState()
        promptArray = try MLMultiArray(shape: [1, NSNumber(value: Self.promptLength)], dataType: .int32)
        tokenArray = try MLMultiArray(shape: [1, 1], dataType: .int32)
        positionArray = try MLMultiArray(shape: [1], dataType: .int32)
    }

    func prefill(prompt: [Int32], encoderStates: MLMultiArray, encoderLength: MLMultiArray) throws -> Int32 {
        guard prompt.count == Self.promptLength else {
            throw BuilderHelmAudioError.invalidModelConfiguration("FastDecoder expects a \(Self.promptLength)-token prompt, got \(prompt.count)")
        }
        for (i, token) in prompt.enumerated() { promptArray[i] = NSNumber(value: token) }
        let output = try prefillModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "token_ids": MLFeatureValue(multiArray: promptArray),
            "encoder_hidden_states": MLFeatureValue(multiArray: encoderStates),
            "encoder_length": MLFeatureValue(multiArray: encoderLength),
        ]), using: state)
        stepInputs = try MLDictionaryFeatureProvider(dictionary: [
            "token_id": MLFeatureValue(multiArray: tokenArray),
            "position": MLFeatureValue(multiArray: positionArray),
            "encoder_length": MLFeatureValue(multiArray: encoderLength),
        ])
        return try Self.token(output)
    }

    func step(token: Int32, position: Int) throws -> Int32 {
        guard let stepInputs else { throw BuilderHelmAudioError.modelLoadFailed("FastDecoder step called before prefill") }
        tokenArray.dataPointer.assumingMemoryBound(to: Int32.self)[0] = token
        positionArray.dataPointer.assumingMemoryBound(to: Int32.self)[0] = Int32(position)
        return try Self.token(stepModel.prediction(from: stepInputs, using: state))
    }

    private static func token(_ output: MLFeatureProvider) throws -> Int32 {
        guard let token = output.featureValue(for: "next_token")?.multiArrayValue,
              let peak = output.featureValue(for: "max_logit")?.multiArrayValue else {
            throw BuilderHelmAudioError.modelLoadFailed("Cohere decoder missing required outputs")
        }
        guard peak[0].floatValue.isFinite else {
            throw BuilderHelmAudioError.modelLoadFailed("Non-finite logits returned by Cohere decoder")
        }
        return token[0].int32Value
    }
}
