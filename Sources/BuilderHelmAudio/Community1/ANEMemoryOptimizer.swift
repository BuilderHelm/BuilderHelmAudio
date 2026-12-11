// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

import Accelerate
import CoreML
import Foundation

/// ANE-optimized memory management shared by the diarization, ASR and VAD pipelines.
final class ANEMemoryOptimizer {
    // Use shared ANE constants
    static let aneAlignment = ANEMemoryUtils.aneAlignment
    static let aneTileSize = ANEMemoryUtils.aneTileSize

    private var bufferPool: [String: MLMultiArray] = [:]
    private let bufferLock = NSLock()

    init() {}

    /// Create ANE-aligned MLMultiArray with optimized memory layout
    func createAlignedArray(
        shape: [NSNumber],
        dataType: MLMultiArrayDataType
    ) throws -> MLMultiArray {
        do {
            return try ANEMemoryUtils.createAlignedArray(
                shape: shape,
                dataType: dataType,
                zeroClear: true
            )
        } catch let error as ANEMemoryUtils.ANEMemoryError {
            throw error
        } catch {
            throw ANEMemoryUtils.ANEMemoryError.allocationFailed
        }
    }

    /// Calculate optimal strides for ANE tile processing
    private func calculateOptimalStrides(
        for shape: [NSNumber],
        dataType: MLMultiArrayDataType
    ) -> [NSNumber] {
        return ANEMemoryUtils.calculateOptimalStrides(for: shape)
    }

    /// Get or create a reusable buffer from pool
    func getPooledBuffer(
        key: String,
        shape: [NSNumber],
        dataType: MLMultiArrayDataType
    ) throws -> MLMultiArray {
        bufferLock.lock()
        defer { bufferLock.unlock() }

        if let existing = bufferPool[key] {
            // Verify shape matches
            if existing.shape == shape && existing.dataType == dataType {
                return existing
            }
        }

        // Create new buffer
        let buffer = try createAlignedArray(shape: shape, dataType: dataType)
        bufferPool[key] = buffer
        return buffer
    }

    /// Optimized float copy into a float32 MLMultiArray with optional zero-padding.
    func optimizedCopy<C>(
        from source: C,
        to destination: MLMultiArray,
        offset: Int = 0,
        pad: Bool = false
    ) where C: Collection, C.Element == Float {
        guard destination.dataType == .float32 else { return }

        let destPtr = destination.dataPointer.assumingMemoryBound(to: Float.self)
        let count = min(source.count, destination.count - offset)

        if count > 0 {
            if let array = source as? [Float] {
                array.withUnsafeBufferPointer { srcBuffer in
                    vDSP_mmov(
                        srcBuffer.baseAddress!,
                        destPtr.advanced(by: offset),
                        vDSP_Length(count),
                        vDSP_Length(1),
                        vDSP_Length(1),
                        vDSP_Length(count)
                    )
                }
            } else if let slice = source as? ArraySlice<Float> {
                slice.withUnsafeBufferPointer { srcBuffer in
                    vDSP_mmov(
                        srcBuffer.baseAddress!,
                        destPtr.advanced(by: offset),
                        vDSP_Length(count),
                        vDSP_Length(1),
                        vDSP_Length(1),
                        vDSP_Length(count)
                    )
                }
            } else if let contiguous = source as? ContiguousArray<Float> {
                contiguous.withUnsafeBufferPointer { srcBuffer in
                    vDSP_mmov(
                        srcBuffer.baseAddress!,
                        destPtr.advanced(by: offset),
                        vDSP_Length(count),
                        vDSP_Length(1),
                        vDSP_Length(1),
                        vDSP_Length(count)
                    )
                }
            } else {
                var destIndex = offset
                for element in source.prefix(count) {
                    destPtr[destIndex] = element
                    destIndex += 1
                }
            }
        }

        if pad {
            let padStart = offset + count
            let remaining = destination.count - padStart
            if remaining > 0 {
                vDSP_vclr(destPtr.advanced(by: padStart), 1, vDSP_Length(remaining))
            }
        }
    }
}

/// Extension for MLMultiArray to enable zero-copy operations
extension MLMultiArray {
    /// Prefetch data to Neural Engine (iOS 17+/macOS 14+)
    func prefetchToNeuralEngine() {
        // Trigger ANE prefetch by accessing first and last elements
        // This causes the ANE to initiate DMA transfer
        if count > 0 {
            _ = self[0]
            _ = self[count - 1]
        }
    }
}

/// Zero-copy feature provider for chaining models
final class ZeroCopyDiarizerFeatureProvider: NSObject, MLFeatureProvider {
    private let features: [String: MLFeatureValue]

    init(features: [String: MLFeatureValue]) {
        self.features = features
        super.init()
    }

    var featureNames: Set<String> {
        Set(features.keys)
    }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        features[featureName]
    }
}
