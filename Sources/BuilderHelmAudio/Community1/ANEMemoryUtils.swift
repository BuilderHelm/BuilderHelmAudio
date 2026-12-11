// Adapted from FluidAudio v0.18.6. Licensed under Apache-2.0.
// https://github.com/FluidInference/FluidAudio/tree/v0.18.6
// See FluidAudio-LICENSE.txt for license terms.

import Accelerate
import CoreML
import Darwin
import Foundation

/// Shared ANE optimization utilities for all ML pipelines
enum ANEMemoryUtils {

    /// ANE requires 64-byte alignment for optimal DMA transfers
    static let aneAlignment = 64

    /// ANE tile size for matrix operations
    static let aneTileSize = 16

    /// Errors that can occur during ANE memory operations
    enum ANEMemoryError: Error, LocalizedError {
        case allocationFailed
        case invalidShape
        case unsupportedDataType
        case invalidArrayBounds

        var errorDescription: String? {
            switch self {
            case .allocationFailed:
                return "Failed to allocate ANE-aligned memory."
            case .invalidShape:
                return "Invalid shape for ANE-aligned array."
            case .unsupportedDataType:
                return "Unsupported MLMultiArray data type for ANE memory operation."
            case .invalidArrayBounds:
                return "Array bounds exceeded for zero-copy view."
            }
        }
    }

    /// Create ANE-aligned MLMultiArray with optimized memory layout
    static func createAlignedArray(
        shape: [NSNumber],
        dataType: MLMultiArrayDataType,
        zeroClear: Bool = true
    ) throws -> MLMultiArray {
        // Calculate element size
        let elementSize = getElementSize(for: dataType)

        // Calculate optimal strides for ANE
        let strides = calculateOptimalStrides(for: shape)

        // Calculate actual elements needed based on strides (accounts for padding)
        // The total elements needed is the stride of the first dimension times the first dimension size
        let totalElementsNeeded: Int
        if !shape.isEmpty {
            totalElementsNeeded = strides[0].intValue * shape[0].intValue
        } else {
            totalElementsNeeded = 0
        }

        // Align the allocation size to ANE requirements
        let bytesNeeded = totalElementsNeeded * elementSize
        // Ensure at least one alignment unit is allocated even for empty arrays
        let alignedBytes = max(aneAlignment, ((bytesNeeded + aneAlignment - 1) / aneAlignment) * aneAlignment)

        // Allocate page-aligned memory for ANE DMA
        var alignedPointer: UnsafeMutableRawPointer?
        let result = posix_memalign(&alignedPointer, aneAlignment, alignedBytes)

        guard result == 0, let pointer = alignedPointer else {
            throw ANEMemoryError.allocationFailed
        }

        // Zero-initialize the memory if requested
        if zeroClear {
            memset(pointer, 0, alignedBytes)
        }

        // Create MLMultiArray with aligned memory
        do {
            return try MLMultiArray(
                dataPointer: pointer, shape: shape, dataType: dataType, strides: strides,
                deallocator: { Darwin.free($0) }
            )
        } catch {
            Darwin.free(pointer)
            throw error
        }
    }

    /// Calculate optimal strides for ANE tile processing
    static func calculateOptimalStrides(for shape: [NSNumber]) -> [NSNumber] {
        var strides: [Int] = []
        var currentStride = 1

        // Calculate strides from last dimension to first
        for i in (0..<shape.count).reversed() {
            strides.insert(currentStride, at: 0)
            let dimSize = shape[i].intValue

            // Align dimension stride to ANE tile boundaries when beneficial
            if i == shape.count - 1 && dimSize % aneTileSize != 0 {
                // Pad the innermost dimension to tile boundary
                let paddedSize = ((dimSize + aneTileSize - 1) / aneTileSize) * aneTileSize
                currentStride *= paddedSize
            } else {
                currentStride *= dimSize
            }
        }

        return strides.map { NSNumber(value: $0) }
    }

    /// Get element size in bytes for a given data type
    static func getElementSize(for dataType: MLMultiArrayDataType) -> Int {
        switch dataType {
        case .float16:
            return 2
        case .float32, .float:
            return 4
        case .float64, .double:
            return 8
        case .int32:
            return MemoryLayout<Int32>.stride
        @unknown default:
            // MLMultiArrayDataType.int8 (0x20008) is available on newer SDKs (Xcode 16.3+).
            if dataType.rawValue == 0x20008 {
                return MemoryLayout<Int8>.stride
            }
            return MemoryLayout<Float>.stride
        }
    }
}
