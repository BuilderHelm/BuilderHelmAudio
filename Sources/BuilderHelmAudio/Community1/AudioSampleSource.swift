import AVFoundation
import CoreMedia
import Foundation
import ParakeetRuntime

protocol AudioSampleSource: Sendable {
    var sampleCount: Int { get }
    /// Copies up to `count` samples starting at `offset`, zero-padding any tail past `sampleCount`.
    func copySamples(into destination: UnsafeMutablePointer<Float>, offset: Int, count: Int) throws
}

struct ArrayAudioSampleSource: AudioSampleSource {
    let samples: [Float]
    var sampleCount: Int { samples.count }

    func copySamples(into destination: UnsafeMutablePointer<Float>, offset: Int, count: Int) throws {
        guard count > 0 else { return }
        let clampedOffset = max(0, min(offset, samples.count))
        let available = max(0, min(count, samples.count - clampedOffset))
        if available > 0 {
            samples.withUnsafeBufferPointer { buffer in
                destination.update(from: buffer.baseAddress!.advanced(by: clampedOffset), count: available)
            }
        }
        if available < count {
            destination.advanced(by: available).update(repeating: 0, count: count - available)
        }
    }
}

/// Random access for overlapping diarization windows without retaining a whole recording in memory.
struct DiskBackedAudioSampleSource: AudioSampleSource {
    private let bytes: Data
    var sampleCount: Int { bytes.count / MemoryLayout<Float>.stride }

    init(file: URL, scratchFile: URL) async throws {
        guard FileManager.default.createFile(atPath: scratchFile.path, contents: nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        let handle = try FileHandle(forWritingTo: scratchFile)
        defer { try? handle.close() }
        if let reader = try? ParakeetAudio.Reader(file) {
            while true {
                try Task.checkCancellation()
                let samples = try reader.read(32_768)
                if samples.isEmpty { break }
                try samples.withUnsafeBytes { try handle.write(contentsOf: $0) }
            }
        } else {
            try await Self.copyAudioTrack(from: file, to: handle)
        }
        bytes = try Data(contentsOf: scratchFile, options: [.alwaysMapped])
    }

    private static func copyAudioTrack(from file: URL, to handle: FileHandle) async throws {
        let asset = AVURLAsset(url: file)
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else {
            throw BuilderHelmAudioError.unsupportedAudio("The file has no audio track")
        }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16_000, AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ])
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw BuilderHelmAudioError.unsupportedAudio("Cannot decode the audio track") }
        reader.add(output)
        guard reader.startReading() else {
            throw reader.error ?? BuilderHelmAudioError.unsupportedAudio("Cannot read the audio track")
        }
        defer { if reader.status == .reading { reader.cancelReading() } }
        while let sample = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            guard let block = CMSampleBufferGetDataBuffer(sample) else { continue }
            var data = Data(count: CMBlockBufferGetDataLength(block))
            guard !data.isEmpty else { continue }
            let status = data.withUnsafeMutableBytes { bytes in
                CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: bytes.count, destination: bytes.baseAddress!)
            }
            guard status == kCMBlockBufferNoErr else {
                throw BuilderHelmAudioError.unsupportedAudio("Cannot copy decoded audio")
            }
            try handle.write(contentsOf: data)
        }
        try Task.checkCancellation()
        guard reader.status == .completed else {
            throw reader.error ?? BuilderHelmAudioError.unsupportedAudio("Audio decoding stopped early")
        }
    }

    func copySamples(into destination: UnsafeMutablePointer<Float>, offset: Int, count: Int) throws {
        guard count > 0 else { return }
        let total = sampleCount
        let clampedOffset = max(0, min(offset, total))
        let available = max(0, min(count, total - clampedOffset))
        if available > 0 {
            bytes.withUnsafeBytes { buffer in
                let samples = buffer.bindMemory(to: Float.self)
                destination.update(from: samples.baseAddress!.advanced(by: clampedOffset), count: available)
            }
        }
        if available < count {
            destination.advanced(by: available).update(repeating: 0, count: count - available)
        }
    }
}
