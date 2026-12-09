import Accelerate
import Foundation

/// Audio feature extractor and energy-based chunker matching Hugging Face's `CohereAsrFeatureExtractor`.
final class CohereMelFrontend: @unchecked Sendable {
    static let sampleRate = 16_000
    static let nFFT = 512
    static let halfFFT = nFFT / 2
    static let freqBins = halfFFT + 1 // 257
    static let winLength = 400
    static let hopLength = 160
    static let melBins = 128
    static let windowFrames = 3_500
    static let maxChunkSamples = 35 * sampleRate // 560,000
    static let fastPathSamples = 30 * sampleRate // 480,000 (max_audio_clip_s - overlap_chunk_second)
    static let overlapSearchSamples = 5 * sampleRate // 80,000
    static let minEnergyWindowSamples = 1_600
    static let preemphasis: Float = 0.97
    static let dither: Float = 1e-5
    static let logZeroGuard: Float = 5.960464477539063e-8 // 2^-24
    static let normEpsilon: Float = 1e-5

    private static let log2N: vDSP_Length = 9 // 2^9 = 512

    /// 512-sample FFT window with a symmetric 400-sample Hann window centered inside.
    private let paddedWindow: [Float]
    /// Mel filterbank in `(257, 128)` row-major layout for `power(T, 257) * melFilters(257, 128)`.
    private let melFiltersRowMajor: [Float]
    private let fftSetup: FFTSetup

    init() {
        var window = [Float](repeating: 0, count: Self.nFFT)
        let leftPad = (Self.nFFT - Self.winLength) / 2 // 56
        let denom = Double(Self.winLength - 1)
        for i in 0..<Self.winLength {
            let value = 0.5 * (1.0 - cos(2.0 * Double.pi * Double(i) / denom))
            window[leftPad + i] = Float(value)
        }
        paddedWindow = window
        melFiltersRowMajor = Self.buildSlaneyMelFilterBank()
        guard let setup = vDSP_create_fftsetup(Self.log2N, FFTRadix(kFFTRadix2)) else {
            preconditionFailure("Failed to create 512-point vDSP FFT setup")
        }
        fftSetup = setup
    }

    deinit {
        vDSP_destroy_fftsetup(fftSetup)
    }

    /// Splits audio longer than 30 s into chunks of at most 35 s at low-energy boundaries,
    /// matching `CohereAsrFeatureExtractor._split_audio_chunks_energy`.
    static func splitChunks(_ samples: [Float]) -> [ArraySlice<Float>] {
        let total = samples.count
        guard total > 0 else { return [] }
        if total <= fastPathSamples {
            return [samples[0..<total]]
        }
        if total <= maxChunkSamples {
            return [samples[0..<total]]
        }
        var chunks: [ArraySlice<Float>] = []
        var idx = 0
        while idx < total {
            if idx + maxChunkSamples >= total {
                chunks.append(samples[idx..<total])
                break
            }
            let searchStart = max(idx, idx + maxChunkSamples - overlapSearchSamples)
            let searchEnd = min(idx + maxChunkSamples, total)
            let splitPoint: Int
            if searchEnd <= searchStart {
                splitPoint = idx + maxChunkSamples
            } else {
                splitPoint = findQuietestSplitPoint(samples, start: searchStart, end: searchEnd)
            }
            let clamped = max(idx + 1, min(splitPoint, total))
            chunks.append(samples[idx..<clamped])
            idx = clamped
        }
        return chunks
    }

    private static func findQuietestSplitPoint(_ samples: [Float], start: Int, end: Int) -> Int {
        let length = end - start
        if length <= minEnergyWindowSamples {
            return (start + end) / 2
        }
        var minEnergy = Float.infinity
        var quietest = start
        let upper = length - minEnergyWindowSamples
        var offset = 0
        while offset < upper {
            let windowStart = start + offset
            var rms: Float = 0
            samples.withUnsafeBufferPointer { buffer in
                vDSP_rmsqv(buffer.baseAddress! + windowStart, 1, &rms, vDSP_Length(minEnergyWindowSamples))
            }
            if rms < minEnergy {
                minEnergy = rms
                quietest = windowStart
            }
            offset += minEnergyWindowSamples
        }
        return quietest
    }

    /// Extracts normalized `(validFrames, 128)` log-mel features for a single chunk (`<= 35 s`).
    func extractFeatures(samples: ArraySlice<Float>, applyDither: Bool = true) -> (features: [Float], validFrames: Int) {
        let count = min(samples.count, Self.maxChunkSamples)
        let validFrames = min(count / Self.hopLength, Self.windowFrames)
        guard count > 0, validFrames > 0 else {
            return ([], 0)
        }

        // 1. Copy + optional deterministic dither + preemphasis into center-padded buffer.
        var padded = [Float](repeating: 0, count: count + Self.nFFT)
        let baseOffset = Self.halfFFT
        samples.withUnsafeBufferPointer { src in
            guard let ptr = src.baseAddress else { return }
            if applyDither {
                var rng = SplitMix64(seed: UInt64(count))
                var prev = ptr[0] + Self.dither * rng.nextNormal()
                padded[baseOffset] = prev
                for i in 1..<count {
                    let cur = ptr[i] + Self.dither * rng.nextNormal()
                    padded[baseOffset + i] = cur - Self.preemphasis * prev
                    prev = cur
                }
            } else {
                var prev = ptr[0]
                padded[baseOffset] = prev
                for i in 1..<count {
                    let cur = ptr[i]
                    padded[baseOffset + i] = cur - Self.preemphasis * prev
                    prev = cur
                }
            }
        }

        // 2. Framed 512-point real FFT power spectrogram -> (validFrames, 257).
        var power = [Float](repeating: 0, count: validFrames * Self.freqBins)
        var windowed = [Float](repeating: 0, count: Self.nFFT)
        var real = [Float](repeating: 0, count: Self.halfFFT)
        var imag = [Float](repeating: 0, count: Self.halfFFT)

        padded.withUnsafeBufferPointer { paddedBuf in
            paddedWindow.withUnsafeBufferPointer { winBuf in
                power.withUnsafeMutableBufferPointer { powerBuf in
                    real.withUnsafeMutableBufferPointer { realBuf in
                        imag.withUnsafeMutableBufferPointer { imagBuf in
                            var split = DSPSplitComplex(realp: realBuf.baseAddress!, imagp: imagBuf.baseAddress!)
                            let n = vDSP_Length(Self.nFFT)
                            let half = vDSP_Length(Self.halfFFT)
                            let scale: Float = 0.25 // vDSP_fft_zrip returns 2x DFT; |X|^2 = 0.25 * (re^2 + im^2)

                            for frame in 0..<validFrames {
                                let start = frame * Self.hopLength
                                vDSP_vmul(paddedBuf.baseAddress! + start, 1, winBuf.baseAddress!, 1, &windowed, 1, n)
                                windowed.withUnsafeBytes { raw in
                                    let complexPtr = raw.bindMemory(to: DSPComplex.self).baseAddress!
                                    vDSP_ctoz(complexPtr, 2, &split, 1, half)
                                }
                                vDSP_fft_zrip(fftSetup, &split, 1, Self.log2N, FFTDirection(FFT_FORWARD))

                                let outRow = powerBuf.baseAddress! + frame * Self.freqBins
                                let dc = realBuf[0]
                                let nyq = imagBuf[0]
                                outRow[0] = scale * dc * dc
                                outRow[Self.halfFFT] = scale * nyq * nyq
                                // Bins 1..<256
                                var bin = 1
                                while bin < Self.halfFFT {
                                    let re = realBuf[bin]
                                    let im = imagBuf[bin]
                                    outRow[bin] = scale * (re * re + im * im)
                                    bin += 1
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Mel projection: (validFrames, 257) x (257, 128) -> (validFrames, 128).
        var mel = [Float](repeating: 0, count: validFrames * Self.melBins)
        vDSP_mmul(
            power, 1,
            melFiltersRowMajor, 1,
            &mel, 1,
            vDSP_Length(validFrames),
            vDSP_Length(Self.melBins),
            vDSP_Length(Self.freqBins)
        )

        // 4. Natural log with zero guard: log(mel + 2^-24).
        var guardValue = Self.logZeroGuard
        let totalValues = validFrames * Self.melBins
        vDSP_vsadd(mel, 1, &guardValue, &mel, 1, vDSP_Length(totalValues))
        var n32 = Int32(totalValues)
        vvlogf(&mel, mel, &n32)

        // 5. Per-mel-bin zero-mean / Bessel-corrected std normalization across validFrames.
        if validFrames <= 1 {
            return ([Float](repeating: 0, count: totalValues), validFrames)
        }
        let invCount = 1.0 / Double(validFrames)
        let invBessel = 1.0 / Double(validFrames - 1)
        mel.withUnsafeMutableBufferPointer { buf in
            let ptr = buf.baseAddress!
            for m in 0..<Self.melBins {
                var sum = 0.0
                for t in 0..<validFrames {
                    sum += Double(ptr[t * Self.melBins + m])
                }
                let mean = sum * invCount
                var sqSum = 0.0
                for t in 0..<validFrames {
                    let diff = Double(ptr[t * Self.melBins + m]) - mean
                    sqSum += diff * diff
                }
                let denom = sqrt(sqSum * invBessel) + Double(Self.normEpsilon)
                let meanF = Float(mean)
                let invDenomF = Float(1.0 / denom)
                for t in 0..<validFrames {
                    let idx = t * Self.melBins + m
                    ptr[idx] = (ptr[idx] - meanF) * invDenomF
                }
            }
        }
        return (mel, validFrames)
    }

    /// Builds the Slaney-scale, Slaney-normalized triangular mel filterbank `(257, 128)` matching
    /// `transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney", dtype=np.float32)`.
    private static func buildSlaneyMelFilterBank() -> [Float] {
        let minLogHz = 1_000.0
        let minLogMel = 15.0
        let logStep = log(6.4) / 27.0

        func hzToMel(_ hz: Double) -> Double {
            hz >= minLogHz ? (minLogMel + log(hz / minLogHz) / logStep) : (3.0 * hz / 200.0)
        }
        func melToHz(_ mel: Double) -> Double {
            mel >= minLogMel ? (minLogHz * exp(logStep * (mel - minLogMel))) : (200.0 * mel / 3.0)
        }

        let melMin = hzToMel(0.0)
        let melMax = hzToMel(Double(sampleRate) / 2.0)
        let edgeCount = melBins + 2
        var filterFreqs = [Double](repeating: 0, count: edgeCount)
        for i in 0..<edgeCount {
            let mel = melMin + (melMax - melMin) * Double(i) / Double(edgeCount - 1)
            filterFreqs[i] = melToHz(mel)
        }

        var fftFreqs = [Double](repeating: 0, count: freqBins)
        let nyquist = Double(sampleRate / 2)
        for b in 0..<freqBins {
            fftFreqs[b] = nyquist * Double(b) / Double(freqBins - 1)
        }

        var bank = [Float](repeating: 0, count: freqBins * melBins)
        for m in 0..<melBins {
            let left = filterFreqs[m]
            let center = filterFreqs[m + 1]
            let right = filterFreqs[m + 2]
            let lowerWidth = center - left
            let upperWidth = right - center
            let enorm = Float(2.0 / (right - left))
            for b in 0..<freqBins {
                let f = fftFreqs[b]
                let down = (f - left) / lowerWidth
                let up = (right - f) / upperWidth
                let tri = Float(max(0.0, min(down, up)))
                bank[b * melBins + m] = tri * enorm
            }
        }
        return bank
    }

    private struct SplitMix64 {
        private var state: UInt64
        private var spare: Float?

        init(seed: UInt64) {
            state = seed &+ 0x9E37_79B9_7F4A_7C15
        }

        private mutating func nextUnitOpen() -> Double {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            let bits = (z ^ (z >> 31)) >> 11
            return (Double(bits) + 0.5) / Double(1 << 53)
        }

        mutating func nextNormal() -> Float {
            if let s = spare {
                spare = nil
                return s
            }
            let u1 = nextUnitOpen()
            let u2 = nextUnitOpen()
            let r = sqrt(-2.0 * log(u1))
            let theta = 2.0 * Double.pi * u2
            spare = Float(r * sin(theta))
            return Float(r * cos(theta))
        }
    }
}
