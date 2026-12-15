import CoreML
import Foundation

/// Knobs of upstream `OmniVoiceGenerationConfig` that the decoder uses (same defaults).
public struct MaskedDecodingOptions: Sendable {
    public var numSteps: Int = 32
    public var guidanceScale: Float = 2.0
    public var tShift: Float = 0.1
    public var layerPenaltyFactor: Float = 5.0
    public var positionTemperature: Float = 5.0

    public init() {}
}

/// Iterative masked decoding over `OmniVoice_GeneratorStep.mlpackage`.
///
/// Port of upstream `OmniVoice._generate_iterative` (k2-fsa/OmniVoice) for one item:
/// row 0 of the batch is the conditional sequence (style + text prompt, then the target
/// audio frames), row 1 the unconditional one (target frames only); each step runs the
/// model once, combines the rows with classifier-free guidance and fills in the
/// most confident still-masked codes.
final class MaskedDecoder: @unchecked Sendable {
    static let codebooks = 8
    static let vocabulary = 1025
    static let maskID: Int32 = 1024

    private let model: MLModel
    let maxSequenceLength: Int

    init(configuration: MLModelConfiguration, generatorPackageURL: URL) throws {
        self.model = try MLModelLoader.loadMlpackage(at: generatorPackageURL, configuration: configuration)
        let constraint = model.modelDescription.inputDescriptionsByName["input_ids"]?.multiArrayConstraint
        let upper = constraint?.shapeConstraint.sizeRangeForDimension.last?.rangeValue
        if let upper, upper.length > 0 {
            self.maxSequenceLength = upper.location + upper.length - 1
        } else {
            self.maxSequenceLength = constraint?.shape.last?.intValue ?? 1024
        }
    }

    /// Returns the generated codes, row-major `[codebook][frame]` (`8 × targetFrames`).
    func decode<R: RandomNumberGenerator>(
        prompt: [Int32],
        targetFrames: Int,
        options: MaskedDecodingOptions,
        rng: inout R
    ) async throws -> [Int32] {
        let C = Self.codebooks, V = Self.vocabulary, T = targetFrames
        let cLen = prompt.count + T
        let S = cLen
        guard T > 0 else { throw OmniVoiceError.inferenceFailed("No audio frames to generate.") }
        guard S <= maxSequenceLength else {
            throw OmniVoiceError.inferenceFailed(
                "Text is too long for one pass (\(S) positions, model limit \(maxSequenceLength)). Split it into shorter sentences."
            )
        }

        let inputIDs = try MLMultiArray(shape: [2, NSNumber(value: C), NSNumber(value: S)], dataType: .int32)
        let audioMask = try MLMultiArray(shape: [2, NSNumber(value: S)], dataType: .float32)
        let attention = try MLMultiArray(shape: [2, 1, NSNumber(value: S), NSNumber(value: S)], dataType: .float32)

        let ids = inputIDs.dataPointer.assumingMemoryBound(to: Int32.self)
        let am = audioMask.dataPointer.assumingMemoryBound(to: Float.self)
        let att = attention.dataPointer.assumingMemoryBound(to: Float.self)
        @inline(__always) func idIndex(_ b: Int, _ c: Int, _ s: Int) -> Int { (b * C + c) * S + s }

        // Everything starts as MASK (upstream pads with audio_mask_id too).
        for i in 0..<(2 * C * S) { ids[i] = Self.maskID }
        for c in 0..<C {
            for (s, tok) in prompt.enumerated() { ids[idIndex(0, c, s)] = tok }
        }
        for i in 0..<(2 * S) { am[i] = 0 }
        for s in prompt.count..<cLen { am[s] = 1 }          // cond: target frames are audio
        for s in 0..<T { am[S + s] = 1 }                    // uncond: target frames first
        for i in 0..<(2 * S * S) { att[i] = 0 }
        for q in 0..<cLen { for k in 0..<cLen { att[q * S + k] = 1 } }
        let u0 = S * S
        for q in 0..<T { for k in 0..<T { att[u0 + q * S + k] = 1 } }
        if S > T { for d in T..<S { att[u0 + d * S + d] = 1 } }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: inputIDs),
            "audio_mask": MLFeatureValue(multiArray: audioMask),
            "attention_mask": MLFeatureValue(multiArray: attention),
        ])

        var tokens = [Int32](repeating: Self.maskID, count: C * T)
        let schedule = Self.schedule(totalMasked: C * T, numSteps: options.numSteps, tShift: options.tShift)

        var cond = [Float](repeating: 0, count: V)
        var uncond = [Float](repeating: 0, count: V)
        var scores = [Float](repeating: -.infinity, count: C * T)
        var predictions = [Int32](repeating: 0, count: C * T)

        let trace = ProcessInfo.processInfo.environment["OMNIVOICE_TRACE"] == "1"
        var modelSeconds = 0.0, scoringSeconds = 0.0
        for k in schedule where k > 0 {
            let t0 = Date()
            let out = try await model.prediction(from: provider)
            let t1 = Date()
            defer {
                modelSeconds += t1.timeIntervalSince(t0)
                scoringSeconds += Date().timeIntervalSince(t1)
            }
            guard let logits = out.featureValue(for: "logits")?.multiArrayValue else {
                throw OmniVoiceError.unexpectedOutput("GeneratorStep returned no logits.")
            }
            try Self.withFloatLogits(logits) { lp, strides in
                for c in 0..<C {
                    for t in 0..<T {
                        let flat = c * T + t
                        guard tokens[flat] == Self.maskID else { scores[flat] = -.infinity; continue }
                        let condBase = 0 * strides[0] + c * strides[1] + (cLen - T + t) * strides[2]
                        let uncondBase = 1 * strides[0] + c * strides[1] + t * strides[2]
                        for v in 0..<V {
                            cond[v] = lp[condBase + v * strides[3]]
                            uncond[v] = lp[uncondBase + v * strides[3]]
                        }
                        Self.logSoftmax(&cond)
                        Self.logSoftmax(&uncond)
                        let g = options.guidanceScale
                        if g != 0 {
                            for v in 0..<V { cond[v] = cond[v] + g * (cond[v] - uncond[v]) }
                            Self.logSoftmax(&cond)
                        }
                        cond[Int(Self.maskID)] = -.infinity
                        var best = 0
                        var bestValue = -Float.infinity
                        for v in 0..<V where cond[v] > bestValue {
                            bestValue = cond[v]
                            best = v
                        }
                        predictions[flat] = Int32(best)
                        var score = bestValue - Float(c) * options.layerPenaltyFactor
                        if options.positionTemperature > 0 {
                            score = score / options.positionTemperature + Self.gumbel(&rng)
                        }
                        scores[flat] = score
                    }
                }
            }

            let chosen = Self.topIndices(scores, k)
            for flat in chosen {
                tokens[flat] = predictions[flat]
                let c = flat / T, t = flat % T
                ids[idIndex(0, c, cLen - T + t)] = predictions[flat]
                ids[idIndex(1, c, t)] = predictions[flat]
            }
        }
        if trace {
            print(String(format: "[OmniVoiceKit] S=%d frames=%d steps=%d model %.2fs scoring %.2fs", S, T, schedule.count, modelSeconds, scoringSeconds))
        }
        return tokens
    }

    // MARK: - Helpers

    /// Codes unmasked per step (upstream: shifted time steps, last step takes the rest).
    static func schedule(totalMasked: Int, numSteps: Int, tShift: Float) -> [Int] {
        let n = max(1, numSteps)
        let ts: [Double] = (0...n).map { i in
            let t = Double(i) / Double(n)
            let shift = Double(tShift)
            return shift * t / (1 + (shift - 1) * t)
        }
        var remaining = totalMasked
        var out: [Int] = []
        for step in 0..<n {
            let count: Int
            if step == n - 1 {
                count = remaining
            } else {
                count = min(Int((Double(totalMasked) * (ts[step + 1] - ts[step])).rounded(.up)), remaining)
            }
            out.append(count)
            remaining -= count
        }
        return out
    }

    static func logSoftmax(_ x: inout [Float]) {
        var m = -Float.infinity
        for v in x where v > m { m = v }
        var sum: Float = 0
        for v in x { sum += expf(v - m) }
        let lse = m + logf(sum)
        for i in x.indices { x[i] -= lse }
    }

    static func gumbel<R: RandomNumberGenerator>(_ rng: inout R) -> Float {
        let u = Float.random(in: 0..<1, using: &rng)
        return -logf(-logf(u + 1e-10) + 1e-10)
    }

    /// Indices of the `k` largest finite scores, highest first.
    static func topIndices(_ scores: [Float], _ k: Int) -> [Int] {
        let candidates = scores.indices.filter { scores[$0].isFinite }
        return Array(candidates.sorted { scores[$0] > scores[$1] }.prefix(k))
    }

    private static func withFloatLogits(
        _ array: MLMultiArray,
        _ body: (UnsafePointer<Float>, [Int]) throws -> Void
    ) throws {
        let strides = array.strides.map(\.intValue)
        guard array.shape.count == 4, strides.count == 4 else {
            throw OmniVoiceError.unexpectedOutput("GeneratorStep logits must be [2, 8, S, 1025].")
        }
        switch array.dataType {
        case .float32:
            try body(array.dataPointer.assumingMemoryBound(to: Float.self), strides)
        case .float16:
            // The GPU path can hand back Float16 even though the model declares Float32.
            let n = array.shape[0].intValue * strides[0]
            let half = UnsafeBufferPointer(start: array.dataPointer.assumingMemoryBound(to: Float16.self), count: n)
            let widened = half.map(Float.init)
            try widened.withUnsafeBufferPointer { try body($0.baseAddress!, strides) }
        default:
            throw OmniVoiceError.unexpectedOutput("GeneratorStep logits have an unsupported data type.")
        }
    }
}
