import CoreML
import Foundation

/// Runs iterative denoising using the exported diffusion LM Core ML model.
public final class DiffusionEngine: @unchecked Sendable {
    private let model: MLModel
    private let hiddenSize: Int
    private let maxSequenceLength: Int

    /// - Parameters:
    ///   - hiddenSize: Last dimension of `noisy_tokens` / `denoised` (default 512 per implementation guide).
    ///   - maxSequenceLength: Upper bound for sequence length (default 512).
    public init(
        configuration: MLModelConfiguration,
        lmPackageURL: URL,
        /// Must match exported LM last dim (Qwen3-0.6B in k2-fsa/OmniVoice uses 1024).
        hiddenSize: Int = 1024,
        maxSequenceLength: Int = 512
    ) throws {
        self.model = try MLModelLoader.loadMlpackage(at: lmPackageURL, configuration: configuration)
        self.hiddenSize = hiddenSize
        self.maxSequenceLength = maxSequenceLength
    }

    public func denoise(
        tokens: [Int32],
        speakerEmbedding: MLMultiArray?,
        instructTokens: [Int32]?,
        steps: Int
    ) async throws -> MLMultiArray {
        let seqLen = min(max(tokens.count, instructTokens?.count ?? 0), maxSequenceLength)
        guard seqLen > 0 else {
            throw OmniVoiceError.tokenizeFailed("No tokens.")
        }

        let textPadded = Self.pad(tokens, to: seqLen)
        let instructPadded: [Int32]?
        if let ins = instructTokens {
            instructPadded = Self.pad(ins, to: seqLen)
        } else {
            instructPadded = nil
        }

        var noisy = try MLMultiArrayFactory.gaussianNoiseTensor(batch: 1, time: seqLen, hidden: hiddenSize)

        for step in 0..<max(steps, 1) {
            let t = 1.0 - Float(step + 1) / Float(max(steps, 1))
            let timestep = try MLMultiArrayFactory.floatVector1(t)
            let textArr = try MLMultiArrayFactory.int32Vector(textPadded)

            var features: [String: MLFeatureValue] = [
                OmniVoiceModelNames.LMFeature.noisyTokens: MLFeatureValue(multiArray: noisy),
                OmniVoiceModelNames.LMFeature.textTokens: MLFeatureValue(multiArray: textArr),
                OmniVoiceModelNames.LMFeature.timestep: MLFeatureValue(multiArray: timestep),
            ]

            if let ins = instructPadded,
               model.modelDescription.inputDescriptionsByName[OmniVoiceModelNames.LMFeature.instructTokens] != nil {
                let insArr = try MLMultiArrayFactory.int32Vector(ins)
                features[OmniVoiceModelNames.LMFeature.instructTokens] = MLFeatureValue(multiArray: insArr)
            }

            if let emb = speakerEmbedding,
               model.modelDescription.inputDescriptionsByName[OmniVoiceModelNames.LMFeature.speakerEmbedding] != nil {
                features[OmniVoiceModelNames.LMFeature.speakerEmbedding] = MLFeatureValue(multiArray: emb)
            }

            let filtered = try Self.filterFeatures(features, model: model)
            let provider = try MLDictionaryFeatureProvider(dictionary: filtered)
            let out = try await model.prediction(from: provider)
            guard let denoised = out.featureValue(for: OmniVoiceModelNames.LMFeature.denoised)?.multiArrayValue else {
                if let first = out.featureNames.first,
                   let v = out.featureValue(for: first)?.multiArrayValue {
                    noisy = v
                    continue
                }
                throw OmniVoiceError.unexpectedOutput("Missing denoised output.")
            }
            noisy = denoised
        }

        return noisy
    }

    public func denoise(tokens: [Int32], steps: Int) async throws -> MLMultiArray {
        try await denoise(tokens: tokens, speakerEmbedding: nil, instructTokens: nil, steps: steps)
    }

    private static func pad(_ ids: [Int32], to length: Int, padId: Int32 = 0) -> [Int32] {
        if ids.count >= length { return Array(ids.prefix(length)) }
        return ids + [Int32](repeating: padId, count: length - ids.count)
    }

    private static func filterFeatures(
        _ features: [String: MLFeatureValue],
        model: MLModel
    ) throws -> [String: MLFeatureValue] {
        let allowed = Set(model.modelDescription.inputDescriptionsByName.keys)
        var out: [String: MLFeatureValue] = [:]
        for (k, v) in features where allowed.contains(k) {
            out[k] = v
        }
        if out.isEmpty {
            throw OmniVoiceError.inferenceFailed("No matching input features for diffusion model.")
        }
        return out
    }
}
