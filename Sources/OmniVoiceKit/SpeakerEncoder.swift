import AVFoundation
import CoreML
import Foundation

/// Encodes reference audio into a speaker embedding for voice cloning.
public final class SpeakerEncoder: @unchecked Sendable {
    private let model: MLModel
    private let preferredInputName: String

    public init(configuration: MLModelConfiguration, encoderPackageURL: URL) throws {
        self.model = try MLModelLoader.loadMlpackage(at: encoderPackageURL, configuration: configuration)
        if let first = model.modelDescription.inputDescriptionsByName.keys.first {
            self.preferredInputName = first
        } else {
            throw OmniVoiceError.modelLoadFailed("Speaker encoder has no inputs.")
        }
    }

    public func encode(audio: AVAudioPCMBuffer) async throws -> MLMultiArray {
        let samples = try AudioProcessor.monoFloatSamples(from: audio)
        guard !samples.isEmpty else {
            throw OmniVoiceError.invalidAudioFormat
        }
        let inputArray = try Self.packAudioInput(samples: samples, model: model, inputName: preferredInputName)
        let features = [preferredInputName: MLFeatureValue(multiArray: inputArray)]
        let provider = try MLDictionaryFeatureProvider(dictionary: features)
        let out = try await model.prediction(from: provider)
        guard let firstOut = out.featureNames.first,
              let emb = out.featureValue(for: firstOut)?.multiArrayValue
        else {
            throw OmniVoiceError.unexpectedOutput("Speaker encoder produced no output.")
        }
        return emb
    }

    /// Packs mono samples into the first input tensor; truncates/pads to the expected length when fixed.
    private static func packAudioInput(samples: [Float], model: MLModel, inputName: String) throws -> MLMultiArray {
        guard let desc = model.modelDescription.inputDescriptionsByName[inputName],
              let multi = desc.multiArrayConstraint
        else {
            // Fallback: [1, 1, N]
            let n = min(samples.count, 160_000)
            let trimmed = Array(samples.prefix(n))
            return try MLMultiArrayFactory.floatTensor3(1, 1, trimmed.count) { _, _, k in trimmed[k] }
        }

        let shape = multi.shape.map { $0.intValue }
        let total = shape.reduce(1, *)
        guard total > 0 else {
            throw OmniVoiceError.inferenceFailed("Invalid speaker encoder input shape.")
        }

        var flat = samples
        if flat.count > total {
            flat = Array(flat.prefix(total))
        } else if flat.count < total {
            flat.append(contentsOf: [Float](repeating: 0, count: total - flat.count))
        }

        let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        for i in 0..<total {
            a[i] = NSNumber(value: flat[i])
        }
        return a
    }
}
