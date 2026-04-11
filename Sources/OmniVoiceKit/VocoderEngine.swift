import AVFoundation
import CoreML
import Foundation

/// Decodes latent features to a 24 kHz mono waveform using the vocoder Core ML model.
public final class VocoderEngine: @unchecked Sendable {
    private let model: MLModel
    private let outputSampleRate: Double

    public init(
        configuration: MLModelConfiguration,
        vocoderPackageURL: URL,
        outputSampleRate: Double = 24_000
    ) throws {
        self.model = try MLModelLoader.loadMlpackage(at: vocoderPackageURL, configuration: configuration)
        self.outputSampleRate = outputSampleRate
    }

    public func decode(latent: MLMultiArray) async throws -> AVAudioPCMBuffer {
        let latentName = Self.inputName(for: model, preferred: OmniVoiceModelNames.VocoderFeature.latent)
        let features = [latentName: MLFeatureValue(multiArray: latent)]
        let provider = try MLDictionaryFeatureProvider(dictionary: features)
        let out = try await model.prediction(from: provider)

        let audioName = Self.outputName(for: model, preferred: OmniVoiceModelNames.VocoderFeature.audio)
        guard let audioArr = out.featureValue(for: audioName)?.multiArrayValue else {
            if let first = out.featureNames.first,
               let arr = out.featureValue(for: first)?.multiArrayValue {
                return try Self.buffer(from: arr, sampleRate: outputSampleRate)
            }
            throw OmniVoiceError.unexpectedOutput("Missing audio output from vocoder.")
        }
        return try Self.buffer(from: audioArr, sampleRate: outputSampleRate)
    }

    private static func inputName(for model: MLModel, preferred: String) -> String {
        let names = model.modelDescription.inputDescriptionsByName.keys
        if names.contains(preferred) { return preferred }
        return names.first ?? preferred
    }

    private static func outputName(for model: MLModel, preferred: String) -> String {
        let names = model.modelDescription.outputDescriptionsByName.keys
        if names.contains(preferred) { return preferred }
        return names.first ?? preferred
    }

    private static func buffer(from array: MLMultiArray, sampleRate: Double) throws -> AVAudioPCMBuffer {
        let floats = MLMultiArrayFactory.floats(from: array)
        guard !floats.isEmpty else {
            throw OmniVoiceError.invalidLatentShape
        }
        return try AudioProcessor.pcmBuffer(from: floats, sampleRate: sampleRate)
    }
}
