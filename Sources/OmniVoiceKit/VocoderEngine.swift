import AVFoundation
import CoreML
import Foundation

/// Decodes OmniVoice audio codes (8 codebooks × frames, 25 frames/s) to 24 kHz mono audio
/// with the Higgs audio-tokenizer decoder exported as `OmniVoice_Vocoder.mlpackage`.
public final class VocoderEngine: @unchecked Sendable {
    static let minimumFrames = 8

    private let model: MLModel
    let outputSampleRate: Double

    public init(
        configuration: MLModelConfiguration,
        vocoderPackageURL: URL,
        outputSampleRate: Double = 24_000
    ) throws {
        self.model = try MLModelLoader.loadMlpackage(at: vocoderPackageURL, configuration: configuration)
        self.outputSampleRate = outputSampleRate
    }

    /// - Parameter codes: row-major `[codebook][frame]`, `8 × frames` values in `0..<1024`.
    func decode(codes: [Int32], frames: Int) async throws -> [Float] {
        let C = MaskedDecoder.codebooks
        guard codes.count == C * frames, frames >= Self.minimumFrames else {
            throw OmniVoiceError.invalidLatentShape
        }
        let input = try MLMultiArray(shape: [1, NSNumber(value: C), NSNumber(value: frames)], dataType: .int32)
        let p = input.dataPointer.assumingMemoryBound(to: Int32.self)
        for i in 0..<codes.count { p[i] = codes[i] }

        let inputName = Self.name(in: model.modelDescription.inputDescriptionsByName.keys, preferred: OmniVoiceModelNames.VocoderFeature.codes)
        let out = try await model.prediction(from: MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: input)]))
        let outputName = Self.name(in: model.modelDescription.outputDescriptionsByName.keys, preferred: OmniVoiceModelNames.VocoderFeature.audio)
        guard let audio = out.featureValue(for: outputName)?.multiArrayValue else {
            throw OmniVoiceError.unexpectedOutput("Missing audio output from vocoder.")
        }
        let samples = MLMultiArrayFactory.floats(from: audio)
        guard !samples.isEmpty else { throw OmniVoiceError.unexpectedOutput("Vocoder returned no samples.") }
        return samples
    }

    private static func name(in names: Dictionary<String, MLFeatureDescription>.Keys, preferred: String) -> String {
        names.contains(preferred) ? preferred : (names.first ?? preferred)
    }
}
