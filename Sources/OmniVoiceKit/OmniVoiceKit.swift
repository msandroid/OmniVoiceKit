import AVFoundation
import CoreML
import Foundation

/// On-device OmniVoice TTS using Core ML (iOS 17+, macOS 14+).
///
/// Place converted `.mlpackage` bundles and `tokens.txt` under `modelDirectory` before calling `init`.
@available(iOS 17.0, macOS 14.0, *)
public actor OmniVoiceKit {
    /// Options for each generation call (step count and speed).
    public struct Config: Sendable {
        public var numSteps: Int
        /// Values above 1.0 reduce diffusion steps proportionally (e.g. 2.0 → half the steps).
        public var speed: Float

        public init(numSteps: Int = 16, speed: Float = 1.0) {
            self.numSteps = numSteps
            self.speed = speed
        }
    }

    private let lm: DiffusionEngine
    private let vocoder: VocoderEngine
    private let speakerEncoder: SpeakerEncoder
    private let preprocessor: TextPreprocessor

    /// - Parameter modelDirectory: Directory containing `OmniVoice_*.mlpackage` and `tokens.txt`.
    public init(modelDirectory: URL, computeUnits: MLComputeUnits = .all) throws {
        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = computeUnits

        let lmURL = modelDirectory.appendingPathComponent(OmniVoiceModelNames.languageModelPackage)
        let vocoderURL = modelDirectory.appendingPathComponent(OmniVoiceModelNames.vocoderPackage)
        let speakerURL = modelDirectory.appendingPathComponent(OmniVoiceModelNames.speakerEncoderPackage)

        for url in [lmURL, vocoderURL, speakerURL] {
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw OmniVoiceError.modelNotFound(
                    "Missing model at \(url.path). Convert and copy Core ML packages first."
                )
            }
        }

        self.lm = try DiffusionEngine(configuration: mlConfig, lmPackageURL: lmURL)
        self.vocoder = try VocoderEngine(configuration: mlConfig, vocoderPackageURL: vocoderURL)
        self.speakerEncoder = try SpeakerEncoder(configuration: mlConfig, encoderPackageURL: speakerURL)
        self.preprocessor = try TextPreprocessor(modelDirectory: modelDirectory)
    }

    /// Auto voice (no reference, no voice design).
    public func generate(text: String, config: Config = Config()) async throws -> AVAudioPCMBuffer {
        let tokens = try preprocessor.tokenize(text)
        let steps = Self.effectiveSteps(config)
        let latent = try await lm.denoise(tokens: tokens, steps: steps)
        return try await vocoder.decode(latent: latent)
    }

    /// Voice cloning with reference audio.
    public func generate(
        text: String,
        referenceAudio: AVAudioPCMBuffer,
        config: Config = Config()
    ) async throws -> AVAudioPCMBuffer {
        let tokens = try preprocessor.tokenize(text)
        let embedding = try await speakerEncoder.encode(audio: referenceAudio)
        let steps = Self.effectiveSteps(config)
        let latent = try await lm.denoise(
            tokens: tokens,
            speakerEmbedding: embedding,
            instructTokens: nil,
            steps: steps
        )
        return try await vocoder.decode(latent: latent)
    }

    /// Voice design using structured attributes (mapped to an instruction prompt).
    public func generate(
        text: String,
        voiceAttributes: VoiceAttributes,
        config: Config = Config()
    ) async throws -> AVAudioPCMBuffer {
        let tokens = try preprocessor.tokenize(text)
        let prompt = voiceAttributes.prompt
        let instructTokens: [Int32]?
        if prompt.isEmpty {
            instructTokens = nil
        } else {
            instructTokens = try preprocessor.tokenize(prompt)
        }
        let steps = Self.effectiveSteps(config)
        let latent = try await lm.denoise(
            tokens: tokens,
            speakerEmbedding: nil,
            instructTokens: instructTokens,
            steps: steps
        )
        return try await vocoder.decode(latent: latent)
    }

    private static func effectiveSteps(_ config: Config) -> Int {
        let base = max(1, config.numSteps)
        let spd = max(0.25, min(config.speed, 4.0))
        return max(1, Int((Float(base) / spd).rounded()))
    }
}
