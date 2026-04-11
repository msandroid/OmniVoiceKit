import Foundation

/// File names and default Core ML feature names (adjust after `coremltools` export if needed).
public enum OmniVoiceModelNames {
    public static let languageModelPackage = "OmniVoice_LM.mlpackage"
    public static let vocoderPackage = "OmniVoice_Vocoder.mlpackage"
    public static let speakerEncoderPackage = "OmniVoice_SpeakerEncoder.mlpackage"
    public static let tokensFile = "tokens.txt"

    /// LM I/O (template from implementation guide).
    public enum LMFeature {
        public static let noisyTokens = "noisy_tokens"
        public static let textTokens = "text_tokens"
        public static let timestep = "timestep"
        public static let denoised = "denoised"
        public static let speakerEmbedding = "speaker_embedding"
        public static let instructTokens = "instruct_tokens"
    }

    public enum VocoderFeature {
        public static let latent = "latent"
        public static let audio = "audio"
    }
}
