import Foundation

/// Files OmniVoiceKit loads from the model directory.
public enum OmniVoiceModelNames {
    /// One step of upstream `OmniVoice.forward` (Qwen3 backbone + audio heads); exported by
    /// `Scripts/export_omnivoice_coreml/export_generator_step.py` in TranslateBlue.
    public static let generatorStepPackage = "OmniVoice_GeneratorStep.mlpackage"
    /// Higgs audio tokenizer decoder: 8 × T codes → 24 kHz waveform.
    public static let vocoderPackage = "OmniVoice_Vocoder.mlpackage"
    /// Hugging Face `tokenizer.json` of the OmniVoice text tokenizer (Qwen2 byte-level BPE).
    public static let tokenizerFile = "tokenizer.json"

    /// Every file ``OmniVoiceKit/init(modelDirectory:computeUnits:)`` needs.
    public static let requiredFiles = [generatorStepPackage, vocoderPackage, tokenizerFile]

    public enum VocoderFeature {
        public static let codes = "latent"
        public static let audio = "audio"
    }
}
