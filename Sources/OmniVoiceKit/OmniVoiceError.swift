import Foundation

/// Errors for OmniVoice Core ML on-device pipeline.
public enum OmniVoiceError: Error, Sendable, LocalizedError {
    case modelNotFound(String)
    case modelLoadFailed(String)
    case tokenizerNotConfigured
    case tokenizerFileMissing(URL)
    case tokenizeFailed(String)
    case invalidAudioFormat
    case inferenceFailed(String)
    case unexpectedOutput(String)
    case invalidLatentShape
    case unsupported(String)

    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let message):
            return message
        case .modelLoadFailed(let message):
            return message
        case .tokenizerNotConfigured:
            return "Tokenizer is not configured. Provide tokenizer.json in the model directory."
        case .tokenizerFileMissing(let url):
            return "Tokenizer file missing: \(url.path)"
        case .tokenizeFailed(let message):
            return message
        case .invalidAudioFormat:
            return "Reference audio format is not supported."
        case .inferenceFailed(let message):
            return message
        case .unexpectedOutput(let message):
            return message
        case .invalidLatentShape:
            return "Latent tensor has an unexpected shape."
        case .unsupported(let message):
            return message
        }
    }
}
