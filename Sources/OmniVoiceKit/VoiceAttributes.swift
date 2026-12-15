import Foundation

/// Voice design parameters (turned into an instruction prompt for the LM).
public struct VoiceAttributes: Sendable {
    public enum Gender: String, Sendable {
        case male
        case female
    }

    public enum Age: String, Sendable {
        // Raw values are upstream OmniVoice instruct items (`_resolve_instruct`).
        case child
        case teenager
        case young = "young adult"
        case adult = "middle-aged"
        case elderly
    }

    public enum Pitch: String, Sendable {
        case veryLow = "very low pitch"
        case low = "low pitch"
        case normal = "moderate pitch"
        case high = "high pitch"
        case veryHigh = "very high pitch"
    }

    public var gender: Gender?
    public var age: Age?
    public var pitch: Pitch?
    public var accent: String?
    public var isWhisper: Bool

    /// When set, used as the full instruction string instead of structured ``prompt`` parts.
    public var customInstruction: String?

    /// Comma-separated instruction string derived from attributes.
    public var prompt: String {
        if let c = customInstruction?.trimmingCharacters(in: .whitespacesAndNewlines), !c.isEmpty {
            return c
        }
        var parts: [String] = []
        if let g = gender { parts.append(g.rawValue) }
        if let a = age { parts.append(a.rawValue) }
        if let p = pitch { parts.append(p.rawValue) }
        if let ac = accent, !ac.isEmpty { parts.append(ac) }
        if isWhisper { parts.append("whisper") }
        return parts.joined(separator: ", ")
    }

    public init(
        gender: Gender? = nil,
        age: Age? = nil,
        pitch: Pitch? = nil,
        accent: String? = nil,
        isWhisper: Bool = false,
        customInstruction: String? = nil
    ) {
        self.gender = gender
        self.age = age
        self.pitch = pitch
        self.accent = accent
        self.isWhisper = isWhisper
        self.customInstruction = customInstruction
    }
}
