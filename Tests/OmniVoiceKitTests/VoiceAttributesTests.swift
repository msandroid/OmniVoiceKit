import Foundation
import Testing

@testable import OmniVoiceKit

@Suite("VoiceAttributes")
struct VoiceAttributesTests {
    @Test func customInstructionOverridesStructuredPrompt() {
        var attrs = VoiceAttributes(gender: .female, age: .adult)
        attrs.customInstruction = "British newsreader"
        #expect(attrs.prompt == "British newsreader")
    }

    @Test func structuredPromptWhenCustomInstructionEmpty() {
        let attrs = VoiceAttributes(gender: .male, pitch: .low, isWhisper: false)
        #expect(attrs.prompt.contains("male"))
        #expect(attrs.prompt.contains("low pitch"))
    }

    @Test func structuredPromptUsesUpstreamInstructItems() {
        let attrs = VoiceAttributes(gender: .female, age: .young, pitch: .normal, accent: "british accent")
        #expect(attrs.prompt == "female, young adult, moderate pitch, british accent")
    }
}
