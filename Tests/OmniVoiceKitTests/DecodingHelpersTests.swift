import Foundation
import Testing

@testable import OmniVoiceKit

@Suite("Decoding helpers")
struct DecodingHelpersTests {
    @Test func scheduleUnmasksEveryCodeExactlyOnce() {
        let s = MaskedDecoder.schedule(totalMasked: 8 * 108, numSteps: 32, tShift: 0.1)
        #expect(s.count == 32)
        #expect(s.reduce(0, +) == 8 * 108)
        #expect(s.allSatisfy { $0 >= 0 })
        // Same per-step counts as upstream `_generate_iterative`.
        #expect(s == [3, 3, 4, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 8, 8, 9, 10, 11, 12, 14, 16, 18, 21, 24, 28, 34, 42, 53, 69, 94, 135, 196])
    }

    @Test func durationMatchesUpstreamForEnglishSentence() {
        // Upstream RuleDurationEstimator gives 108 frames for this sentence.
        #expect(DurationEstimator.targetFrames(for: "Hello! This is a test of OmniVoice speech synthesis for TranslateBlue.") == 108)
    }

    @Test func combineTextCollapsesWhitespaceAndCJKSpaces() {
        #expect(OmniVoiceKit.combineText("  a \t b\nc ") == "a bc")
        #expect(OmniVoiceKit.combineText("你好 world") == "你好world")
        #expect(OmniVoiceKit.combineText("（x）") == "(x)")
    }

    @Test func instructIsNormalized() {
        #expect(OmniVoiceKit.normalizeInstruct("Female,British Accent") == "female, british accent")
    }

    @Test func seededGeneratorIsDeterministic() {
        var a = SeededGenerator(seed: 7), b = SeededGenerator(seed: 7)
        #expect(a.next() == b.next())
    }
}
