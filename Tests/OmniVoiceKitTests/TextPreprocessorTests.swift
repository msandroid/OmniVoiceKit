import Foundation
import Testing

@testable import OmniVoiceKit

@Suite("TextPreprocessor")
struct TextPreprocessorTests {
    @Test func tokenizesUsingLongestPrefix() throws {
        let url = try tokensFixtureURL()
        let tok = try TextPreprocessor(tokensFileURL: url)
        let ids = try tok.tokenize("ab")
        #expect(ids == [10])
    }
}

private func tokensFixtureURL() throws -> URL {
    let bundle = Bundle.module
    guard let url = bundle.url(forResource: "tokens", withExtension: "txt", subdirectory: "Fixtures") else {
        throw NSError(domain: "tests", code: 1, userInfo: [NSLocalizedDescriptionKey: "Fixtures/tokens.txt not found"])
    }
    return url
}
