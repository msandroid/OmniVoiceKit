import Foundation

/// Loads `tokens.txt` (`symbol index` per line) and maps text to token IDs using longest-prefix matching.
public final class TextPreprocessor: @unchecked Sendable {
    private let tokenToId: [String: Int]
    private let sortedSymbols: [String]

    /// - Parameter tokensFileURL: Path to `tokens.txt` exported alongside Core ML models.
    public init(tokensFileURL: URL) throws {
        guard FileManager.default.fileExists(atPath: tokensFileURL.path) else {
            throw OmniVoiceError.tokenizerFileMissing(tokensFileURL)
        }
        self.tokenToId = try Self.parseTokensFile(url: tokensFileURL)
        self.sortedSymbols = tokenToId.keys.sorted { $0.count > $1.count }
        if tokenToId.isEmpty {
            throw OmniVoiceError.tokenizeFailed("tokens.txt is empty.")
        }
    }

    /// Convenience: look for `tokens.txt` inside `modelDirectory`.
    public convenience init(modelDirectory: URL) throws {
        let url = modelDirectory.appendingPathComponent(OmniVoiceModelNames.tokensFile)
        try self.init(tokensFileURL: url)
    }

    public func tokenize(_ text: String) throws -> [Int32] {
        let normalized = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalized.isEmpty else {
            throw OmniVoiceError.tokenizeFailed("Empty text.")
        }
        var ids: [Int32] = []
        var i = normalized.startIndex
        while i < normalized.endIndex {
            var matched: String?
            for sym in sortedSymbols {
                if normalized[i...].hasPrefix(sym) {
                    matched = sym
                    break
                }
            }
            guard let m = matched, let id = tokenToId[m] else {
                let c = normalized[i]
                throw OmniVoiceError.tokenizeFailed("No vocabulary entry for prefix starting with \(String(c))")
            }
            ids.append(Int32(id))
            i = normalized.index(i, offsetBy: m.count)
        }
        guard !ids.isEmpty else {
            throw OmniVoiceError.tokenizeFailed("No tokens produced.")
        }
        return ids
    }

    private static func parseTokensFile(url: URL) throws -> [String: Int] {
        let content = try String(contentsOf: url, encoding: .utf8)
        var result: [String: Int] = [:]
        for line in content.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty, !trimmed.hasPrefix("#") else { continue }
            let parts = trimmed.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: true)
            guard parts.count >= 2, let id = Int(parts[1].trimmingCharacters(in: .whitespaces)) else { continue }
            let symbol = String(parts[0])
            if !symbol.isEmpty {
                result[symbol] = id
            }
        }
        return result
    }
}
