import Foundation

/// Byte-level BPE tokenizer that reads a Hugging Face `tokenizer.json` (Qwen2 / Qwen3 layout).
///
/// Reproduces what the `tokenizers` library does for OmniVoice's text tokenizer:
/// added (special) tokens are matched first, the rest is NFC-normalized, split with the
/// Qwen2 pre-tokenizer regex, mapped to byte-level symbols and merged by BPE rank.
public final class BPETokenizer: @unchecked Sendable {
    private let vocab: [String: Int32]
    private let mergeRanks: [String: Int]
    /// Added tokens, longest first, so `<|text_start|>` wins over any shorter prefix.
    private let addedTokens: [(String, Int32)]
    private let addedFirstCharacters: Set<Character>
    private let pretokenizer: NSRegularExpression
    private let byteToSymbol: [Character]
    private var cache: [String: [Int32]] = [:]
    private let cacheLock = NSLock()

    /// Qwen2 pre-tokenizer pattern used when `tokenizer.json` does not carry one.
    static let qwen2Pattern =
        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    public convenience init(modelDirectory: URL) throws {
        try self.init(tokenizerJSON: modelDirectory.appendingPathComponent(OmniVoiceModelNames.tokenizerFile))
    }

    public init(tokenizerJSON url: URL) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw OmniVoiceError.tokenizerFileMissing(url)
        }
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let rawVocab = model["vocab"] as? [String: Any]
        else {
            throw OmniVoiceError.tokenizeFailed("tokenizer.json has no BPE model/vocab.")
        }

        var vocab: [String: Int32] = [:]
        vocab.reserveCapacity(rawVocab.count)
        for (k, v) in rawVocab {
            if let n = v as? NSNumber { vocab[k] = n.int32Value }
        }

        var ranks: [String: Int] = [:]
        if let merges = model["merges"] as? [Any] {
            ranks.reserveCapacity(merges.count)
            for (i, m) in merges.enumerated() {
                if let pair = m as? [String], pair.count == 2 {
                    ranks[pair[0] + " " + pair[1]] = i
                } else if let s = m as? String {
                    ranks[s] = i
                }
            }
        }

        var added: [(String, Int32)] = []
        for case let t as [String: Any] in (root["added_tokens"] as? [Any]) ?? [] {
            if let content = t["content"] as? String, let id = (t["id"] as? NSNumber)?.int32Value {
                added.append((content, id))
                vocab[content] = id
            }
        }
        added.sort { $0.0.count > $1.0.count }

        guard !vocab.isEmpty else {
            throw OmniVoiceError.tokenizeFailed("tokenizer.json vocabulary is empty.")
        }

        self.vocab = vocab
        self.mergeRanks = ranks
        self.addedTokens = added
        self.addedFirstCharacters = Set(added.compactMap(\.0.first))
        self.pretokenizer = try NSRegularExpression(pattern: Self.splitPattern(in: root) ?? Self.qwen2Pattern)
        self.byteToSymbol = Self.makeByteToSymbol()
    }

    /// Token ids for `text`, without adding BOS/EOS (Qwen adds none).
    public func encode(_ text: String) -> [Int32] {
        var ids: [Int32] = []
        for (segment, special) in splitOnAddedTokens(text) {
            if let special {
                ids.append(special)
            } else {
                ids.append(contentsOf: encodeOrdinary(segment))
            }
        }
        return ids
    }

    // MARK: - Pieces

    private func splitOnAddedTokens(_ text: String) -> [(String, Int32?)] {
        guard !addedTokens.isEmpty else { return [(text, nil)] }
        var out: [(String, Int32?)] = []
        var pending = ""
        var i = text.startIndex
        outer: while i < text.endIndex {
            if addedFirstCharacters.contains(text[i]) {
                for (tok, id) in addedTokens where text[i...].hasPrefix(tok) {
                    if !pending.isEmpty { out.append((pending, nil)); pending = "" }
                    out.append((tok, id))
                    i = text.index(i, offsetBy: tok.count)
                    continue outer
                }
            }
            pending.append(text[i])
            i = text.index(after: i)
        }
        if !pending.isEmpty { out.append((pending, nil)) }
        return out
    }

    private func encodeOrdinary(_ text: String) -> [Int32] {
        let normalized = text.precomposedStringWithCanonicalMapping
        let ns = normalized as NSString
        var ids: [Int32] = []
        for match in pretokenizer.matches(in: normalized, range: NSRange(location: 0, length: ns.length)) {
            let word = ns.substring(with: match.range)
            ids.append(contentsOf: encodeWord(word))
        }
        return ids
    }

    private func encodeWord(_ word: String) -> [Int32] {
        cacheLock.lock()
        if let hit = cache[word] { cacheLock.unlock(); return hit }
        cacheLock.unlock()

        var symbols = word.utf8.map { String(byteToSymbol[Int($0)]) }
        while symbols.count > 1 {
            var best: (rank: Int, index: Int)?
            for j in 0..<(symbols.count - 1) {
                if let r = mergeRanks[symbols[j] + " " + symbols[j + 1]], r < (best?.rank ?? Int.max) {
                    best = (r, j)
                }
            }
            guard let b = best else { break }
            let first = symbols[b.index], second = symbols[b.index + 1]
            var merged: [String] = []
            merged.reserveCapacity(symbols.count)
            var j = 0
            while j < symbols.count {
                if j < symbols.count - 1, symbols[j] == first, symbols[j + 1] == second {
                    merged.append(first + second)
                    j += 2
                } else {
                    merged.append(symbols[j])
                    j += 1
                }
            }
            symbols = merged
        }
        let ids = symbols.compactMap { vocab[$0] }

        cacheLock.lock()
        if cache.count > 20_000 { cache.removeAll(keepingCapacity: true) }
        cache[word] = ids
        cacheLock.unlock()
        return ids
    }

    /// GPT-2 byte → printable symbol table (`bytes_to_unicode`).
    private static func makeByteToSymbol() -> [Character] {
        var bs = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var table = [Character](repeating: " ", count: 256)
        for (b, c) in zip(bs, cs) {
            table[b] = Character(Unicode.Scalar(UInt32(c))!)
        }
        return table
    }

    /// The `Split` regex from `pre_tokenizer`, when present.
    private static func splitPattern(in root: [String: Any]) -> String? {
        guard let pre = root["pre_tokenizer"] as? [String: Any] else { return nil }
        let candidates = (pre["pretokenizers"] as? [[String: Any]]) ?? [pre]
        for p in candidates where (p["type"] as? String) == "Split" {
            if let pattern = p["pattern"] as? [String: Any], let regex = pattern["Regex"] as? String {
                return regex
            }
        }
        return nil
    }
}
