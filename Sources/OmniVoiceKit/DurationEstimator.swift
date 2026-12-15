import Foundation

/// Estimates how many audio frames (25 per second) a text needs.
///
/// Port of upstream `omnivoice.utils.duration.RuleDurationEstimator` (k2-fsa/OmniVoice):
/// each character gets a phonetic weight by script, and the total is scaled against a
/// reference ("Nice to meet you." = 25 frames when there is no voice-clone reference).
public enum DurationEstimator {
    enum Script {
        case cjk, hangul, kana, ethiopic, yi, indic, thaiLao, khmerMyanmar, arabic, hebrew
        case latin, cyrillic, greek, armenian, georgian, fallback

        var weight: Double {
            switch self {
            case .cjk, .ethiopic, .yi: return 3.0
            case .hangul: return 2.5
            case .kana: return 2.2
            case .indic, .khmerMyanmar: return 1.8
            case .thaiLao, .arabic, .hebrew: return 1.5
            case .latin, .cyrillic, .greek, .armenian, .georgian, .fallback: return 1.0
            }
        }
    }

    static let punctuation = 0.5
    static let space = 0.2
    static let digit = 3.5
    static let mark = 0.0

    /// Upper code point of each block, ascending (same table as upstream).
    static let ranges: [(UInt32, Script)] = [
        (0x02AF, .latin),
        (0x03FF, .greek),
        (0x052F, .cyrillic),
        (0x058F, .armenian),
        (0x05FF, .hebrew),
        (0x077F, .arabic),
        (0x089F, .arabic),
        (0x08FF, .arabic),
        (0x097F, .indic),
        (0x09FF, .indic),
        (0x0A7F, .indic),
        (0x0AFF, .indic),
        (0x0B7F, .indic),
        (0x0BFF, .indic),
        (0x0C7F, .indic),
        (0x0CFF, .indic),
        (0x0D7F, .indic),
        (0x0DFF, .indic),
        (0x0EFF, .thaiLao),
        (0x0FFF, .indic),
        (0x109F, .khmerMyanmar),
        (0x10FF, .georgian),
        (0x11FF, .hangul),
        (0x137F, .ethiopic),
        (0x139F, .ethiopic),
        (0x13FF, .fallback),
        (0x167F, .fallback),
        (0x169F, .fallback),
        (0x16FF, .fallback),
        (0x171F, .fallback),
        (0x173F, .fallback),
        (0x175F, .fallback),
        (0x177F, .fallback),
        (0x17FF, .khmerMyanmar),
        (0x18AF, .fallback),
        (0x18FF, .fallback),
        (0x194F, .indic),
        (0x19DF, .indic),
        (0x19FF, .khmerMyanmar),
        (0x1A1F, .indic),
        (0x1AAF, .indic),
        (0x1B7F, .indic),
        (0x1BBF, .indic),
        (0x1BFF, .indic),
        (0x1C4F, .indic),
        (0x1C7F, .indic),
        (0x1C8F, .cyrillic),
        (0x1CBF, .georgian),
        (0x1CCF, .indic),
        (0x1CFF, .indic),
        (0x1D7F, .latin),
        (0x1DBF, .latin),
        (0x1DFF, .fallback),
        (0x1EFF, .latin),
        (0x309F, .kana),
        (0x30FF, .kana),
        (0x312F, .cjk),
        (0x318F, .hangul),
        (0x9FFF, .cjk),
        (0xA4CF, .yi),
        (0xA4FF, .fallback),
        (0xA63F, .fallback),
        (0xA69F, .cyrillic),
        (0xA6FF, .fallback),
        (0xA7FF, .latin),
        (0xA82F, .indic),
        (0xA87F, .fallback),
        (0xA8DF, .indic),
        (0xA8FF, .indic),
        (0xA92F, .indic),
        (0xA95F, .indic),
        (0xA97F, .hangul),
        (0xA9DF, .indic),
        (0xA9FF, .khmerMyanmar),
        (0xAA5F, .indic),
        (0xAA7F, .khmerMyanmar),
        (0xAADF, .indic),
        (0xAAFF, .indic),
        (0xAB2F, .ethiopic),
        (0xAB6F, .latin),
        (0xABBF, .fallback),
        (0xABFF, .indic),
        (0xD7AF, .hangul),
        (0xFAFF, .cjk),
        (0xFDFF, .arabic),
        (0xFE6F, .fallback),
        (0xFEFF, .arabic),
        (0xFFEF, .latin),
    ]

    static func weight(of scalar: Unicode.Scalar) -> Double {
        let code = scalar.value
        if (65...90).contains(code) || (97...122).contains(code) { return Script.latin.weight }
        if code == 32 { return space }
        if code == 0x0640 { return mark }
        switch scalar.properties.generalCategory {
        case .nonspacingMark, .spacingMark, .enclosingMark:
            return mark
        case .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation,
             .initialPunctuation, .finalPunctuation, .otherPunctuation,
             .mathSymbol, .currencySymbol, .modifierSymbol, .otherSymbol:
            return punctuation
        case .spaceSeparator, .lineSeparator, .paragraphSeparator:
            return space
        case .decimalNumber, .letterNumber, .otherNumber:
            return digit
        default:
            break
        }
        // bisect_left over the block ends.
        var lo = 0, hi = ranges.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if ranges[mid].0 < code { lo = mid + 1 } else { hi = mid }
        }
        if lo < ranges.count { return ranges[lo].1.weight }
        if code > 0x20000 { return Script.cjk.weight }
        return Script.fallback.weight
    }

    /// Python iterates code points; so do we.
    static func totalWeight(_ text: String) -> Double {
        text.unicodeScalars.reduce(0) { $0 + weight(of: $1) }
    }

    /// Upstream `estimate_duration(target, ref, ref_duration)` with its defaults
    /// (`low_threshold` 50, `boost_strength` 3).
    static func estimate(target: String, reference: String, referenceFrames: Double) -> Double {
        guard referenceFrames > 0 else { return 0 }
        let refWeight = totalWeight(reference)
        guard refWeight > 0 else { return 0 }
        let estimated = totalWeight(target) / (refWeight / referenceFrames)
        let low = 50.0
        if estimated < low {
            return low * pow(estimated / low, 1.0 / 3.0)
        }
        return estimated
    }

    /// Frames to generate for `text` with no reference audio (upstream `_estimate_target_tokens`).
    public static func targetFrames(for text: String, speed: Double = 1.0) -> Int {
        var est = estimate(target: text, reference: "Nice to meet you.", referenceFrames: 25)
        if speed > 0, speed != 1.0 { est /= speed }
        return max(1, Int(est))
    }
}
