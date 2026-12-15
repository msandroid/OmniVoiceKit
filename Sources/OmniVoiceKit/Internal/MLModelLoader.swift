import CoreML
import CryptoKit
import Foundation

enum MLModelLoader {
    /// Loads an `.mlpackage`, compiling it once and reusing the compiled `.mlmodelc`
    /// from Caches while the package is unchanged (compiling the 1 GB GeneratorStep
    /// takes tens of seconds).
    static func loadMlpackage(at url: URL, configuration: MLModelConfiguration) throws -> MLModel {
        let fm = FileManager.default
        let cacheRoot = fm.urls(for: .cachesDirectory, in: .userDomainMask).first!
            .appendingPathComponent("OmniVoiceKit/compiled", isDirectory: true)
        let cached = cacheRoot.appendingPathComponent(cacheKey(for: url) + ".mlmodelc", isDirectory: true)
        if fm.fileExists(atPath: cached.path), let model = try? MLModel(contentsOf: cached, configuration: configuration) {
            return model
        }
        let compiled = try MLModel.compileModel(at: url)
        try? fm.createDirectory(at: cacheRoot, withIntermediateDirectories: true)
        try? fm.removeItem(at: cached)
        do {
            try fm.moveItem(at: compiled, to: cached)
            return try MLModel(contentsOf: cached, configuration: configuration)
        } catch {
            return try MLModel(contentsOf: compiled, configuration: configuration)
        }
    }

    /// Path + modification date + size of the package's weights and spec.
    private static func cacheKey(for url: URL) -> String {
        var parts = [url.standardizedFileURL.path]
        let fm = FileManager.default
        for sub in ["Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin", "Manifest.json"] {
            let p = url.appendingPathComponent(sub).path
            if let a = try? fm.attributesOfItem(atPath: p) {
                parts.append("\(sub):\((a[.size] as? NSNumber)?.int64Value ?? 0):\((a[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0)")
            }
        }
        let digest = SHA256.hash(data: Data(parts.joined(separator: "|").utf8))
        return url.deletingPathExtension().lastPathComponent + "-" + digest.prefix(8).map { String(format: "%02x", $0) }.joined()
    }
}
