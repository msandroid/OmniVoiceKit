import CoreML
import Foundation

enum MLModelLoader {
    static func loadMlpackage(at url: URL, configuration: MLModelConfiguration) throws -> MLModel {
        let compiled = try MLModel.compileModel(at: url)
        return try MLModel(contentsOf: compiled, configuration: configuration)
    }
}
