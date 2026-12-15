import CoreML
import Foundation

enum MLMultiArrayFactory {
    /// All values as `Float`, in logical (row-major) order.
    static func floats(from array: MLMultiArray) -> [Float] {
        let count = array.count
        switch array.dataType {
        case .float32 where array.strides.last?.intValue == 1:
            let p = array.dataPointer.assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: p, count: count))
        case .float16 where array.strides.last?.intValue == 1:
            let p = array.dataPointer.assumingMemoryBound(to: Float16.self)
            return UnsafeBufferPointer(start: p, count: count).map(Float.init)
        default:
            return (0..<count).map { array[$0].floatValue }
        }
    }
}
