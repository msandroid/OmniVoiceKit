import CoreML
import Foundation

enum MLMultiArrayFactory {
    static func int32Matrix(_ rows: Int, _ cols: Int, fill: Int32) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: [NSNumber(value: rows), NSNumber(value: cols)], dataType: .int32)
        for i in 0..<(rows * cols) {
            a[i] = NSNumber(value: fill)
        }
        return a
    }

    static func int32Vector(_ values: [Int32]) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: [1, NSNumber(value: values.count)], dataType: .int32)
        for (i, v) in values.enumerated() {
            a[i] = NSNumber(value: v)
        }
        return a
    }

    /// Row-major float tensor shape `[d0, d1, d2]`.
    static func floatTensor3(_ d0: Int, _ d1: Int, _ d2: Int, generator: (Int, Int, Int) -> Float) throws -> MLMultiArray {
        let a = try MLMultiArray(
            shape: [NSNumber(value: d0), NSNumber(value: d1), NSNumber(value: d2)],
            dataType: .float32
        )
        var idx = 0
        for i0 in 0..<d0 {
            for i1 in 0..<d1 {
                for i2 in 0..<d2 {
                    a[idx] = NSNumber(value: generator(i0, i1, i2))
                    idx += 1
                }
            }
        }
        return a
    }

    static func floatVector1(_ value: Float) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: [1], dataType: .float32)
        a[0] = NSNumber(value: value)
        return a
    }

    static func gaussianNoiseTensor(batch: Int, time: Int, hidden: Int) throws -> MLMultiArray {
        try floatTensor3(batch, time, hidden) { _, _, _ in
            // Box-Muller would be better; this is sufficient for a template pipeline.
            Float.random(in: 0...1) * 2 - 1
        }
    }

    static func floats(from array: MLMultiArray) -> [Float] {
        let count = array.count
        var out: [Float] = []
        out.reserveCapacity(count)
        for i in 0..<count {
            out.append(array[i].floatValue)
        }
        return out
    }

    static func copy(into destination: MLMultiArray, from source: MLMultiArray) {
        let n = min(destination.count, source.count)
        for i in 0..<n {
            destination[i] = source[i]
        }
    }
}
