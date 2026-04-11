import AVFoundation
import Accelerate
import Foundation

/// Audio I/O and lightweight DSP helpers for reference audio and vocoder output.
public enum AudioProcessor: Sendable {

    /// Save mono float samples as PCM WAV (24 kHz by default to match OmniVoice vocoder target).
    public static func save(buffer: AVAudioPCMBuffer, to url: URL, sampleRate: Double = 24_000) throws {
        guard let floatData = buffer.floatChannelData else {
            throw OmniVoiceError.invalidAudioFormat
        }
        let frameCount = Int(buffer.frameLength)
        let ch = Int(buffer.format.channelCount)
        var samples: [Float] = []
        samples.reserveCapacity(frameCount)
        if ch == 1 {
            samples = Array(UnsafeBufferPointer(start: floatData[0], count: frameCount))
        } else {
            for i in 0..<frameCount {
                var sum: Float = 0
                for c in 0..<ch {
                    sum += floatData[c][i]
                }
                samples.append(sum / Float(ch))
            }
        }
        try writeWAV(samples: samples, sampleRate: sampleRate, to: url)
    }

    public static func writeWAV(samples: [Float], sampleRate: Double, to url: URL) throws {
        let int16Samples = samples.map { s in
            Int16(max(-32_768, min(32_767, Int32(s * 32_768.0))))
        }
        var data = Data()
        data.append(contentsOf: "RIFF".utf8)
        let dataSize = UInt32(int16Samples.count * 2 + 36)
        data.append(contentsOf: withUnsafeBytes(of: dataSize.littleEndian) { [UInt8](Array($0)) })
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        data.append(contentsOf: withUnsafeBytes(of: UInt32(16).littleEndian) { [UInt8](Array($0)) })
        data.append(contentsOf: withUnsafeBytes(of: UInt16(1).littleEndian) { [UInt8](Array($0)) })
        data.append(contentsOf: withUnsafeBytes(of: UInt16(1).littleEndian) { [UInt8](Array($0)) })
        data.append(contentsOf: withUnsafeBytes(of: UInt32(sampleRate).littleEndian) { [UInt8](Array($0)) })
        data.append(contentsOf: withUnsafeBytes(of: UInt32(Int(sampleRate) * 2).littleEndian) { [UInt8](Array($0)) })
        data.append(contentsOf: withUnsafeBytes(of: UInt16(2).littleEndian) { [UInt8](Array($0)) })
        data.append(contentsOf: withUnsafeBytes(of: UInt16(16).littleEndian) { [UInt8](Array($0)) })
        data.append(contentsOf: "data".utf8)
        data.append(contentsOf: withUnsafeBytes(of: UInt32(int16Samples.count * 2).littleEndian) { [UInt8](Array($0)) })
        for sample in int16Samples {
            data.append(contentsOf: withUnsafeBytes(of: sample.littleEndian) { [UInt8](Array($0)) })
        }
        try data.write(to: url, options: .atomic)
    }

    /// Mono float samples from any PCM buffer (interleaved or deinterleaved).
    public static func monoFloatSamples(from buffer: AVAudioPCMBuffer) throws -> [Float] {
        let frames = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        guard frames > 0, channels > 0 else {
            throw OmniVoiceError.invalidAudioFormat
        }
        if let floatData = buffer.floatChannelData {
            if channels == 1 {
                return Array(UnsafeBufferPointer(start: floatData[0], count: frames))
            }
            var out = Array(UnsafeBufferPointer(start: floatData[0], count: frames))
            for c in 1..<channels {
                vDSP_vadd(out, 1, floatData[c], 1, &out, 1, vDSP_Length(frames))
            }
            var scale = 1.0 / Float(channels)
            vDSP_vsmul(out, 1, &scale, &out, 1, vDSP_Length(frames))
            return out
        }
        if let int16Data = buffer.int16ChannelData {
            var floats = [Float](repeating: 0, count: frames)
            if channels == 1 {
                var scale = 1.0 / Float(Int16.max)
                vDSP_vflt16(int16Data[0], 1, &floats, 1, vDSP_Length(frames))
                vDSP_vsmul(floats, 1, &scale, &floats, 1, vDSP_Length(frames))
                return floats
            }
            // Downmix int16 channels
            var tmp = [Float](repeating: 0, count: frames)
            var scale = 1.0 / Float(Int16.max)
            for c in 0..<channels {
                vDSP_vflt16(int16Data[c], 1, &tmp, 1, vDSP_Length(frames))
                vDSP_vsmul(tmp, 1, &scale, &tmp, 1, vDSP_Length(frames))
                vDSP_vadd(floats, 1, tmp, 1, &floats, 1, vDSP_Length(frames))
            }
            var norm = 1.0 / Float(channels)
            vDSP_vsmul(floats, 1, &norm, &floats, 1, vDSP_Length(frames))
            return floats
        }
        throw OmniVoiceError.invalidAudioFormat
    }

    /// Build `AVAudioPCMBuffer` mono non-interleaved float from samples.
    public static func pcmBuffer(from floats: [Float], sampleRate: Double) throws -> AVAudioPCMBuffer {
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        )
        guard let format,
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(floats.count))
        else {
            throw OmniVoiceError.invalidAudioFormat
        }
        buffer.frameLength = AVAudioFrameCount(floats.count)
        guard let chData = buffer.floatChannelData else {
            throw OmniVoiceError.invalidAudioFormat
        }
        for i in 0..<floats.count {
            chData[0][i] = floats[i]
        }
        return buffer
    }
}
