import AVFoundation
import CoreML
import Foundation

/// On-device OmniVoice TTS using Core ML (iOS 17+, macOS 14+).
///
/// Reproduces upstream `OmniVoice.generate` (k2-fsa/OmniVoice) for the auto-voice and
/// voice-design modes: build the style + text prompt, estimate the length, run masked
/// decoding over `OmniVoice_GeneratorStep.mlpackage`, decode the codes with
/// `OmniVoice_Vocoder.mlpackage`, then peak-normalize, fade and pad.
///
/// The model directory holds ``OmniVoiceModelNames/requiredFiles``.
///
/// Parity gaps with upstream: no voice cloning (needs the Higgs encoder plus a reference
/// transcript), no long-text chunking (one pass up to the GeneratorStep sequence limit),
/// no silence trimming in post-processing.
@available(iOS 17.0, macOS 14.0, *)
public actor OmniVoiceKit {
    /// Options for each generation call.
    public struct Config: Sendable {
        /// Masked-decoding steps (upstream default 32; fewer is faster and rougher).
        public var numSteps: Int
        /// Speaking rate: > 1 shortens the generated audio, < 1 lengthens it.
        public var speed: Float
        /// Language id such as `"en"` or `"ja"`; `nil` = language-agnostic.
        public var language: String?
        public var guidanceScale: Float
        /// Fixed seed for reproducible output; `nil` = random.
        public var seed: UInt64?

        public init(
            numSteps: Int = 32,
            speed: Float = 1.0,
            language: String? = nil,
            guidanceScale: Float = 2.0,
            seed: UInt64? = nil
        ) {
            self.numSteps = numSteps
            self.speed = speed
            self.language = language
            self.guidanceScale = guidanceScale
            self.seed = seed
        }
    }

    static let sampleRate = 24_000.0

    private let decoder: MaskedDecoder
    private let vocoder: VocoderEngine
    private let tokenizer: BPETokenizer

    /// - Parameters:
    ///   - modelDirectory: Directory containing ``OmniVoiceModelNames/requiredFiles``.
    ///   - computeUnits: Defaults to `.cpuOnly`. The GeneratorStep has a flexible sequence
    ///     length; on the GPU every new length costs a ~45 s shader compile (and loading
    ///     ~80 s), on the Neural Engine a step takes seconds. On the CPU a step is ~150 ms
    ///     at 130 positions (M-series Mac).
    public init(modelDirectory: URL, computeUnits: MLComputeUnits = .cpuOnly) throws {
        for name in OmniVoiceModelNames.requiredFiles {
            let url = modelDirectory.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw OmniVoiceError.modelNotFound("Missing \(name) in \(modelDirectory.path).")
            }
        }
        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = computeUnits
        self.decoder = try MaskedDecoder(
            configuration: mlConfig,
            generatorPackageURL: modelDirectory.appendingPathComponent(OmniVoiceModelNames.generatorStepPackage)
        )
        self.vocoder = try VocoderEngine(
            configuration: mlConfig,
            vocoderPackageURL: modelDirectory.appendingPathComponent(OmniVoiceModelNames.vocoderPackage)
        )
        self.tokenizer = try BPETokenizer(modelDirectory: modelDirectory)
    }

    /// Auto voice (the model picks a voice).
    public func generate(text: String, config: Config = Config()) async throws -> AVAudioPCMBuffer {
        try await run(text: text, instruct: nil, config: config)
    }

    /// Voice design from structured attributes (or their custom instruction).
    public func generate(
        text: String,
        voiceAttributes: VoiceAttributes,
        config: Config = Config()
    ) async throws -> AVAudioPCMBuffer {
        let prompt = voiceAttributes.prompt
        return try await run(text: text, instruct: prompt.isEmpty ? nil : prompt, config: config)
    }

    /// Voice cloning is not available in the Core ML pipeline yet.
    public func generate(
        text: String,
        referenceAudio: AVAudioPCMBuffer,
        config: Config = Config()
    ) async throws -> AVAudioPCMBuffer {
        throw OmniVoiceError.unsupported(
            "Voice cloning is not available on-device yet. Use auto voice or voice design."
        )
    }

    // MARK: - Pipeline

    private func run(text: String, instruct: String?, config: Config) async throws -> AVAudioPCMBuffer {
        let target = Self.combineText(text)
        guard !target.isEmpty else { throw OmniVoiceError.tokenizeFailed("Empty text.") }

        let prompt = Self.promptIDs(
            tokenizer: tokenizer,
            text: target,
            language: config.language,
            instruct: instruct.map(Self.normalizeInstruct)
        )
        let frames = max(
            VocoderEngine.minimumFrames,
            DurationEstimator.targetFrames(for: target, speed: Double(config.speed))
        )

        var options = MaskedDecodingOptions()
        options.numSteps = max(1, config.numSteps)
        options.guidanceScale = config.guidanceScale

        let codes: [Int32]
        if let seed = config.seed {
            var rng = SeededGenerator(seed: seed)
            codes = try await decoder.decode(prompt: prompt, targetFrames: frames, options: options, rng: &rng)
        } else {
            var rng = SystemRandomNumberGenerator()
            codes = try await decoder.decode(prompt: prompt, targetFrames: frames, options: options, rng: &rng)
        }

        var samples = try await vocoder.decode(codes: codes, frames: frames)
        Self.postProcess(&samples, sampleRate: Self.sampleRate)
        return try AudioProcessor.pcmBuffer(from: samples, sampleRate: Self.sampleRate)
    }

    /// Upstream `_prepare_inference_inputs` without reference audio:
    /// `<|lang_start|>…<|lang_end|><|instruct_start|>…<|instruct_end|>` + `<|text_start|>…<|text_end|>`.
    static func promptIDs(tokenizer: BPETokenizer, text: String, language: String?, instruct: String?) -> [Int32] {
        let lang = (language?.isEmpty == false) ? language! : "None"
        let style = "<|lang_start|>\(lang)<|lang_end|><|instruct_start|>\(instruct ?? "None")<|instruct_end|>"
        return tokenizer.encode(style) + tokenizer.encode("<|text_start|>\(text)<|text_end|>")
    }

    /// Upstream `_combine_text` for a target text with no reference text.
    static func combineText(_ text: String) -> String {
        var s = text.trimmingCharacters(in: .whitespacesAndNewlines)
        s = s.replacingOccurrences(of: "[\r\n]+", with: "", options: .regularExpression)
        s = s.replacingOccurrences(of: "\u{FF08}", with: "(").replacingOccurrences(of: "\u{FF09}", with: ")")
        s = s.replacingOccurrences(of: "[ \t]+", with: " ", options: .regularExpression)
        s = s.replacingOccurrences(
            of: "(?<=[\u{4E00}-\u{9FFF}])\\s+|\\s+(?=[\u{4E00}-\u{9FFF}])",
            with: "",
            options: .regularExpression
        )
        return s
    }

    /// English instruct items lower-cased and joined with ", " (upstream `_resolve_instruct`
    /// normalization; Chinese items keep the full-width comma).
    static func normalizeInstruct(_ raw: String) -> String {
        let items = raw
            .components(separatedBy: CharacterSet(charactersIn: ",\u{FF0C}"))
            .map { $0.trimmingCharacters(in: .whitespaces).lowercased() }
            .filter { !$0.isEmpty }
        let chinese = items.contains { $0.unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) } }
        return items.joined(separator: chinese ? "\u{FF0C}" : ", ")
    }

    /// Upstream `_post_process_audio` without silence removal: peak to 0.5, 0.1 s linear
    /// fade in/out, 0.1 s of silence on each side.
    static func postProcess(_ samples: inout [Float], sampleRate: Double) {
        guard !samples.isEmpty else { return }
        let peak = samples.reduce(0) { max($0, abs($1)) }
        if peak > 1e-6 {
            let g = 0.5 / peak
            for i in samples.indices { samples[i] *= g }
        }
        let fade = min(Int(0.1 * sampleRate), samples.count / 2)
        if fade > 1 {
            for i in 0..<fade {
                let w = Float(i) / Float(fade - 1)
                samples[i] *= w
                samples[samples.count - 1 - i] *= w
            }
        }
        let pad = [Float](repeating: 0, count: Int(0.1 * sampleRate))
        samples = pad + samples + pad
    }
}

/// SplitMix64, for reproducible decoding when ``OmniVoiceKit/Config/seed`` is set.
struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
