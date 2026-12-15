import AVFoundation
import CryptoKit
import FluidAudio
import Foundation

private let rate = 16_000.0
private let packetSamples = 512
private let modelRate = 8_000

private struct Span: Decodable {
    let startSample: Int
    let endSample: Int
}

private struct ReplayError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

private func readAudio(_ path: String) throws -> [Float] {
    let file = try AVAudioFile(forReading: URL(fileURLWithPath: path), commonFormat: .pcmFormatFloat32, interleaved: false)
    guard file.processingFormat.sampleRate == rate, file.processingFormat.channelCount == 1,
          file.length > 0, file.length <= Int64(UInt32.max),
          let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))
    else { throw ReplayError(message: "Expected nonempty 16 kHz mono audio") }
    try file.read(into: buffer)
    guard let samples = buffer.floatChannelData?[0] else { throw ReplayError(message: "Could not read PCM") }
    return Array(UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength)))
}

private struct Frame: Encodable {
    let index: Int
    let receivedSample: Int
    let availableSample: Int
    let speakerScores: [Float]
}

private struct Trial: Encodable {
    let audioSha256: String
    let samples: Int
    let packetSamples: Int
    let diarizerFrameSeconds: Double
    let enrolledSpeaker: Int
    let enrollmentSamples: Int
    let resamplerDelaySamples: Int
    let realtime: Bool
    let packetProcessingP95Milliseconds: Double
    let frames: [Frame]
}

private struct Downsampler {
    // Windowed low-pass filter with 15 samples of delay. Preserve history between packets.
    static let delay = 15
    private static let coefficients: [Float] = {
        let taps = (-delay...delay).map { offset -> Double in
            let phase = 2 * Double.pi * 0.225 * Double(offset)
            let ideal = offset == 0 ? 0.45 : sin(phase) / (Double.pi * Double(offset))
            return ideal * (0.54 + 0.46 * cos(Double.pi * Double(offset) / Double(delay)))
        }
        let dc = taps.reduce(0, +)
        return taps.map { Float($0 / dc) }
    }()
    private var history = [Float](repeating: 0, count: 2 * delay)
    private var phase = 0

    mutating func push(_ chunk: ArraySlice<Float>) -> [Float] {
        let buffered = history + chunk
        var output: [Float] = []
        output.reserveCapacity((chunk.count + 1) / 2)
        for index in stride(from: phase, to: chunk.count, by: 2) {
            let values = buffered[index..<(index + Self.coefficients.count)]
            output.append(zip(values, Self.coefficients).reduce(0) { $0 + $1.0 * $1.1 })
        }
        phase = (phase + chunk.count) % 2
        history = Array(buffered.suffix(history.count))
        return output
    }
}

private func replay(_ audio: [Float], audioHash: String, reference: [Float],
                    model: LSEENDModel, realtime: Bool) throws -> Trial {
    let diarizer = try LSEENDDiarizer(model: model)
    var enrollmentResampler = Downsampler()
    let modelReference = enrollmentResampler.push(reference[...])
    guard let enrolled = try diarizer.enrollSpeaker(withAudio: modelReference, named: "target"),
          let speakerCount = diarizer.numSpeakers, let frameHz = diarizer.modelFrameHz
    else { throw ReplayError(message: "Failed to enroll the inspected target reference") }
    let epoch = ProcessInfo.processInfo.systemUptime
    var frames: [Frame] = []
    var timings: [Double] = []
    var resampler = Downsampler()
    for start in stride(from: 0, to: audio.count, by: packetSamples) {
        let end = min(start + packetSamples, audio.count)
        if realtime {
            let remaining = epoch + Double(end) / rate - ProcessInfo.processInfo.systemUptime
            if remaining > 0 { Thread.sleep(forTimeInterval: remaining) }
        }
        let begin = ProcessInfo.processInfo.systemUptime
        let modelPacket = resampler.push(audio[start..<end])
        let update = try diarizer.process(samples: modelPacket)
        let finished = ProcessInfo.processInfo.systemUptime
        timings.append((finished - begin) * 1000)
        guard let chunk = update?.chunkResult else { continue }
        let available = realtime ? max(end, Int(ceil((finished - epoch) * rate))) : end
        for offset in 0..<chunk.finalizedFrameCount {
            let from = offset * speakerCount
            let scores = Array(chunk.finalizedPredictions[from..<(from + speakerCount)])
            frames.append(Frame(index: chunk.startFrame + offset, receivedSample: end,
                                availableSample: available, speakerScores: scores))
        }
    }
    // No finalizeSession. Its silence padding would add data that was never captured.
    let p95 = timings.sorted()[Int(ceil(Double(timings.count) * 0.95)) - 1]
    return Trial(audioSha256: audioHash, samples: audio.count, packetSamples: packetSamples, diarizerFrameSeconds: 1 / frameHz,
                 enrolledSpeaker: enrolled.index, enrollmentSamples: reference.count,
                 resamplerDelaySamples: Downsampler.delay, realtime: realtime,
                 packetProcessingP95Milliseconds: p95, frames: frames)
}

private func run() throws {
    let arguments = Array(CommandLine.arguments.dropFirst())
    let realtime = arguments.first == "--realtime"
    let paths = Array(arguments.dropFirst(realtime ? 1 : 0))
    guard paths.count >= 5 else {
        throw ReplayError(message: "Usage: webcall-lseend [--realtime] MODEL.mlmodelc REFERENCE.wav SPANS.json OUTPUT_DIR MICROPHONE.wav ...")
    }
    let output = URL(fileURLWithPath: paths[3], isDirectory: true)
    let audioPaths = Array(paths.dropFirst(4))
    let stems = audioPaths.map { URL(fileURLWithPath: $0).deletingPathExtension().lastPathComponent }
    guard Set(stems).count == stems.count else { throw ReplayError(message: "Input WAV names must be distinct") }
    let source = try readAudio(paths[1])
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    let spans = try decoder.decode([Span].self, from: Data(contentsOf: URL(fileURLWithPath: paths[2])))
    var reference: [Float] = []
    var previousEnd = 0
    for span in spans {
        guard previousEnd <= span.startSample, span.startSample < span.endSample, span.endSample <= source.count
        else { throw ReplayError(message: "Reference spans must be ordered, disjoint, and within the recording") }
        reference.append(contentsOf: source[span.startSample..<span.endSample])
        previousEnd = span.endSample
    }
    guard reference.count >= Int(rate * 2) else { throw ReplayError(message: "Use at least two seconds of inspected reference") }
    let model = try LSEENDModel(modelURL: URL(fileURLWithPath: paths[0]), computeUnits: .cpuOnly)
    guard model.metadata.sampleRate == modelRate else { throw ReplayError(message: "Expected an 8 kHz LS-EEND model") }
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    let encoder = JSONEncoder()
    encoder.keyEncodingStrategy = .convertToSnakeCase
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    for (path, stem) in zip(audioPaths, stems) {
        let audio = try readAudio(path)
        guard audio != source else { throw ReplayError(message: "Use an earlier, separate reference WAV") }
        let digest = SHA256.hash(data: try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe))
        let audioHash = digest.map { String(format: "%02x", $0) }.joined()
        let trial = try replay(audio, audioHash: audioHash, reference: reference, model: model, realtime: realtime)
        try encoder.encode(trial).write(to: output.appendingPathComponent(stem + ".lseend.json"), options: .atomic)
        print("\(stem): \(trial.frames.count) frames, target slot \(trial.enrolledSpeaker)")
    }
}

do {
    try run()
} catch {
    FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
    exit(1)
}
