import AVFoundation
import Foundation

struct Request: Decodable {
    let voice: String
    let text: String
    let path: String
}

let synthesizer = AVSpeechSynthesizer()
let voices = AVSpeechSynthesisVoice.speechVoices()

func send(ok: Bool) {
    let response = ok ? "{\"ok\":true}\n" : "{\"ok\":false}\n"
    FileHandle.standardOutput.write(Data(response.utf8))
}

func speak(_ request: Request, finished: @escaping () -> Void) {
    let matchingNames = voices.filter { $0.name == request.voice }
    guard let voice = AVSpeechSynthesisVoice(identifier: request.voice)
            ?? (matchingNames.count == 1 ? matchingNames.first : nil) else {
        send(ok: false)
        finished()
        return
    }

    let utterance = AVSpeechUtterance(string: request.text)
    utterance.voice = voice
    let url = URL(fileURLWithPath: request.path)
    var output: AVAudioFile?
    var done = false

    func finish(ok: Bool) {
        done = true
        output = nil
        send(ok: ok)
        finished()
    }

    synthesizer.write(utterance) { audio in
        if done { return }
        guard let pcm = audio as? AVAudioPCMBuffer else {
            finish(ok: false)
            return
        }
        if pcm.frameLength == 0 {
            finish(ok: output != nil)
            return
        }
        do {
            if output == nil {
                output = try AVAudioFile(forWriting: url, settings: pcm.format.settings,
                                         commonFormat: pcm.format.commonFormat,
                                         interleaved: pcm.format.isInterleaved)
            }
            try output?.write(from: pcm)
        } catch {
            finish(ok: false)
        }
    }
}

// Feed one request at a time while AVFoundation runs on the main run loop.
DispatchQueue.global().async {
    let decoder = JSONDecoder()
    while let line = readLine() {
        guard let request = try? decoder.decode(Request.self, from: Data(line.utf8)) else {
            send(ok: false)
            continue
        }
        let complete = DispatchSemaphore(value: 0)
        DispatchQueue.main.async {
            speak(request) { complete.signal() }
        }
        complete.wait()
    }
    exit(0)
}
RunLoop.main.run()
