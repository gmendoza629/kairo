import SwiftUI
import AVFoundation
import UIKit

// Jarvis iPhone app.
// Listens through the current audio route (Bluetooth headset or glasses mic),
// cuts each utterance with a simple energy VAD, sends it to the Jarvis server
// on the Mac (over Tailscale) and plays the spoken answer.
// Keeps running with the screen locked (UIBackgroundModes: audio).

@main
struct JarvisApp: App {
    @StateObject private var engine = JarvisEngine()
    var body: some Scene {
        WindowGroup { ContentView().environmentObject(engine) }
    }
}

// MARK: - Settings

enum Config {
    static var server: String {
        get { UserDefaults.standard.string(forKey: "server") ?? "http://100.x.y.z:8765" }
        set { UserDefaults.standard.set(newValue, forKey: "server") }
    }
    static var token: String {
        get { UserDefaults.standard.string(forKey: "token") ?? JarvisSecrets.token }
        set { UserDefaults.standard.set(newValue, forKey: "token") }
    }
}

// MARK: - Engine

final class JarvisEngine: NSObject, ObservableObject, AVAudioPlayerDelegate {
    @Published var running = false
    @Published var status = "Parado"
    @Published var heard = ""
    @Published var reply = ""
    @Published var level: Float = 0
    @Published var route = ""
    @Published var pttHeld = false
    @Published var history: [Line] = []

    struct Line: Identifiable, Decodable {
        let t: String; let who: String; let text: String
        var id: String { t + who + text.prefix(20) }
    }
    private var pendingJob: String?   // reply still being prepared on the Mac

    private let audio = AVAudioEngine()
    private var player: AVAudioPlayer?
    private let targetFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    private var converter: AVAudioConverter?

    // VAD state (touched only on the audio tap queue)
    private var buffer = Data()
    private var inSpeech = false
    private var speechFrames = 0
    private var silenceFrames = 0
    private var noiseFloor: Float = 0.005
    private var busy = false          // waiting for server / playing reply
    private var pttMode = false

    // Tunables (frames of ~100 ms)
    private let startFrames = 2       // 200 ms above threshold to start
    private let endFrames = 15        // 1.5 s of silence to end
    private let maxSeconds = 45.0

    override init() {
        super.init()
        NotificationCenter.default.addObserver(self, selector: #selector(routeChanged),
                                               name: AVAudioSession.routeChangeNotification, object: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(interrupted(_:)),
                                               name: AVAudioSession.interruptionNotification, object: nil)
    }

    func toggle() { running ? stop() : start() }

    func start() {
        let s = AVAudioSession.sharedInstance()
        do {
            try s.setCategory(.playAndRecord, mode: .voiceChat,
                              options: [.allowBluetoothHFP, .allowBluetoothA2DP, .defaultToSpeaker, .mixWithOthers])
            try s.setActive(true)
        } catch { status = "Error de audio: \(error.localizedDescription)"; return }
        AVAudioApplication.requestRecordPermission { ok in
            DispatchQueue.main.async { ok ? self.startEngine() : (self.status = "Sin permiso de micrófono") }
        }
    }

    private func startEngine() {
        let input = audio.inputNode
        let fmt = input.outputFormat(forBus: 0)
        converter = AVAudioConverter(from: fmt, to: targetFormat)
        input.removeTap(onBus: 0)
        let frames = AVAudioFrameCount(fmt.sampleRate / 10)  // ~100 ms
        input.installTap(onBus: 0, bufferSize: frames, format: fmt) { [weak self] buf, _ in
            self?.process(buf)
        }
        do { try audio.start() } catch { status = "No arranca el micro: \(error.localizedDescription)"; return }
        running = true
        status = "Escuchando… di «Kairo»"
        updateRoute()
        ping()
        loadHistory()
    }

    func loadHistory() {
        guard let url = URL(string: Config.server + "/history") else { return }
        var r = URLRequest(url: url, timeoutInterval: 10)
        r.setValue(Config.token, forHTTPHeaderField: "X-Jarvis-Token")
        URLSession.shared.dataTask(with: r) { d, _, _ in
            guard let d = d, let h = try? JSONDecoder().decode([Line].self, from: d) else { return }
            DispatchQueue.main.async { self.history = h }
        }.resume()
    }

    // Ask the Mac every second whether the answer is ready.
    private func poll(_ job: String) {
        guard let url = URL(string: Config.server + "/result/" + job) else { return }
        var r = URLRequest(url: url, timeoutInterval: 15)
        r.setValue(Config.token, forHTTPHeaderField: "X-Jarvis-Token")
        let bg = UIApplication.shared.beginBackgroundTask(withName: "jarvis-poll")
        URLSession.shared.dataTask(with: r) { data, resp, _ in
            defer { UIApplication.shared.endBackgroundTask(bg) }
            let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
            DispatchQueue.main.async {
                guard self.pendingJob == job else { return }
                if code == 200, let data = data, let http = resp as? HTTPURLResponse {
                    self.pendingJob = nil
                    let dec = { (k: String) in (http.value(forHTTPHeaderField: k) ?? "").removingPercentEncoding ?? "" }
                    self.reply = dec("X-Jarvis-Reply")
                    self.play(data)
                    self.loadHistory()
                } else if code == 404 {
                    self.pendingJob = nil; self.busy = false
                    self.status = "Se perdió la respuesta (¿reinicio del Mac?)"
                } else {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1) { self.poll(job) }
                }
            }
        }.resume()
    }

    func stop() {
        audio.inputNode.removeTap(onBus: 0)
        audio.stop()
        player?.stop()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        running = false
        pendingJob = nil; busy = false
        status = "Parado"
        resetVAD()
    }

    // Push-to-talk from the on-screen button
    func pttDown() {
        guard running else { return }
        player?.stop()
        pttMode = true; pttHeld = true
        resetVAD(); inSpeech = true
        busy = false
        status = "Hablando (pulsado)…"
    }

    func pttUp() {
        guard pttHeld else { return }
        pttHeld = false
        let data = buffer
        resetVAD()
        if data.count > 16000 * 2 / 3 { send(data, mode: "ptt") } else { status = "Escuchando… di «Kairo»" }
        pttMode = false
    }

    private func resetVAD() {
        buffer = Data(); inSpeech = false; speechFrames = 0; silenceFrames = 0
    }

    private func process(_ buf: AVAudioPCMBuffer) {
        guard let conv = converter else { return }
        let ratio = targetFormat.sampleRate / buf.format.sampleRate
        let cap = AVAudioFrameCount(Double(buf.frameLength) * ratio + 32)
        guard let out = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: cap) else { return }
        var fed = false
        var err: NSError?
        conv.convert(to: out, error: &err) { _, st in
            if fed { st.pointee = .noDataNow; return nil }
            fed = true; st.pointee = .haveData; return buf
        }
        guard err == nil, out.frameLength > 0, let p = out.int16ChannelData?[0] else { return }
        let n = Int(out.frameLength)
        var sum: Float = 0
        for i in 0..<n { let v = Float(p[i]) / 32768; sum += v * v }
        let rms = sqrt(sum / Float(n))
        DispatchQueue.main.async { self.level = rms }
        let chunk = Data(bytes: p, count: n * 2)

        if pttMode { if pttHeld { buffer.append(chunk) }; return }
        if busy { return }

        let threshold = max(noiseFloor * 3.0, 0.012)
        if !inSpeech {
            noiseFloor = noiseFloor * 0.95 + min(rms, 0.05) * 0.05
            if rms > threshold {
                speechFrames += 1
                buffer.append(chunk)
                if speechFrames >= startFrames { inSpeech = true; silenceFrames = 0 }
            } else {
                speechFrames = 0
                buffer = chunk  // keep ~100 ms of pre-roll
            }
        } else {
            buffer.append(chunk)
            silenceFrames = rms > threshold * 0.7 ? 0 : silenceFrames + 1
            let seconds = Double(buffer.count) / 32000
            if silenceFrames >= endFrames || seconds > maxSeconds {
                let data = buffer
                resetVAD()
                if seconds > 0.6 { send(data, mode: "wake") }
            }
        }
    }

    // MARK: Network

    private func request(_ path: String, body: Data, headers: [String: String] = [:], timeout: Double = 900) -> URLRequest? {
        guard let url = URL(string: Config.server + path) else { return nil }
        var r = URLRequest(url: url, timeoutInterval: timeout)
        r.httpMethod = "POST"
        r.setValue(Config.token, forHTTPHeaderField: "X-Jarvis-Token")
        headers.forEach { r.setValue($1, forHTTPHeaderField: $0) }
        r.httpBody = body
        return r
    }

    func ping() {
        guard let url = URL(string: Config.server + "/ping") else { return }
        var r = URLRequest(url: url, timeoutInterval: 5)
        r.setValue(Config.token, forHTTPHeaderField: "X-Jarvis-Token")
        URLSession.shared.dataTask(with: r) { d, resp, _ in
            let ok = (resp as? HTTPURLResponse)?.statusCode == 200 && d == Data("ok".utf8)
            DispatchQueue.main.async {
                if !ok { self.status = "No llego al Mac (¿Tailscale activo?)" }
            }
        }.resume()
    }

    private func send(_ pcm: Data, mode: String) {
        busy = true
        DispatchQueue.main.async { self.status = mode == "ptt" ? "Pensando…" : "Procesando…" }
        guard let r = request("/talk", body: wav(pcm), headers: ["X-Jarvis-Mode": mode]) else { busy = false; return }
        handle(r)
    }

    func sendPhoto(_ jpeg: Data, ask: String) {
        busy = true
        status = "Mirando la foto…"
        let q = ask.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? ""
        guard let r = request("/photo", body: jpeg, headers: ["X-Jarvis-Ask": q]) else { busy = false; return }
        handle(r)
    }

    private func handle(_ r: URLRequest) {
        let bg = UIApplication.shared.beginBackgroundTask(withName: "jarvis")
        URLSession.shared.dataTask(with: r) { data, resp, err in
            defer { UIApplication.shared.endBackgroundTask(bg) }
            let http = resp as? HTTPURLResponse
            DispatchQueue.main.async {
                guard let http = http, err == nil else {
                    self.status = "Sin conexión con el Mac"; self.busy = false; return
                }
                if http.statusCode == 204 { self.status = "Escuchando… di «Kairo»"; self.busy = false; return }
                let dec = { (k: String) in (http.value(forHTTPHeaderField: k) ?? "").removingPercentEncoding ?? "" }
                if http.statusCode == 202, let data = data, let job = http.value(forHTTPHeaderField: "X-Jarvis-Job") {
                    // Heard: short spoken ack now, real answer when ready.
                    self.heard = dec("X-Jarvis-Heard"); self.reply = ""
                    self.pendingJob = job
                    self.play(data)
                    self.status = "Te he oído. Pensando…"
                    self.loadHistory()
                    self.poll(job)
                    return
                }
                guard http.statusCode == 200, let data = data else {
                    self.status = "Error del servidor (\(http.statusCode))"; self.busy = false; return
                }
                self.heard = dec("X-Jarvis-Heard")
                self.reply = dec("X-Jarvis-Reply")
                self.play(data)
            }
        }.resume()
    }

    private func play(_ wavData: Data) {
        do {
            player = try AVAudioPlayer(data: wavData)
            player?.delegate = self
            player?.play()
            if pendingJob == nil { status = "Hablando…" }
        } catch { status = "No puedo reproducir"; busy = false }
    }

    func audioPlayerDidFinishPlaying(_ p: AVAudioPlayer, successfully flag: Bool) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
            if self.pendingJob != nil { return }   // that was the ack; keep waiting for the answer
            self.resetVAD()
            self.busy = false
            if self.running { self.status = "Escuchando… (sigue sin decir «Jarvis»)" }
        }
    }

    // MARK: Audio session events

    @objc private func routeChanged() { DispatchQueue.main.async { self.updateRoute() } }

    @objc private func interrupted(_ n: Notification) {
        guard let raw = n.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }
        if type == .ended && running {
            DispatchQueue.main.async { try? AVAudioSession.sharedInstance().setActive(true); try? self.audio.start() }
        }
    }

    private func updateRoute() {
        let r = AVAudioSession.sharedInstance().currentRoute
        let i = r.inputs.map { $0.portName }.joined(separator: ", ")
        let o = r.outputs.map { $0.portName }.joined(separator: ", ")
        route = "Micro: \(i)  ·  Sale por: \(o)"
    }

    private func wav(_ pcm: Data) -> Data {
        var d = Data()
        func u32(_ v: UInt32) { var x = v.littleEndian; d.append(Data(bytes: &x, count: 4)) }
        func u16(_ v: UInt16) { var x = v.littleEndian; d.append(Data(bytes: &x, count: 2)) }
        d.append("RIFF".data(using: .ascii)!); u32(UInt32(36 + pcm.count))
        d.append("WAVEfmt ".data(using: .ascii)!); u32(16); u16(1); u16(1)
        u32(16000); u32(32000); u16(2); u16(16)
        d.append("data".data(using: .ascii)!); u32(UInt32(pcm.count))
        d.append(pcm)
        return d
    }
}

// MARK: - UI

struct ContentView: View {
    @EnvironmentObject var j: JarvisEngine
    @State private var showCamera = false
    @State private var showSettings = false

    var body: some View {
        VStack(spacing: 18) {
            HStack {
                Text("KAIRO").font(.system(size: 34, weight: .heavy, design: .rounded))
                Spacer()
                Button { showSettings = true } label: { Image(systemName: "gearshape").font(.title2) }
            }
            Text(j.status).font(.headline).multilineTextAlignment(.center)
            ProgressView(value: min(Double(j.level) * 8, 1)).tint(.orange)
            Text(j.route).font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)

            Button(action: j.toggle) {
                Text(j.running ? "Parar" : "Empezar")
                    .font(.title2.bold()).frame(maxWidth: .infinity).padding()
                    .background(j.running ? Color.red.opacity(0.85) : Color.orange)
                    .foregroundStyle(.white).clipShape(RoundedRectangle(cornerRadius: 16))
            }

            Text("Mantén pulsado para hablar")
                .font(.headline).frame(maxWidth: .infinity).padding(.vertical, 26)
                .background(j.pttHeld ? Color.green.opacity(0.8) : Color.gray.opacity(0.2))
                .clipShape(RoundedRectangle(cornerRadius: 16))
                .gesture(DragGesture(minimumDistance: 0)
                    .onChanged { _ in if !j.pttHeld { j.pttDown() } }
                    .onEnded { _ in j.pttUp() })
                .opacity(j.running ? 1 : 0.4)

            Button { showCamera = true } label: {
                Label("Foto (prueba de «mira»)", systemImage: "camera").frame(maxWidth: .infinity).padding()
                    .background(Color.blue.opacity(0.15)).clipShape(RoundedRectangle(cornerRadius: 16))
            }

            ScrollViewReader { sv in
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) {
                        ForEach(j.history) { l in
                            VStack(alignment: .leading, spacing: 2) {
                                Text("\(l.who) · \(l.t.suffix(8).prefix(5))").font(.caption2).foregroundStyle(.secondary)
                                Text(l.text).font(l.who == "Jarvis" ? .callout.bold() : .callout)
                            }.id(l.id)
                        }
                    }.frame(maxWidth: .infinity, alignment: .leading)
                }
                .onChange(of: j.history.count) { if let last = j.history.last { sv.scrollTo(last.id, anchor: .bottom) } }
            }
        }
        .padding()
        .sheet(isPresented: $showCamera) {
            CameraPicker { img in
                if let img = img, let jpeg = img.jpegData(compressionQuality: 0.7) {
                    j.sendPhoto(jpeg, ask: "¿Qué ves?")
                }
            }
        }
        .sheet(isPresented: $showSettings) { SettingsView() }
    }
}

struct SettingsView: View {
    @Environment(\.dismiss) var dismiss
    @State private var server = Config.server
    @State private var token = Config.token
    var body: some View {
        NavigationStack {
            Form {
                TextField("Servidor", text: $server).textInputAutocapitalization(.never).autocorrectionDisabled()
                SecureField("Token", text: $token)
            }
            .navigationTitle("Ajustes")
            .toolbar { Button("Guardar") { Config.server = server; Config.token = token; dismiss() } }
        }
    }
}

struct CameraPicker: UIViewControllerRepresentable {
    var done: (UIImage?) -> Void
    func makeCoordinator() -> Coord { Coord(done: done) }
    func makeUIViewController(context: Context) -> UIImagePickerController {
        let p = UIImagePickerController()
        p.sourceType = UIImagePickerController.isSourceTypeAvailable(.camera) ? .camera : .photoLibrary
        p.delegate = context.coordinator
        return p
    }
    func updateUIViewController(_ vc: UIImagePickerController, context: Context) {}
    final class Coord: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let done: (UIImage?) -> Void
        init(done: @escaping (UIImage?) -> Void) { self.done = done }
        func imagePickerController(_ p: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            done(info[.originalImage] as? UIImage); p.dismiss(animated: true)
        }
        func imagePickerControllerDidCancel(_ p: UIImagePickerController) { done(nil); p.dismiss(animated: true) }
    }
}
