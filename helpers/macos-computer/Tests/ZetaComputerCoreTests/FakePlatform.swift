import Foundation
@testable import ZetaComputerCore

/// A scripted macOS. Every protocol call appends its name to `calls`.
final class FakePlatform: Platform {
    var clock: Double = 1000
    var calls: [String] = []
    var apps: [AppInfo] = []
    var procs: [ProcInfo] = []
    var onScreen: [WindowInfo] = []
    var displayBounds = Rect(0, 0, 1920, 1080)
    var scale: Double = 1
    var state = SessionState(locked: false, secureInputPID: nil, accessibilityTrusted: true, screenCapturePermitted: true)
    var stopped = false
    var focused: (UInt32?, UInt32?) = (nil, nil)
    var sheetIDs: Set<UInt32> = []
    var titles: [UInt32: String] = [:]
    var axOutcome: (AXIntent) -> AXOutcome = { _ in .notApplicable }
    var proof = true
    var launched: AppInfo?
    /// Events actually posted, with their routes.
    var posted: [(InputEvent, Route)] = []
    /// Called after each post; tests use it to cancel mid-op from "another thread".
    var afterPost: (Int) -> Void = { _ in }
    var intents: [AXIntent] = []
    var captures: [(windows: [UInt32], rect: Rect, scale: Double)] = []

    func now() -> Double { clock }
    func runningApps() -> [AppInfo] { calls.append("runningApps"); return apps }
    func processTable() -> [ProcInfo] { calls.append("processTable"); return procs }
    func windows() -> [WindowInfo] { calls.append("windows"); return onScreen }
    func display(containing rect: Rect) -> (bounds: Rect, scale: Double)? { calls.append("display"); return (displayBounds, scale) }
    func session() -> SessionState { calls.append("session"); return state }
    func isStopped() -> Bool { calls.append("isStopped"); return stopped }
    func setStopped(_ value: Bool) { calls.append("setStopped"); stopped = value }
    func focusedWindows(pid: Int32) -> (focused: UInt32?, main: UInt32?) { calls.append("focusedWindows"); return focused }
    func sheets(pid: Int32, window: UInt32) -> Set<UInt32> { calls.append("sheets"); return sheetIDs }
    func title(pid: Int32, window: UInt32) -> String? { calls.append("title"); return titles[window] }
    func accessibility(_ intent: AXIntent, route: Route) -> AXOutcome {
        calls.append("accessibility"); intents.append(intent); return axOutcome(intent)
    }
    func keyWindowProof(route: Route) -> Bool { calls.append("keyWindowProof"); return proof }
    func launch(bundleID: String) throws -> AppInfo {
        calls.append("launch")
        guard let launched else { throw HelperFailure(.internal, "no app") }
        apps.append(launched)
        return launched
    }
    func capture(windows: [UInt32], rect: Rect, scale: Double) throws -> CapturedImage {
        calls.append("capture")
        captures.append((windows, rect, scale))
        return CapturedImage(pngBase64: "", width: Int(rect.width * scale), height: Int(rect.height * scale))
    }
    func post(_ event: InputEvent, route: Route) -> Bool {
        calls.append("post")
        posted.append((event, route))
        afterPost(posted.count)
        return true
    }

    /// Restricts `calls` to the entries recorded after `body` starts.
    func callsDuring(_ body: () -> Void) -> [String] {
        let start = calls.count
        body()
        return Array(calls[start...])
    }
}

let textEdit = AppInfo(pid: 100, bundleID: "com.apple.TextEdit", executableName: "TextEdit", startTime: 5)
let terminal = AppInfo(pid: 200, bundleID: "com.apple.Terminal", executableName: "Terminal", startTime: 6)
let docWindow = WindowInfo(id: 7, pid: 100, bundleID: "com.apple.TextEdit", layer: 0, bounds: Rect(100, 50, 800, 600))

/// An engine with a lease on connection 1 and TextEdit running.
func leasedEngine(_ fake: FakePlatform = FakePlatform()) -> (Engine, FakePlatform) {
    fake.apps = [textEdit, terminal]
    fake.procs = [ProcInfo(pid: 100, ppid: 1, hasTTY: false, executablePath: "/System/Applications/TextEdit.app/Contents/MacOS/TextEdit")]
    fake.onScreen = [docWindow]
    let engine = Engine(platform: fake)
    let lease = engine.handle(["id": "l", "op": "open_lease", "session_id": "s1"], connection: 1)
    precondition(lease["ok"] as? Bool == true, "\(lease)")
    return (engine, fake)
}

/// Selects TextEdit and captures.
/// Arms, selects TextEdit, and captures.
func capturedEngine(_ fake: FakePlatform = FakePlatform()) -> (Engine, FakePlatform) {
    let (engine, fake) = leasedEngine(fake)
    let selected = engine.handle(["id": "s", "op": "select", "bundle_id": "com.apple.TextEdit"], connection: 1)
    precondition(selected["ok"] as? Bool == true, "\(selected)")
    let captured = engine.handle(["id": "c", "op": "capture"], connection: 1)
    precondition(captured["ok"] as? Bool == true, "\(captured)")
    return (engine, fake)
}

extension Dictionary where Key == String, Value == Any {
    var ok: Bool { self["ok"] as? Bool ?? false }
    var kind: String? { self["kind"] as? String }
    var completed: Bool? { self["completed"] as? Bool }
    var message: String { self["message"] as? String ?? "" }
}
