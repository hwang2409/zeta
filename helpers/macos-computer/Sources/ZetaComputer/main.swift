import AppKit
import Foundation
import ZetaComputerCore

// ZetaComputer.app: run by the gui LaunchAgent as `.../MacOS/ZetaComputer serve`.
// It starts disarmed (or restores an arm under rule (b), see Arm.swift), never brings
// itself or any app forward, and reads no flag, environment variable, or file that weakens
// a check.

guard CommandLine.arguments.dropFirst().first == "serve" else {
    FileHandle.standardError.write(Data("usage: ZetaComputer serve\n".utf8))
    exit(2)
}

let engine = Engine(platform: MacPlatform())
let server = Server(engine: engine, path: MacPlatform.socketPath)
do {
    try server.start()
} catch {
    FileHandle.standardError.write(Data("ZetaComputer: \(error)\n".utf8))
    exit(1)
}

// The activation latch (design §6.1) needs a live main run loop; it never blocks.
NSWorkspace.shared.notificationCenter.addObserver(
    forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main
) { note in
    guard let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication else { return }
    engine.applicationActivated(pid: app.processIdentifier, name: app.localizedName ?? app.bundleIdentifier ?? "an app")
}

// The 4 Hz focus sampler runs off main; its AX reads have a messaging timeout.
Thread {
    while true {
        engine.focusTick()
        usleep(UInt32(FocusWatch.samplePeriod * 1_000_000))
    }
}.start()

// SIGTERM (`zeta computer stop` fallback, LaunchAgent unload): release held input first.
signal(SIGTERM, SIG_IGN)
let termination = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
termination.setEventHandler {
    _ = engine.handle(["id": "sigterm", "op": "release_all"], connection: 0)
    usleep(300_000)
    exit(0)
}
termination.resume()

NSApplication.shared.run()
