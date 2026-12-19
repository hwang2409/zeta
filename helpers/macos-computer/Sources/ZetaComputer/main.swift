import AppKit
import Foundation
import ZetaComputerCore

// ZetaComputer.app: run by the gui LaunchAgent as `.../MacOS/ZetaComputer serve`,
// or during setup via LaunchServices as:
//   open -n -g -a ~/Applications/ZetaComputer.app --args setup --result <path>
// It never brings itself or any app forward, and reads no flag, environment variable, or
// file that weakens the hard deny. `~/.zeta/computer/stopped` is the kill switch.

let arguments = Array(CommandLine.arguments.dropFirst())
switch arguments.first {
case "serve":
    break
case "setup":
    exit(Setup.run(arguments: Array(arguments.dropFirst())))
default:
    FileHandle.standardError.write(Data("usage: ZetaComputer serve | setup [--result <path>]\n".utf8))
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
