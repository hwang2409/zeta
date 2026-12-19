import AppKit
import ApplicationServices
import Carbon
import Darwin
import Foundation
import ZetaComputerCore

/// The real macOS behind the core's `Platform`. AX members are called by the engine only
/// for the pinned, lease-listed pid. Files read: the arm token and `~/.zeta/computer/`.
final class MacPlatform: Platform {
    static let tokenDirectory = "/Library/Application Support/dev.zeta.computer"
    static let tokenPath = tokenDirectory + "/arm.json"

    /// The user's home from the password database (the helper reads no environment).
    static let home: String = {
        guard let entry = getpwuid(getuid()), let dir = entry.pointee.pw_dir else { return "/var/empty" }
        return String(cString: dir)
    }()
    static let stateDirectory = home + "/.zeta/computer"
    static var socketPath: String { stateDirectory + "/helper.sock" }
    static var ledgerPath: String { stateDirectory + "/arm-ledger.json" }

    private let systemWide: AXUIElement = {
        let element = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(element, 0.25)
        return element
    }()

    func now() -> Double { Date().timeIntervalSince1970 }

    // MARK: facts

    func runningApps() -> [AppInfo] {
        NSWorkspace.shared.runningApplications.compactMap(appInfo)
    }

    private func appInfo(_ app: NSRunningApplication) -> AppInfo? {
        guard let bundleID = app.bundleIdentifier, let start = Processes.startTime(app.processIdentifier) else { return nil }
        return AppInfo(pid: app.processIdentifier, bundleID: bundleID,
                       executableName: app.executableURL?.lastPathComponent ?? "", startTime: start)
    }

    func processTable() -> [ProcInfo] { Processes.table() }

    func windows() -> [WindowInfo] {
        guard let rows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] else { return [] }
        var bundles: [pid_t: String?] = [:]
        return rows.compactMap { row in
            guard let pid = row[kCGWindowOwnerPID as String] as? pid_t,
                  let id = row[kCGWindowNumber as String] as? CGWindowID,
                  let layer = row[kCGWindowLayer as String] as? Int,
                  let raw = row[kCGWindowBounds as String] as? NSDictionary,
                  let rect = CGRect(dictionaryRepresentation: raw as CFDictionary) else { return nil }
            if bundles[pid] == nil { bundles[pid] = NSRunningApplication(processIdentifier: pid)?.bundleIdentifier }
            return WindowInfo(id: id, pid: pid, bundleID: bundles[pid] ?? nil,
                              ownerName: row[kCGWindowOwnerName as String] as? String ?? "", layer: layer,
                              bounds: Rect(rect.minX, rect.minY, rect.width, rect.height))
        }
    }

    func display(containing rect: Rect) -> (bounds: Rect, scale: Double)? {
        var ids = [CGDirectDisplayID](repeating: 0, count: 8)
        var count: UInt32 = 0
        let target = CGRect(x: rect.x, y: rect.y, width: rect.width, height: rect.height)
        guard CGGetDisplaysWithRect(target, UInt32(ids.count), &ids, &count) == .success, count > 0 else { return nil }
        let best = ids.prefix(Int(count)).max { area(CGDisplayBounds($0).intersection(target)) < area(CGDisplayBounds($1).intersection(target)) }!
        let bounds = CGDisplayBounds(best)
        let scale = CGDisplayCopyDisplayMode(best).map { Double($0.pixelWidth) / Double($0.width) } ?? 1
        return (Rect(bounds.minX, bounds.minY, bounds.width, bounds.height), scale)
    }

    private func area(_ rect: CGRect) -> CGFloat { rect.isNull ? 0 : rect.width * rect.height }

    func session() -> SessionState {
        let dict = CGSessionCopyCurrentDictionary() as? [String: Any] ?? [:]
        let locked = (dict["CGSSessionScreenIsLocked"] as? Int) == 1 || (dict[kCGSessionOnConsoleKey as String] as? Bool) == false
        var securePID = (dict["kCGSSessionSecureInputPID"] as? Int).map { Int32($0) }
        if securePID == nil, IsSecureEventInputEnabled() { securePID = 0 }
        return SessionState(locked: locked, secureInputPID: securePID, accessibilityTrusted: AXIsProcessTrusted(),
                            screenCapturePermitted: CGPreflightScreenCaptureAccess())
    }

    func focusSample() -> FocusSample {
        let front = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let focused = Accessibility.element(systemWide, kAXFocusedApplicationAttribute).flatMap(Accessibility.pid)
        let cursor = CGEvent(source: nil)?.location ?? .zero
        return FocusSample(frontmostPID: front, focusedPID: focused, cursor: Point(cursor.x, cursor.y))
    }

    // MARK: arm token and ledger

    func armToken() -> Arm.TokenFacts? {
        guard let directory = Self.facts(Self.tokenDirectory), let file = Self.facts(Self.tokenPath) else { return nil }
        // O_NOFOLLOW: a symlink is refused by `Arm` from lstat and never opened
        let fd = open(Self.tokenPath, O_RDONLY | O_NOFOLLOW)
        guard fd >= 0 else { return nil }
        defer { close(fd) }
        let contents = FileHandle(fileDescriptor: fd, closeOnDealloc: false).readData(ofLength: 4096)
        return Arm.TokenFacts(directory: directory, file: file, contents: contents)
    }

    static func facts(_ path: String) -> Arm.FileFacts? {
        var info = stat()
        guard lstat(path, &info) == 0 else { return nil }
        let mtime = Double(info.st_mtimespec.tv_sec) + Double(info.st_mtimespec.tv_nsec) / 1e9
        return Arm.FileFacts(ownerUID: info.st_uid, mode: UInt16(info.st_mode & 0o7777),
                             isSymlink: (info.st_mode & S_IFMT) == S_IFLNK, mtime: mtime)
    }

    func readArmLedger() -> Data? { FileManager.default.contents(atPath: Self.ledgerPath) }

    func writeArmLedger(_ data: Data) {
        try? Self.ensureStateDirectory()
        try? data.write(to: URL(fileURLWithPath: Self.ledgerPath), options: .atomic)
    }

    static func ensureStateDirectory() throws {
        try FileManager.default.createDirectory(atPath: stateDirectory, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        chmod(stateDirectory, 0o700)
    }

    // MARK: Accessibility on the pinned pid

    func focusedWindows(pid: Int32) -> (focused: UInt32?, main: UInt32?) { Accessibility.focusedWindows(pid: pid) }
    func sheets(pid: Int32, window: UInt32) -> Set<UInt32> { Accessibility.sheets(pid: pid, window: window) }
    func title(pid: Int32, window: UInt32) -> String? { Accessibility.title(pid: pid, window: window) }
    func accessibility(_ intent: AXIntent, route: Route) -> AXOutcome { Accessibility.perform(intent, route: route) }
    func keyWindowProof(route: Route) -> Bool { Accessibility.keyWindowProof(route: route) }

    // MARK: effects

    /// Launch without activation (`activates = false`). Apps that bring themselves forward
    /// anyway trip the focus watch, which stops and disarms.
    func launch(bundleID: String) throws -> AppInfo {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleID) else {
            throw HelperFailure(.unsupported, "\(bundleID) is not installed")
        }
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = false
        configuration.addsToRecentItems = false
        configuration.promptsUserIfNeeded = false
        let done = DispatchSemaphore(value: 0)
        var launched: NSRunningApplication?
        var failure: Error?
        NSWorkspace.shared.openApplication(at: url, configuration: configuration) { app, error in
            launched = app
            failure = error
            done.signal()
        }
        guard done.wait(timeout: .now() + 15) == .success else { throw HelperFailure(.internal, "launch timed out") }
        if let failure { throw HelperFailure(.unsupported, "launch failed: \(failure.localizedDescription)") }
        guard let launched, let info = appInfo(launched), info.bundleID == bundleID else {
            throw HelperFailure(.internal, "launch returned no app")
        }
        return info
    }

    func capture(windows: [UInt32], rect: Rect, scale: Double) throws -> CapturedImage {
        try Capture.capture(windows: windows, rect: rect, scale: scale)
    }

    func post(_ event: InputEvent, route: Route) -> Bool { EventPoster.post(event, route: route) }
}
