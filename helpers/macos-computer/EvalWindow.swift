// Optional ownership and confinement for the helper’s serialized action queue.
import AppKit
import ApplicationServices
import Carbon
import Darwin

final class EvalWindow {
    private var claimed: AXUIElement?
    private(set) var claimedWindowID: CGWindowID = 0
    private var claimFrame = CGRect.null
    private var ownedTextEdit: NSRunningApplication?
    private var textEditBefore: [Int: [String]] = [:]
    private let textEdit = "com.apple.TextEdit"
    private var bundleID = ""
    private var marker = ""
    private var documentRoot = ""
    private struct Snapshot {
        let window: AXUIElement
        let fingerprint: [String]
    }

    private var before: [Snapshot]?
    private var keys: Set<String> = []
    private var allowedText: Set<String> = []
    private var inset = CGPoint.zero
    let enabled = CommandLine.arguments.contains("--confine-to-window")

    private func attr<T>(_ element: AXUIElement, _ name: String) -> T? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else { return nil }
        return value as? T
    }

    private func process(_ bundle: String) throws -> NSRunningApplication? {
        if bundle == textEdit { return ownedTextEdit.flatMap { $0.isTerminated ? nil : $0 } }
        let matches = NSRunningApplication.runningApplications(withBundleIdentifier: bundle)
        guard matches.count <= 1 else { throw refused("multiple instances of fixture app") }
        return matches.first
    }

    private func application(_ bundle: String) throws -> AXUIElement? {
        guard let process = try process(bundle) else { return nil }
        let app = AXUIElementCreateApplication(process.processIdentifier)
        AXUIElementSetMessagingTimeout(app, 1)
        return app
    }

    private struct AXWindowsUnavailable: Error {
        let code: AXError
    }

    private func windows(_ bundle: String) throws -> [AXUIElement] {
        guard let app = try application(bundle) else { return [] }
        var value: CFTypeRef?
        let status = AXUIElementCopyAttributeValue(app, kAXWindowsAttribute as CFString, &value)
        if status != .success { throw AXWindowsUnavailable(code: status) }
        guard let windows = value as? [AXUIElement] else {
            throw refused("invalid AXWindows response")
        }
        return windows
    }

    private func refused(_ reason: String) -> HelperError { .notPermitted(reason) }

    private func document(_ window: AXUIElement) -> String? {
        (attr(window, kAXDocumentAttribute) as String?)
            ?? (attr(window, kAXDocumentAttribute) as URL?)?.absoluteString
    }

    private func matches(_ window: AXUIElement) -> Bool {
        if !documentRoot.isEmpty {
            return document(window).flatMap(canonicalDocumentPath) == documentRoot
        }
        let title: String = attr(window, kAXTitleAttribute) ?? ""
        return title == marker
    }

    private func claim() throws -> [String: Any] {
        if claimedWindowID != 0 { return ["claimed": true] }
        guard let before, !bundleID.isEmpty else { throw refused("fixture window was not prepared") }
        let excluded = before.map(\.window)
        let windows = try windows(bundleID)
        if bundleID == textEdit && windows.contains(where: { !matches($0) }) {
            throw refused("isolated TextEdit opened a non-fixture window; not sending input")
        }
        claimed = try claimNewWindow(windows, excluding: excluded, isSame: CFEqual, matches: matches)
        if let claimed {
            // Resolve the exact AX element; never substitute a different window with similar geometry.
            typealias Resolve = @convention(c) (AXUIElement, UnsafeMutablePointer<CGWindowID>) -> AXError.RawValue
            guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "_AXUIElementGetWindow") else {
                throw refused("macOS does not expose an AX capture window identifier")
            }
            var id: CGWindowID = 0
            guard unsafeBitCast(symbol, to: Resolve.self)(claimed, &id) == 0, id != 0 else {
                throw refused("could not resolve the claimed AX window identifier")
            }
            claimFrame = (try? scope().1) ?? .null
            claimedWindowID = id
            return ["claimed": true]
        }
        let newWindows = windows.filter { window in !excluded.contains { CFEqual($0, window) } }
        let observed = newWindows.filter { (attr($0, kAXTitleAttribute) as String?) == marker }.map { window in
            guard let value = document(window) else { return "<missing>" }
            guard let path = canonicalDocumentPath(value), !documentRoot.isEmpty,
                  path.hasPrefix(URL(fileURLWithPath: documentRoot).deletingLastPathComponent().path + "/") else {
                return "<outside fixture>"
            }
            return value
        }
        return ["claimed": false, "new_windows": newWindows.count, "fixture_documents": observed,
                "finished_launching": (try process(bundleID))?.isFinishedLaunching as Any? ?? NSNull()]
    }

    private func tabs(_ item: AXUIElement, depth: Int) -> [String] {
        guard depth > 0, let role: String = attr(item, kAXRoleAttribute) else { return [] }
        if role == "AXRadioButton" || role == "AXTab" {
            let title: String = attr(item, kAXTitleAttribute) ?? ""
            let url: URL? = attr(item, kAXURLAttribute)
            return [title, url?.absoluteString ?? ""]
        }
        guard ["AXWindow", "AXGroup", "AXTabGroup"].contains(role) else { return [] }
        let children: [AXUIElement] = attr(item, kAXChildrenAttribute) ?? []
        return children.flatMap { tabs($0, depth: depth - 1) }
    }

    private func snapshot(_ windows: [AXUIElement]) throws -> [Snapshot] {
        try windows.map { window in
            guard let title: String = attr(window, kAXTitleAttribute) else { throw refused("could not read window title for safety check") }
            let document: String = attr(window, kAXDocumentAttribute) ?? ""
            let tabState = bundleID == "com.apple.Safari" ? tabs(window, depth: 5) : []
            return Snapshot(window: window, fingerprint: [title, document] + tabState)
        }
    }

    private func existingTextEditWindows() throws -> [Int: [String]] {
        let pids = Set(NSRunningApplication.runningApplications(withBundleIdentifier: textEdit)
            .filter { $0.processIdentifier != ownedTextEdit?.processIdentifier }.map { Int($0.processIdentifier) })
        guard let rows = CGWindowListCopyWindowInfo(.optionAll, kCGNullWindowID) as? [[String: Any]] else {
            throw refused("could not read existing TextEdit window metadata")
        }
        var snapshot: [Int: [String]] = [:]
        for row in rows {
            guard let pid = row[kCGWindowOwnerPID as String] as? Int, pids.contains(pid),
                  row[kCGWindowLayer as String] as? Int == 0,
                  let id = row[kCGWindowNumber as String] as? Int else { continue }
            snapshot[id] = [String(pid), row[kCGWindowName as String] as? String ?? ""]
        }
        return snapshot
    }

    private func launchTextEdit(_ target: String) throws -> [String: Any] {
        guard !documentRoot.isEmpty, canonicalDocumentPath(target) == documentRoot,
              let appURL = NSWorkspace.shared.urlForApplication(withBundleIdentifier: textEdit) else {
            throw refused("invalid isolated TextEdit fixture target")
        }
        let existing = Set(NSRunningApplication.runningApplications(withBundleIdentifier: textEdit).map(\.processIdentifier))
        let config = NSWorkspace.OpenConfiguration()
        config.createsNewApplicationInstance = true
        config.arguments = ["-ApplePersistenceIgnoreState", "YES", "-NSQuitAlwaysKeepsWindows", "NO"]
        let completion = DispatchSemaphore(value: 0)
        let lock = NSLock()
        var result: NSRunningApplication?
        var failure = "no fresh TextEdit process returned"
        var abandoned = false
        NSWorkspace.shared.open([URL(fileURLWithPath: target)], withApplicationAt: appURL, configuration: config) { app, error in
            lock.lock()
            defer { lock.unlock(); completion.signal() }
            if let app, app.bundleIdentifier == self.textEdit, !existing.contains(app.processIdentifier) {
                if abandoned { app.forceTerminate() }
                else { result = app }
            }
            if let error { failure = "LaunchServices error \((error as NSError).code)" }
        }
        let timedOut = completion.wait(timeout: .now() + 4) == .timedOut
        lock.lock()
        defer { lock.unlock() }
        ownedTextEdit = result
        if timedOut && result == nil {
            abandoned = true
            throw refused("timed out launching isolated TextEdit")
        }
        guard let result else { throw refused(failure) }
        return ["launch": "isolated-textedit", "pid": result.processIdentifier]
    }

    private func verify(excludingClaim: Bool) throws -> String {
        guard let before else { return "not_checked" }
        if bundleID == textEdit {
            return try existingTextEditWindows() == textEditBefore ? "unchanged" : "changed"
        }
        let windows = try windows(bundleID).filter { window in
            !(excludingClaim && (claimed.map { CFEqual($0, window) } ?? false))
        }
        let after = try snapshot(windows)
        return sameWindowState(before.map { ($0.window, $0.fingerprint) },
                               after.map { ($0.window, $0.fingerprint) }, sameID: CFEqual) ? "unchanged" : "changed"
    }

    private func launch(_ target: String) throws -> [String: Any] {
        guard before != nil else { throw refused("window launch was not prepared") }
        guard try verify(excludingClaim: false) == "unchanged" else { return ["window_check": "changed"] }
        if bundleID == textEdit { return try launchTextEdit(target) }
        guard ["com.apple.Safari", "com.apple.finder"].contains(bundleID) else { throw refused("unsupported fixture app") }
        let address = NSAppleEventDescriptor(bundleIdentifier: bundleID)
        let permission = AEDeterminePermissionToAutomateTarget(address.aeDesc, typeWildCard, typeWildCard, false)
        if permission != noErr {
            if before?.isEmpty == true {
                return try windows(bundleID).isEmpty ? ["launch": "open"] : ["window_check": "changed"]
            }
            let app = bundleID == "com.apple.Safari" ? "Safari" : "Finder"
            return ["skip": "\(app) automation not granted and user \(app) windows open (OSStatus \(permission))"]
        }
        let value = target.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        let command = bundleID == "com.apple.Safari"
            ? "make new document with properties {URL:\"\(value)\"}"
            : "make new Finder window with properties {target:(POSIX file \"\(value)\" as alias)}"
        let source = "with timeout of 3 seconds\n tell application id \"\(bundleID)\" to \(command)\n end timeout"
        try guardSafety()
        var error: NSDictionary?
        guard NSAppleScript(source: source)?.executeAndReturnError(&error) != nil, error == nil else {
            let code = error?[NSAppleScript.errorNumber] as? Int ?? 0
            throw refused("explicit fixture window AppleEvent failed (error \(code)); not retrying")
        }
        NSRunningApplication.runningApplications(withBundleIdentifier: bundleID).first?.activate()
        return ["launch": "appleevent"]
    }

    private func sheets(_ window: AXUIElement) -> [AXUIElement] {
        let children: [AXUIElement] = attr(window, kAXChildrenAttribute) ?? []
        return children.filter { (attr($0, kAXRoleAttribute) as String?) == "AXSheet" }
    }

    private func close(_ window: AXUIElement) throws {
        if let sheet = sheets(window).first {
            guard bundleID == "com.apple.TextEdit" else { throw refused("unexpected fixture dialog") }
            let controls: [AXUIElement] = attr(sheet, kAXChildrenAttribute) ?? []
            guard let discard = controls.first(where: {
                let role: String? = attr($0, kAXRoleAttribute)
                let title: String = attr($0, kAXTitleAttribute) ?? ""
                return role == "AXButton" && ["Don’t Save", "Don't Save"].contains(title)
            }), AXUIElementPerformAction(discard, kAXPressAction as CFString) == .success else {
                throw refused("unexpected dialog on the owned TextEdit document; refusing to save")
            }
        } else {
            guard let button: AXUIElement = attr(window, kAXCloseButtonAttribute),
                  AXUIElementPerformAction(button, kAXPressAction as CFString) == .success else {
                throw refused("could not close fixture window via Accessibility")
            }
        }
    }

    func scope(point: CGPoint? = nil) throws -> (pid_t, CGRect, CGRect) {
        try guardSafety()
        guard let window = claimed, matches(window),
              let app = try application(bundleID),
              let focused: AXUIElement = attr(app, kAXFocusedWindowAttribute), CFEqual(window, focused),
              frontmostBundleID() == bundleID, sheets(window).isEmpty else {
            throw refused("claimed window is not frontmost or has a dialog")
        }
        guard let pos: AXValue = attr(window, kAXPositionAttribute),
              let size: AXValue = attr(window, kAXSizeAttribute) else { throw refused("claimed window has no bounds") }
        var origin = CGPoint.zero
        var dim = CGSize.zero
        var pid: pid_t = 0
        guard AXValueGetValue(pos, .cgPoint, &origin), AXValueGetValue(size, .cgSize, &dim),
              AXUIElementGetPid(window, &pid) == .success else { throw refused("invalid claimed window geometry") }
        guard NSWorkspace.shared.frontmostApplication?.processIdentifier == pid else {
            throw refused("claimed window is not frontmost")
        }
        let frame = CGRect(origin: origin, size: dim)
        let content = CGRect(x: frame.minX + inset.x, y: frame.minY + inset.y,
                             width: frame.width - inset.x, height: frame.height - inset.y)
        guard !content.isEmpty else { throw refused("claimed window has empty content bounds") }
        if let point, !content.contains(point) {
            throw HelperError.actionRefused("point outside claimed window content")
        }
        if let point {
            var hit: AXUIElement?
            let system = AXUIElementCreateSystemWide()
            AXUIElementSetMessagingTimeout(system, 0.5)
            guard AXUIElementCopyElementAtPosition(system, Float(point.x), Float(point.y), &hit) == .success,
                  let hit, CFEqual(hit, window) || (attr(hit, kAXWindowAttribute) as AXUIElement?)
                      .map({ CFEqual($0, window) }) == true else { throw refused("point is covered by another window") }
        }
        return (pid, frame, content)
    }

    func captureScope() throws -> (pid_t, CGRect, CGRect) {
        let (pid, axFrame, target) = try scope()
        let rows = CGWindowListCopyWindowInfo(.optionIncludingWindow, claimedWindowID) as? [[String: Any]]
        guard let row = rows?.first(where: { ($0[kCGWindowNumber as String] as? UInt32) == claimedWindowID }),
              row[kCGWindowOwnerPID as String] as? Int32 == pid,
              row[kCGWindowLayer as String] as? Int == 0,
              let bounds = row[kCGWindowBounds as String] as? NSDictionary,
              let frame = CGRect(dictionaryRepresentation: bounds as CFDictionary) else {
            throw refused("pinned capture window ID is not visible for the claimed process")
        }
        guard frame == axFrame else {
            throw refused("pinned capture bounds differ: claim=\(claimFrame), AX now=\(axFrame), CG now=\(frame)")
        }
        return (pid, frame, target)
    }

    func checkClaim() throws {
        if claimed != nil { _ = try scope() }
    }

    func allow(_ op: String, _ req: [String: Any]) throws {
        switch op {
        case "key":
            let parts = (req["combo"] as? String ?? "").lowercased().components(separatedBy: "+")
            let modifiers = parts.dropLast().map { part in
                switch part {
                case "command", "meta", "super": return "cmd"
                case "opt", "alt": return "option"
                default: return part
                }
            }
            let last = parts.last == "enter" ? "return" : parts.last ?? ""
            let key = (modifiers.sorted() + [last]).joined(separator: "+")
            if ["cmd+c", "cmd+x", "cmd+v"].contains(key) {
                throw HelperError.actionRefused("the shared clipboard is disabled; edit or type within the fixture instead")
            }
            if !keys.contains(key) || req["hold"] as? Bool == true || req["release"] as? Bool == true
                || (req["repeat"] as? Int ?? 1) != 1 { throw HelperError.actionRefused("shortcut is outside the task allowlist") }
        case "type":
            if !allowedText.contains(req["text"] as? String ?? "") { throw HelperError.actionRefused("text is outside the task allowlist") }
        case "mouse_down", "mouse_up": throw HelperError.actionRefused("held pointer buttons are disabled in confined mode")
        case "click":
            if (req["button"] as? String ?? "left") != "left" || (req["count"] as? Int ?? 1) != 1 {
                throw HelperError.actionRefused("only single left clicks are allowed in confined mode")
            }
            fallthrough
        case "scroll":
            if !modifierFlags(req["modifiers"]).isEmpty { throw HelperError.actionRefused("modified pointer actions are disabled") }
        default: break
        }
    }

    func cleanup() throws -> Bool {
        if let app = ownedTextEdit {
            if !app.isTerminated {
                app.forceTerminate()
                return false
            }
            claimed = nil
            ownedTextEdit = nil
            return true
        }
        guard let window = claimed else { return true }
        if try windows(bundleID).contains(where: { CFEqual($0, window) }) {
            try close(window)
        }
        let closed = try !windows(bundleID).contains(where: { CFEqual($0, window) })
        if closed { claimed = nil }
        return closed
    }

    func run(_ op: String, _ req: [String: Any]) throws -> [String: Any] {
        guard enabled else { throw refused("window confinement is not enabled") }
        guard AXIsProcessTrusted() else { throw refused("Accessibility permission is required") }
        if !["confine_close", "confine_verify"].contains(op) { try guardSafety() }
        do { return try control(op, req) }
        catch let error as AXWindowsUnavailable {
            throw refused("could not enumerate fixture app windows (AX error \(error.code.rawValue))")
        }
    }

    private func control(_ op: String, _ req: [String: Any]) throws -> [String: Any] {
        switch op {
        case "confine_close":
            let closed = try cleanup()
            if closed { claimedWindowID = 0; claimFrame = .null }
            return ["closed": closed]
        case "confine_verify":
            let status = try verify(excludingClaim: req["exclude_claim"] as? Bool == true)
            if req["finish"] as? Bool == true && claimed == nil { before = nil; bundleID = "" }
            return ["window_check": status]
        case "confine_launch":
            guard let target = req["target"] as? String else { throw refused("missing launch target") }
            return try launch(target)
        case "confine_prepare":
            guard claimed == nil, ownedTextEdit == nil, let bundle = req["bundle"] as? String,
                  let title = req["marker"] as? String, !title.isEmpty,
                  let root = req["document_root"] as? String,
                  let shortcuts = req["keys"] as? [String], let texts = req["texts"] as? [String],
                  let offsets = req["inset"] as? [Int], offsets.count == 2, offsets.allSatisfy({ $0 >= 0 })
            else { throw refused("invalid window confinement request") }
            bundleID = bundle
            marker = title
            documentRoot = root.isEmpty ? "" : URL(fileURLWithPath: root).standardizedFileURL.resolvingSymlinksInPath().path
            keys = Set(shortcuts)
            allowedText = Set(texts)
            inset = CGPoint(x: offsets[0], y: offsets[1])
            if bundle == textEdit {
                textEditBefore = try existingTextEditWindows()
                before = []
            } else {
                before = try snapshot(windows(bundleID))
            }
            // LaunchServices may reuse a Safari or Finder window instead of opening a new one.
            if req["require_no_windows"] as? Bool == true && (bundle == textEdit ? !textEditBefore.isEmpty : before?.isEmpty == false) {
                return ["has_windows": true]
            }
            return ["has_windows": false]
        case "confine_claim":
            do { return try claim() }
            catch let error as AXWindowsUnavailable where [AXError.cannotComplete, .noValue, .attributeUnsupported].contains(error.code) {
                return ["claimed": false, "ax_error": error.code.rawValue]
            }
        default: throw refused("unknown window confinement operation")
        }
    }
}

func claimNewWindow<Window>(
    _ windows: [Window], excluding before: [Window],
    isSame: (Window, Window) -> Bool, matches: (Window) -> Bool
) throws -> Window? {
    let candidates = windows.filter { window in
        !before.contains(where: { isSame($0, window) }) && matches(window)
    }
    guard candidates.count <= 1 else { throw HelperError.notPermitted("ambiguous fixture window") }
    return candidates.first
}

func sameWindowState<ID>(_ before: [(ID, [String])], _ after: [(ID, [String])], sameID: (ID, ID) -> Bool) -> Bool {
    before.count == after.count && before.allSatisfy { id, values in
        after.contains { sameID(id, $0.0) && values == $0.1 }
    }
}

func canonicalDocumentPath(_ value: String) -> String? {
    let url = value.hasPrefix("/") ? URL(fileURLWithPath: value) : URL(string: value)
    guard let url, url.isFileURL, url.host == nil || url.host == "" || url.host == "localhost" else { return nil }
    return url.standardizedFileURL.resolvingSymlinksInPath().path
}
