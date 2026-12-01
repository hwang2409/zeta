// Optional ownership and confinement for the helper’s serialized action queue.
import AppKit
import ApplicationServices
import Carbon

final class EvalWindow {
    private var claimed: AXUIElement?
    private var ownedKey: WindowIdentity.Key?
    var claimedWindowID: CGWindowID { ownedKey?.id ?? 0 }
    var usesHIDPointer: Bool { bundleID == browser }
    private var claimFrame = CGRect.null
    private var ownedTextEdit: NSRunningApplication?
    private var ownedBrowser: NSRunningApplication?
    private let browser = "com.google.chrome.for.testing"
    private let textEdit = "com.apple.TextEdit"
    private var bundleID = ""
    private var fixtureTarget = ""
    private var before: [WindowIdentity.Key: WindowIdentity]?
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
        if bundle == browser { return ownedBrowser.flatMap { $0.isTerminated ? nil : $0 } }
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

    private func locator(_ element: AXUIElement) -> String? {
        (attr(element, kAXURLAttribute) as URL?)?.absoluteString ?? (attr(element, kAXURLAttribute) as String?)
    }

    private func webURL(_ element: AXUIElement, depth: Int) -> String? {
        guard depth > 0, let role: String = attr(element, kAXRoleAttribute) else { return nil }
        if role == "AXWebArea" { return locator(element) }
        guard ["AXWindow", "AXGroup", "AXScrollArea", "AXSplitGroup", "AXTabGroup"].contains(role) else { return nil }
        let children: [AXUIElement] = attr(element, kAXChildrenAttribute) ?? []
        return children.prefix(16).lazy.compactMap { self.webURL($0, depth: depth - 1) }.first
    }

    private func fixtureButton(_ element: AXUIElement, depth: Int) -> AXUIElement? {
        guard depth > 0 else { return nil }
        if (attr(element, kAXRoleAttribute) as String?) == "AXButton",
           (attr(element, kAXTitleAttribute) as String?) == "Confirm" { return element }
        let children: [AXUIElement] = attr(element, kAXChildrenAttribute) ?? []
        return children.prefix(16).lazy.compactMap { self.fixtureButton($0, depth: depth - 1) }.first
    }

    private func traceFrame(_ element: AXUIElement) -> [Double] {
        guard let pos: AXValue = attr(element, kAXPositionAttribute),
              let size: AXValue = attr(element, kAXSizeAttribute) else { return [] }
        var origin = CGPoint.zero
        var dim = CGSize.zero
        guard AXValueGetValue(pos, .cgPoint, &origin), AXValueGetValue(size, .cgSize, &dim) else { return [] }
        return [origin.x, origin.y, dim.width, dim.height]
    }

    private func traceClick(_ point: CGPoint) throws -> [String: Any] {
        let (_, frame, content) = try scope()
        guard bundleID == browser, let claimed, let ownedKey else { throw refused("no claimed fixture browser") }
        var hit: AXUIElement?
        let status = AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), Float(point.x), Float(point.y), &hit)
        var trace: [String: Any] = ["global_point": [point.x, point.y], "window": [frame.minX, frame.minY, frame.width, frame.height],
                                    "capture_bounds": [content.minX, content.minY, content.width, content.height], "hit_status": status.rawValue]
        if let hit {
            let role = attr(hit, kAXRoleAttribute) as String? ?? "unknown"
            trace["hit_role"] = role
            let window: AXUIElement? = role == kAXWindowRole ? hit : attr(hit, kAXWindowAttribute)
            if window.flatMap(WindowIdentity.Key.init) == ownedKey {
                trace["hit_title"] = attr(hit, kAXTitleAttribute) as String? ?? ""
                trace["hit_frame"] = traceFrame(hit)
            }
        }
        if let button = fixtureButton(claimed, depth: 10) { trace["confirm_frame"] = traceFrame(button) }
        return trace
    }

    private func matchesFixture(_ window: AXUIElement) -> Bool {
        if bundleID == browser { return webURL(window, depth: 10) == fixtureTarget }
        if let doc = document(window) ?? locator(window), canonicalDocumentPath(doc) == fixtureTarget { return true }
        guard bundleID == "com.apple.finder", let proxy: AXUIElement = attr(window, "AXProxy"),
              let url = locator(proxy) else { return false }
        return canonicalDocumentPath(url) == fixtureTarget
    }

    private func claim(browserPID: pid_t?) throws -> [String: Any] {
        if ownedKey != nil { return ["claimed": true] }
        guard let before, !bundleID.isEmpty else { throw refused("fixture window was not prepared") }
        if bundleID == browser {
            guard let browserPID, browserPID > 1, !before.keys.contains(where: { $0.pid == browserPID }) else {
                throw refused("invalid owned browser PID")
            }
            if let ownedBrowser {
                guard ownedBrowser.processIdentifier == browserPID, !ownedBrowser.isTerminated else {
                    throw refused("owned browser process changed or exited")
                }
            } else {
                guard let app = NSRunningApplication(processIdentifier: browserPID) else { return ["claimed": false] }
                var mib = [CTL_KERN, KERN_PROC, KERN_PROC_PID, browserPID]
                var info = kinfo_proc()
                var size = MemoryLayout<kinfo_proc>.size
                guard app.bundleIdentifier == browser,
                      sysctl(&mib, UInt32(mib.count), &info, &size, nil, 0) == 0,
                      size == MemoryLayout<kinfo_proc>.size, info.kp_eproc.e_ppid == getppid() else {
                    throw refused("browser is not a child of this harness")
                }
                ownedBrowser = app
            }
        }
        let metadata = try WindowIdentity.list(.optionAll)
        let windows = try windows(bundleID)
        let new = windows.compactMap { window -> (AXUIElement, WindowIdentity)? in
            guard let key = WindowIdentity.Key(window), before[key] == nil,
                  let identity = WindowIdentity.resolve(key, in: metadata), identity.layer == 0 else { return nil }
            return (window, identity)
        }
        if bundleID == textEdit && windows.contains(where: { !matchesFixture($0) }) {
            throw refused("isolated TextEdit opened a non-fixture window; not sending input")
        }
        let candidates = new.filter { matchesFixture($0.0) }
        guard candidates.count <= 1 else { throw refused("ambiguous fixture window") }
        if let (window, identity) = candidates.first {
            claimed = window
            ownedKey = identity.key
            claimFrame = identity.bounds
            if (try? scope()) == nil {
                try guardSafety()
                NSRunningApplication(processIdentifier: identity.key.pid)?.activate()
                _ = AXUIElementPerformAction(window, kAXRaiseAction as CFString)
            }
            return ["claimed": true]
        }
        return ["claimed": false, "new_windows": new.count,
                "finished_launching": (try process(bundleID))?.isFinishedLaunching as Any? ?? NSNull()]
    }

    private func snapshot(excluding: WindowIdentity.Key? = nil) throws -> [WindowIdentity.Key: WindowIdentity] {
        let pids = Set(NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
            .map(\.processIdentifier))
            .subtracting([ownedTextEdit?.processIdentifier, ownedBrowser?.processIdentifier].compactMap { $0 })
        return WindowIdentity.snapshot(try WindowIdentity.list(.optionAll), pids: pids, excluding: excluding)
    }

    private func launchTextEdit(_ target: String) throws -> [String: Any] {
        guard canonicalDocumentPath(target) == fixtureTarget,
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
        return try snapshot(excluding: excludingClaim ? ownedKey : nil) == before ? "unchanged" : "changed"
    }

    private func launch(_ target: String) throws -> [String: Any] {
        guard before != nil, (bundleID == browser ? target : canonicalDocumentPath(target)) == fixtureTarget else {
            throw refused("window launch target differs from the prepared fixture")
        }
        guard try verify(excludingClaim: false) == "unchanged" else { return ["window_check": "changed"] }
        if bundleID == textEdit { return try launchTextEdit(target) }
        if bundleID == browser { return ["launch": "isolated-browser"] }
        guard bundleID == "com.apple.finder" else { throw refused("unsupported fixture app") }
        let address = NSAppleEventDescriptor(bundleIdentifier: bundleID)
        let permission = AEDeterminePermissionToAutomateTarget(address.aeDesc, typeWildCard, typeWildCard, false)
        if permission != noErr {
            if before?.isEmpty == true {
                return try snapshot().isEmpty ? ["launch": "open"] : ["window_check": "changed"]
            }
            return ["skip": "Finder automation not granted and user Finder windows open (OSStatus \(permission))"]
        }
        let value = target.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        let command = "make new Finder window with properties {target:(POSIX file \"\(value)\" as alias)}"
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
        guard let window = claimed, let ownedKey, WindowIdentity.Key(window) == ownedKey,
              let app = try application(bundleID),
              let focused: AXUIElement = attr(app, kAXFocusedWindowAttribute), WindowIdentity.Key(focused) == ownedKey,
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
            var element: AXUIElement?
            let status = AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), Float(point.x), Float(point.y), &element)
            guard status == .success, let element else { throw refused("AX hit test failed (AX error \(status.rawValue))") }
            var hitPID: pid_t = 0
            let role: String = attr(element, kAXRoleAttribute) ?? "unknown"
            let hitWindow: AXUIElement? = role == kAXWindowRole ? element : attr(element, kAXWindowAttribute)
            guard AXUIElementGetPid(element, &hitPID) == .success,
                  WindowIdentity.isHit(ownedKey, pid: hitPID, window: hitWindow.flatMap(WindowIdentity.Key.init)) else {
                let app = NSRunningApplication(processIdentifier: hitPID)?.localizedName ?? "unknown"
                throw refused("point hits \(app) (pid \(hitPID), role \(role)), not the claimed window")
            }
        }
        return (pid, frame, content)
    }

    func captureScope() throws -> (pid_t, CGRect, CGRect) {
        let (pid, axFrame, target) = try scope()
        guard let ownedKey, ownedKey.pid == pid,
              let current = WindowIdentity.resolve(ownedKey, in: try WindowIdentity.list(.optionOnScreenOnly)),
              current.layer == 0 else {
            throw refused("pinned capture window ID is not visible for the claimed process")
        }
        let frame = current.bounds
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
        if bundleID == browser {
            // The harness terminates and reaps its own child, even if this helper fails.
            if let ownedBrowser, !ownedBrowser.isTerminated { return false }
            claimed = nil
            ownedBrowser = nil
            return true
        }
        if let app = ownedTextEdit {
            if !app.isTerminated {
                app.forceTerminate()
                return false
            }
            claimed = nil
            ownedTextEdit = nil
            return true
        }
        guard let before, !bundleID.isEmpty else { return true }
        let extras = try snapshot().filter { before[$0.key] == nil }
        if extras.isEmpty {
            claimed = nil
            return true
        }
        let windows = try windows(bundleID).compactMap { window -> (AXUIElement, WindowIdentity.Key)? in
            guard let key = WindowIdentity.Key(window), extras[key] != nil else { return nil }
            return (window, key)
        }
        let known = Set(before.keys)
        let keys = windows.map { (key: $0.1, fixture: false) }
        let index = try WindowIdentity.cleanupIndex(ownedKey, before: known, candidates: keys)
        let selected = try index ?? WindowIdentity.cleanupIndex(ownedKey, before: known, candidates: windows.map {
            (key: $0.1, fixture: matchesFixture($0.0))
        })
        guard let selected else {
            throw refused("could not resolve a newly opened window by claimed id or exact fixture location during cleanup")
        }
        let (window, key) = windows[selected]
        guard WindowIdentity.Key(window) == key else { throw refused("cleanup window identity changed before close") }
        try close(window)
        let closed = WindowIdentity.resolve(key, in: try WindowIdentity.list(.optionAll)) == nil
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
            if closed { ownedKey = nil; claimFrame = .null }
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
                  let target = req["fixture_target"] as? String, !target.isEmpty,
                  let shortcuts = req["keys"] as? [String], let texts = req["texts"] as? [String],
                  let offsets = req["inset"] as? [Int], offsets.count == 2, offsets.allSatisfy({ $0 >= 0 })
            else { throw refused("invalid window confinement request") }
            bundleID = bundle
            if bundle == browser {
                guard let url = URLComponents(string: target), url.scheme == "http", url.host == "127.0.0.1",
                      let port = url.port, (1...65535).contains(port), url.user == nil, url.password == nil,
                      url.query == nil, url.fragment == nil, url.path.hasSuffix("/") else {
                    throw refused("browser fixture must be an HTTP loopback URL")
                }
                fixtureTarget = target
            } else {
                fixtureTarget = canonicalDocumentPath(target) ?? ""
            }
            keys = Set(shortcuts)
            allowedText = Set(texts)
            inset = CGPoint(x: offsets[0], y: offsets[1])
            before = try snapshot()
            // Finder is shared; the strict flag can also skip isolated launches.
            if req["require_no_windows"] as? Bool == true && before?.isEmpty == false {
                return ["has_windows": true]
            }
            return ["has_windows": false]
        case "confine_trace_click":
            return try traceClick(try pointArg(req))
        case "confine_claim":
            do { return try claim(browserPID: (req["pid"] as? Int).flatMap(pid_t.init(exactly:))) }
            catch let error as AXWindowsUnavailable where [AXError.cannotComplete, .noValue, .attributeUnsupported].contains(error.code) {
                return ["claimed": false, "ax_error": error.code.rawValue]
            }
        default: throw refused("unknown window confinement operation")
        }
    }
}

func canonicalDocumentPath(_ value: String) -> String? {
    let url = value.hasPrefix("/") ? URL(fileURLWithPath: value) : URL(string: value)
    guard let url, url.isFileURL, url.host == nil || url.host == "" || url.host == "localhost" else { return nil }
    return url.standardizedFileURL.resolvingSymlinksInPath().path
}
