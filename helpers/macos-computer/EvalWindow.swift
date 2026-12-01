// Optional ownership and confinement for the helper’s serialized action queue.
import AppKit
import ApplicationServices

final class EvalWindow {
    private var claimed: AXUIElement?
    private var ownedKey: WindowIdentity.Key?
    var isBrowserTrial: Bool { enabled && bundleID == browser }
    private var claimFrame = CGRect.null
    private var browserClaimWindows: Set<WindowIdentity.Key>?
    private var owner: WindowIdentity.Ownership?
    private var launchStarted: Date?
    private var cleanupIncomplete: String?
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

    private func process() -> NSRunningApplication? {
        guard let owner, let app = runningOwner(owner), app.bundleIdentifier == bundleID else { return nil }
        return app
    }

    private func application() -> AXUIElement? {
        guard let process = process() else { return nil }
        let app = AXUIElementCreateApplication(process.processIdentifier)
        AXUIElementSetMessagingTimeout(app, 1)
        return app
    }

    private struct AXWindowsUnavailable: Error {
        let code: AXError
    }

    private func windows() throws -> [AXUIElement] {
        guard let app = application() else { throw refused("fixture process is unavailable") }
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

    private func matchesFixture(_ window: AXUIElement) -> Bool {
        if bundleID == browser { return webURL(window, depth: 10) == fixtureTarget }
        guard let doc = document(window) ?? locator(window) else { return false }
        return canonicalDocumentPath(doc) == fixtureTarget
    }

    private func claim(browserPID: pid_t?) throws -> [String: Any] {
        if ownedKey != nil { return ["claimed": true] }
        guard let before, !bundleID.isEmpty else { throw refused("fixture window was not prepared") }
        if bundleID == browser {
            guard let browserPID, browserPID > 1 else { throw refused("invalid owned browser PID") }
            try registerBrowser(browserPID)
            if owner == nil { return ["claimed": false] }
        }
        let metadata = try WindowIdentity.list(.optionAll)
        let windows = try windows()
        let new = windows.compactMap { window -> (AXUIElement, WindowIdentity)? in
            guard let key = WindowIdentity.Key(window), before[key] == nil,
                  let identity = WindowIdentity.resolve(key, in: metadata), identity.isUserWindow else { return nil }
            return (window, identity)
        }
        if bundleID == textEdit && windows.contains(where: { !matchesFixture($0) }) {
            throw refused("isolated TextEdit opened a non-fixture window; not sending input")
        }
        let candidates = new.filter { matchesFixture($0.0) }
        guard candidates.count <= 1 else { throw refused("ambiguous fixture window") }
        if let (window, identity) = candidates.first {
            if let owner {
                guard runningOwner(owner) != nil, owner.pid == identity.key.pid else {
                    throw refused("fixture process changed during claim")
                }
                if bundleID == browser {
                    browserClaimWindows = Set(try WindowIdentity.list(.optionAll).lazy.map(\.key).filter { $0.pid == owner.pid })
                }
                self.owner?.windows.insert(identity.key)
            }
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
                "finished_launching": process()?.isFinishedLaunching as Any? ?? NSNull()]
    }

    private func processBirth(_ pid: pid_t) -> (started: Date, parent: pid_t)? {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size else { return nil }
        let seconds = Double(info.pbi_start_tvsec) + Double(info.pbi_start_tvusec) / 1_000_000
        return (Date(timeIntervalSince1970: seconds), pid_t(info.pbi_ppid))
    }

    private func runningOwner(_ owner: WindowIdentity.Ownership) -> NSRunningApplication? {
        guard let app = NSRunningApplication(processIdentifier: owner.pid), !app.isTerminated,
              processBirth(owner.pid)?.started == owner.started else { return nil }
        return app
    }

    private func registerBrowser(_ pid: pid_t) throws {
        if let owner {
            guard owner.pid == pid else { throw refused("owned browser PID changed") }
            return
        }
        guard let app = NSRunningApplication(processIdentifier: pid) else { return }
        guard let birth = processBirth(pid), birth.parent == getppid(), let launchStarted,
              birth.started >= launchStarted, app.bundleIdentifier == browser, !app.isTerminated else {
            throw refused("browser is not a fresh child of this harness")
        }
        owner = .init(pid: pid, started: birth.started)
    }

    private func snapshot() throws -> [WindowIdentity.Key: WindowIdentity] {
        let windows = try WindowIdentity.list(.optionAll)
        let apps = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
        var excluded: Set<WindowIdentity.Key> = []
        if let owner {
            let start = processBirth(owner.pid)?.started
            excluded = owner.windows.filter { owner.owns($0, currentStart: start) }
        }
        return WindowIdentity.snapshot(windows, pids: Set(apps.map(\.processIdentifier)), excluding: excluded)
    }

    private func ownedAppSettled() throws -> Bool {
        guard let owner else { return true }
        if runningOwner(owner) != nil { return false }
        let replacement = NSRunningApplication(processIdentifier: owner.pid)
        if replacement == nil || replacement?.isTerminated == true {
            if try WindowIdentity.list(.optionAll).contains(where: { owner.windows.contains($0.key) }) { return false }
        }
        self.owner = nil
        return true
    }

    private func prepareSnapshot() throws -> [WindowIdentity.Key: WindowIdentity] {
        let deadline = DispatchTime.now() + 2
        while try !ownedAppSettled() {
            guard DispatchTime.now() < deadline else {
                throw HelperError.internalError("previously owned fixture processes or windows did not exit")
            }
            try guardSafety()
            try checkKilled(currentKill())
            Thread.sleep(forTimeInterval: 0.05)
        }
        try guardSafety()
        return try snapshot()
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
        NSWorkspace.shared.open([URL(fileURLWithPath: target)], withApplicationAt: appURL, configuration: config) { app, error in
            lock.lock()
            defer { lock.unlock(); completion.signal() }
            if let app, app.bundleIdentifier == self.textEdit, !existing.contains(app.processIdentifier) {
                result = app
            }
            if let error { failure = "LaunchServices error \((error as NSError).code)" }
        }
        let timedOut = completion.wait(timeout: .now() + 4) == .timedOut
        lock.lock()
        defer { lock.unlock() }
        if timedOut && result == nil { throw HelperError.internalError("timed out launching isolated TextEdit") }
        guard let result, let start = processBirth(result.processIdentifier)?.started, let launchStarted, start >= launchStarted else {
            throw refused(failure)
        }
        owner = .init(pid: result.processIdentifier, started: start)
        return ["launch": "isolated-textedit", "pid": result.processIdentifier]
    }

    private func verify() throws -> [String: Any] {
        guard let before else { return ["window_check": "not_checked"] }
        let after = try snapshot()
        if after == before { return ["window_check": "unchanged"] }
        return ["window_check": "changed", "window_changes": WindowIdentity.changes(from: before, to: after, bundle: bundleID)]
    }

    private func launch(_ target: String) throws -> [String: Any] {
        guard before != nil, (bundleID == browser ? target : canonicalDocumentPath(target)) == fixtureTarget else {
            throw refused("window launch target differs from the prepared fixture")
        }
        let verification = try verify()
        guard verification["window_check"] as? String == "unchanged" else { return verification }
        launchStarted = Date()
        if bundleID == textEdit { return try launchTextEdit(target) }
        if bundleID == browser { return ["launch": "isolated-browser"] }
        throw refused("unsupported fixture app")
    }

    private func sheets(_ window: AXUIElement) -> [AXUIElement] {
        let children: [AXUIElement] = attr(window, kAXChildrenAttribute) ?? []
        return children.filter { (attr($0, kAXRoleAttribute) as String?) == "AXSheet" }
    }

    func scope(point: CGPoint? = nil, browserPressIgnoring indicatorWindows: Set<WindowIdentity.Key>? = nil) throws -> (target: WindowIdentity.Key, frame: CGRect, content: CGRect, hit: AXUIElement?, root: AXUIElement) {
        try guardSafety()
        guard let window = claimed, let ownedKey, WindowIdentity.Key(window) == ownedKey,
              let app = application(),
              let focused: AXUIElement = attr(app, kAXFocusedWindowAttribute), WindowIdentity.Key(focused) == ownedKey,
              frontmostBundleID() == bundleID else {
            throw refused("claimed window is not frontmost")
        }
        guard sheets(window).isEmpty else { throw refused("claimed window has a dialog") }
        guard let pos: AXValue = attr(window, kAXPositionAttribute),
              let size: AXValue = attr(window, kAXSizeAttribute) else { throw refused("claimed window has no bounds") }
        var origin = CGPoint.zero
        var dim = CGSize.zero
        guard AXValueGetValue(pos, .cgPoint, &origin), AXValueGetValue(size, .cgSize, &dim) else {
            throw refused("invalid claimed window geometry")
        }
        guard NSWorkspace.shared.frontmostApplication?.processIdentifier == ownedKey.pid else {
            throw refused("claimed window is not frontmost")
        }
        let frame = CGRect(origin: origin, size: dim)
        let content = CGRect(x: frame.minX + inset.x, y: frame.minY + inset.y,
                             width: frame.width - inset.x, height: frame.height - inset.y)
        guard !content.isEmpty else { throw refused("claimed window has empty content bounds") }
        if let point, !content.contains(point) {
            throw HelperError.actionRefused("point outside claimed window content")
        }
        var hit: AXUIElement?
        if let point {
            let status = AXUIElementCopyElementAtPosition(AXUIElementCreateSystemWide(), Float(point.x), Float(point.y), &hit)
            guard status == .success, let element = hit else { throw refused("AX hit test failed (AX error \(status.rawValue))") }
            var hitPID: pid_t = 0
            let role: String = attr(element, kAXRoleAttribute) ?? "unknown"
            let hitWindow: AXUIElement? = role == kAXWindowRole ? element : attr(element, kAXWindowAttribute)
            let hitKey = hitWindow.flatMap(WindowIdentity.Key.init)
            let hasPID = AXUIElementGetPid(element, &hitPID) == .success
            if hasPID, !WindowIdentity.isHit(ownedKey, pid: hitPID, window: hitKey),
               let indicatorWindows, isBrowserTrial, let browserClaimWindows,
               hitPID == ownedKey.pid, role == kAXMenuItemRole,
               try WindowIdentity.isBrowserPopup(ownedKey, baseline: browserClaimWindows, pid: hitPID,
                   role: role, window: hitKey, point: point, onscreen: WindowIdentity.list(.optionOnScreenOnly),
                   indicatorWindows: indicatorWindows) {
                guard try scope().target == ownedKey else { throw refused("popup claim changed") }
                return (ownedKey, frame, content, hit, window)
            }
            guard hasPID, WindowIdentity.isHit(ownedKey, pid: hitPID, window: hitKey) else {
                let app = NSRunningApplication(processIdentifier: hitPID)?.localizedName ?? "unknown"
                throw refused("point hits \(app) (pid \(hitPID), role \(role)), not the claimed window")
            }
        }
        return (ownedKey, frame, content, hit, window)
    }

    func captureScope() throws -> (WindowIdentity.Key, CGRect, CGRect) {
        let (owner, axFrame, target, _, _) = try scope()
        guard let current = WindowIdentity.resolve(owner, in: try WindowIdentity.list(.optionOnScreenOnly)),
              current.layer == 0 else {
            throw refused("pinned capture window ID is not visible for the claimed process")
        }
        let frame = current.bounds
        guard frame == axFrame else {
            throw refused("pinned capture bounds differ: claim=\(claimFrame), AX now=\(axFrame), CG now=\(frame)")
        }
        return (owner, frame, target)
    }

    func checkClaim() throws {
        if claimed != nil { _ = try scope() }
    }

    func allow(_ op: String, _ req: [String: Any]) throws {
        switch op {
        case "ax_action":
            if req["action"] as? String == "set_value",
               !allowedText.contains(req["text"] as? String ?? "") {
                throw HelperError.actionRefused("text is outside the task allowlist")
            }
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

    private func closeTextEdit(_ owner: WindowIdentity.Ownership, _ app: NSRunningApplication) throws -> Bool {
        var closeRequested = false
        var sheetAnswered = false
        var quitRequested = false
        let deadline = DispatchTime.now() + 2
        while DispatchTime.now() < deadline {
            if try ownedAppSettled() { return true }
            if quitRequested { Thread.sleep(forTimeInterval: 0.05); continue }
            let topLevel = try windows()
            switch owner.textEditCleanup(topLevel.map { WindowIdentity.Key($0) }, currentStart: processBirth(owner.pid)?.started) {
            case .leaveRunning: return false
            case .quitGracefully:
                try guardSafety()
                guard app.terminate() else { return false }
                quitRequested = true
            case .closeFixture:
                guard let window = claimed, let ownedKey,
                      topLevel.contains(where: { CFEqual($0, window) && WindowIdentity.Key($0) == ownedKey }),
                      matchesFixture(window) else { return false }
                guard let children: [AXUIElement] = attr(window, kAXChildrenAttribute) else { return false }
                let sheets = children.filter { (attr($0, kAXRoleAttribute) as String?) == kAXSheetRole }
                if !closeRequested {
                    guard sheets.isEmpty, let button: AXUIElement = attr(window, kAXCloseButtonAttribute) else { return false }
                    try guardSafety()
                    guard AXUIElementPerformAction(button, kAXPressAction as CFString) == .success else { return false }
                    closeRequested = true
                } else if !sheetAnswered, sheets.count == 1, let sheet = sheets.first,
                          let parent: AXUIElement = attr(sheet, kAXParentAttribute), CFEqual(parent, window),
                          let children: [AXUIElement] = attr(sheet, kAXChildrenAttribute) {
                    let discard = children.filter {
                        (attr($0, kAXRoleAttribute) as String?) == kAXButtonRole &&
                        ["Delete", "Don’t Save", "Don't Save"].contains(attr($0, kAXTitleAttribute) as String? ?? "")
                    }
                    guard discard.count == 1, let button = discard.first,
                          let parent: AXUIElement = attr(button, kAXParentAttribute), CFEqual(parent, sheet) else { return false }
                    try guardSafety()
                    guard AXUIElementPerformAction(button, kAXPressAction as CFString) == .success else { return false }
                    sheetAnswered = true
                }
            }
            Thread.sleep(forTimeInterval: 0.05)
        }
        return try ownedAppSettled()
    }

    func cleanup() throws -> Bool {
        browserClaimWindows = nil
        if cleanupIncomplete != nil { return true }
        if let owner, let app = runningOwner(owner) {
            if app.bundleIdentifier == browser && bundleID == browser {
                app.forceTerminate()
                return false
            }
            guard app.bundleIdentifier == textEdit && bundleID == textEdit else {
                throw refused("unexpected fixture process during cleanup")
            }
            do {
                if try !closeTextEdit(owner, app) { cleanupIncomplete = "TextEdit PID \(owner.pid) did not close safely" }
            } catch let error as AXWindowsUnavailable {
                cleanupIncomplete = "TextEdit PID \(owner.pid) left running (AX error \(error.code.rawValue))"
            }
        } else if try !ownedAppSettled() { return false }
        claimed = nil
        return true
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
            if bundleID == browser, owner == nil, let pid = (req["pid"] as? Int).flatMap(pid_t.init(exactly:)), pid > 1 {
                do { try registerBrowser(pid) }
                catch { return ["closed": false, "browser_registration_refused": true] }
                if owner == nil { return ["closed": false] }
            }
            let closed = try cleanup()
            if closed { ownedKey = nil; claimFrame = .null }
            if let cleanupIncomplete { return ["closed": closed, "cleanup_incomplete": cleanupIncomplete] }
            return ["closed": closed]
        case "confine_verify":
            let status = try verify()
            if req["finish"] as? Bool == true && claimed == nil {
                before = nil
                bundleID = ""
                if cleanupIncomplete != nil { owner = nil; cleanupIncomplete = nil }
            }
            return status
        case "confine_launch":
            guard let target = req["target"] as? String else { throw refused("missing launch target") }
            return try launch(target)
        case "confine_prepare":
            guard claimed == nil, let bundle = req["bundle"] as? String, [browser, textEdit].contains(bundle),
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
            before = try prepareSnapshot()
            if req["require_no_windows"] as? Bool == true && before?.isEmpty == false {
                return ["has_windows": true]
            }
            return ["has_windows": false]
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
