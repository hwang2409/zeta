import AppKit
import ApplicationServices
import Darwin

struct WindowIdentity: Equatable {
    struct Key: Hashable {
        let pid: pid_t
        let id: CGWindowID

        init(pid: pid_t, id: CGWindowID) { self.pid = pid; self.id = id }

        init?(_ window: AXUIElement) {
            typealias Resolve = @convention(c) (AXUIElement, UnsafeMutablePointer<CGWindowID>) -> AXError.RawValue
            guard let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "_AXUIElementGetWindow") else { return nil }
            var pid: pid_t = 0
            var id: CGWindowID = 0
            guard AXUIElementGetPid(window, &pid) == .success,
                  unsafeBitCast(symbol, to: Resolve.self)(window, &id) == 0, id != 0 else { return nil }
            self.init(pid: pid, id: id)
        }
    }

    let key: Key
    let bounds: CGRect
    let layer: Int
    let onscreen: Bool

    var isUserWindow: Bool {
        layer == 0 && onscreen && bounds.width >= 64 && bounds.height >= 48
    }

    init?(_ row: [String: Any]) {
        guard let pid = row[kCGWindowOwnerPID as String] as? pid_t,
              let id = row[kCGWindowNumber as String] as? CGWindowID,
              let layer = row[kCGWindowLayer as String] as? Int,
              let bounds = row[kCGWindowBounds as String] as? NSDictionary,
              let rect = CGRect(dictionaryRepresentation: bounds as CFDictionary) else { return nil }
        self.key = Key(pid: pid, id: id)
        self.bounds = rect
        self.layer = layer
        self.onscreen = row[kCGWindowIsOnscreen as String] as? Bool ?? false
    }

    static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.key == rhs.key && lhs.bounds == rhs.bounds && lhs.layer == rhs.layer
    }

    static func list(_ options: CGWindowListOption) throws -> [Self] {
        guard let rows = CGWindowListCopyWindowInfo(options, kCGNullWindowID) as? [[String: Any]] else {
            throw HelperError.notPermitted("could not read window metadata")
        }
        return try rows.map { row in
            guard let identity = Self(row) else { throw HelperError.notPermitted("incomplete window metadata") }
            return identity
        }
    }

    static func resolve(_ key: Key, in windows: [Self]) -> Self? {
        windows.first { $0.key == key }
    }

    struct Ownership {
        let pid: pid_t
        let started: Date
        var windows: Set<Key> = []

        func owns(_ key: Key, currentStart: Date?) -> Bool {
            currentStart == started && key.pid == pid && windows.contains(key)
        }

        enum TextEditCleanup { case closeFixture, quitGracefully, leaveRunning }

        func textEditCleanup(_ topLevelWindows: [Key?], currentStart: Date?) -> TextEditCleanup {
            guard currentStart == started else { return .leaveRunning }
            if topLevelWindows.isEmpty { return .quitGracefully }
            if topLevelWindows.contains(where: { $0.map { windows.contains($0) } == true }) { return .closeFixture }
            return .leaveRunning
        }
    }

    static func snapshot(_ windows: [Self], pids: Set<pid_t>, excluding: Set<Key> = []) -> [Key: Self] {
        var result: [Key: Self] = [:]
        for window in windows where window.isUserWindow && pids.contains(window.key.pid) && !excluding.contains(window.key) {
            result[window.key] = window
        }
        return result
    }

    static func changes(from before: [Key: Self], to after: [Key: Self], bundle: String) -> [[String: Any]] {
        Set(before.keys).union(after.keys).sorted { ($0.pid, $0.id) < ($1.pid, $1.id) }.compactMap { key in
            let change: String
            let window: Self
            switch (before[key], after[key]) {
            case (nil, let new?): change = "added"; window = new
            case (let old?, nil): change = "removed"; window = old
            case (let old?, let new?) where old != new: change = "bounds-changed"; window = new
            default: return nil
            }
            return ["bundle_id": bundle, "pid": key.pid, "window_number": key.id,
                    "layer": window.layer, "change": change]
        }
    }

    static func isHit(_ claim: Key, pid: pid_t, window: Key?) -> Bool {
        pid == claim.pid && window == claim
    }

    static func isBrowserPopup(_ claim: Key, baseline: Set<Key>?, pid: pid_t, role: String,
                               window: Key?, point: CGPoint, onscreen: [Self], indicatorWindows: Set<Key>) -> Bool {
        // Only registerBrowser's birth-verified child with a disposable profile gets a baseline.
        // Unlike TextEdit, user windows cannot open into that isolated CfT process.
        guard let baseline, pid == claim.pid, role == kAXMenuItemRole else { return false }
        // Only the helper's own click-through indicator is not an occluder.
        let covering = onscreen.filter { $0.onscreen && $0.bounds.contains(point) && !indicatorWindows.contains($0.key) }
        // Quartz lists front to back. 101 is the native select layer measured on CfT.
        guard let popup = covering.first, popup.key.pid == pid, popup.layer == 101,
              !baseline.contains(popup.key), window == nil || window == popup.key else { return false }
        return covering.dropFirst().allSatisfy { $0.key.pid != pid || $0.layer != 101 }
    }
}
