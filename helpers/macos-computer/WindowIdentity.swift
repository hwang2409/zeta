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
    let owner: String

    init?(_ row: [String: Any]) {
        guard let pid = row[kCGWindowOwnerPID as String] as? pid_t,
              let id = row[kCGWindowNumber as String] as? CGWindowID,
              let layer = row[kCGWindowLayer as String] as? Int,
              let bounds = row[kCGWindowBounds as String] as? NSDictionary,
              let rect = CGRect(dictionaryRepresentation: bounds as CFDictionary) else { return nil }
        self.key = Key(pid: pid, id: id)
        self.bounds = rect
        self.layer = layer
        self.owner = row[kCGWindowOwnerName as String] as? String ?? "unknown"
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

    static func snapshot(_ windows: [Self], pids: Set<pid_t>, excluding: Key? = nil) -> [Key: Self] {
        var result: [Key: Self] = [:]
        for window in windows where window.layer == 0 && pids.contains(window.key.pid) && window.key != excluding {
            result[window.key] = window
        }
        return result
    }

    static func isHit(_ claim: Key, pid: pid_t, window: Key?) -> Bool {
        pid == claim.pid && window == claim
    }

    static func cleanupIndex(_ claim: Key?, before: Set<Key>, candidates: [(key: Key, fixture: Bool)]) throws -> Int? {
        if let claim, let index = candidates.firstIndex(where: { $0.key == claim && !before.contains($0.key) }) {
            return index
        }
        let matches = candidates.indices.filter { index in
            let candidate = candidates[index]
            return candidate.fixture && !before.contains(candidate.key) && (claim == nil || claim?.pid == candidate.key.pid)
        }
        guard matches.count <= 1 else { throw HelperError.notPermitted("ambiguous fixture location during cleanup") }
        return matches.first
    }
}
