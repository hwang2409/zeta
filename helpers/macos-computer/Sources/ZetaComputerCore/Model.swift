import Foundation

/// A point in global display points (origin top left of the main display), or in
/// target-local points when the name says so.
public struct Point: Equatable, Sendable {
    public var x: Double
    public var y: Double
    public init(_ x: Double, _ y: Double) { self.x = x; self.y = y }
}

public struct Rect: Equatable, Sendable {
    public var x: Double
    public var y: Double
    public var width: Double
    public var height: Double
    public init(_ x: Double, _ y: Double, _ width: Double, _ height: Double) {
        self.x = x; self.y = y; self.width = width; self.height = height
    }

    public var origin: Point { Point(x, y) }
    public var isEmpty: Bool { width <= 0 || height <= 0 }

    public func contains(_ p: Point) -> Bool {
        p.x >= x && p.y >= y && p.x < x + width && p.y < y + height
    }

    public func union(_ other: Rect) -> Rect {
        let minX = min(x, other.x), minY = min(y, other.y)
        let maxX = max(x + width, other.x + other.width), maxY = max(y + height, other.y + other.height)
        return Rect(minX, minY, maxX - minX, maxY - minY)
    }

    public func intersection(_ other: Rect) -> Rect {
        let minX = max(x, other.x), minY = max(y, other.y)
        let maxX = min(x + width, other.x + other.width), maxY = min(y + height, other.y + other.height)
        return maxX > minX && maxY > minY ? Rect(minX, minY, maxX - minX, maxY - minY) : Rect(0, 0, 0, 0)
    }
}

/// A running GUI app, as the platform reports it.
public struct AppInfo: Equatable, Sendable {
    public let pid: Int32
    public let bundleID: String
    public let executableName: String
    /// Process start time; with the pid it names one process generation.
    public let startTime: Double
    public init(pid: Int32, bundleID: String, executableName: String, startTime: Double) {
        self.pid = pid; self.bundleID = bundleID; self.executableName = executableName; self.startTime = startTime
    }
}

/// One row of the process table. Only these facts are read for any process (data rule).
public struct ProcInfo: Equatable, Sendable {
    public let pid: Int32
    public let ppid: Int32
    public let hasTTY: Bool
    public let executablePath: String
    public init(pid: Int32, ppid: Int32, hasTTY: Bool, executablePath: String) {
        self.pid = pid; self.ppid = ppid; self.hasTTY = hasTTY; self.executablePath = executablePath
    }
}

/// One on-screen window from the window server list, front to back. No titles.
public struct WindowInfo: Equatable, Sendable {
    public let id: UInt32
    public let pid: Int32
    public let bundleID: String?
    /// `kCGWindowOwnerName`: the second key for owners without a bundle id.
    public let ownerName: String
    public let layer: Int
    public let bounds: Rect
    public init(id: UInt32, pid: Int32, bundleID: String?, ownerName: String = "", layer: Int, bounds: Rect) {
        self.id = id; self.pid = pid; self.bundleID = bundleID; self.ownerName = ownerName
        self.layer = layer; self.bounds = bounds
    }
}

/// The typed failure kinds. The first 13 equal slice 1's `FailureKind`; `aborted` answers
/// a request whose op was cancelled by `release_all` or a closed socket.
public enum FailureKind: String, Sendable {
    case needsForeground = "needs_foreground"
    case unsupported
    case notAllowed = "not_allowed"
    case hardDenied = "hard_denied"
    case promptVisible = "prompt_visible"
    case killed
    case locked
    case secureInput = "secure_input"
    case notPermitted = "not_permitted"
    case stale
    case focusChanged = "focus_changed"
    case badRequest = "bad_request"
    case `internal`
    case aborted
}

public struct HelperFailure: Error, Equatable {
    public let kind: FailureKind
    public let message: String
    public var completed: Bool
    public init(_ kind: FailureKind, _ message: String, completed: Bool = false) {
        self.kind = kind; self.message = message; self.completed = completed
    }
}
