import Foundation

/// The pinned target: one app process generation and one of its windows.
public struct Pin: Equatable {
    public let app: AppInfo
    public let windowID: UInt32
    /// Same-pid layer > 0 windows that were on screen when the pin was made. They are not
    /// attached to the pin (they belong to some earlier state of the app).
    public let preexisting: Set<UInt32>
    public init(app: AppInfo, windowID: UInt32, preexisting: Set<UInt32>) {
        self.app = app; self.windowID = windowID; self.preexisting = preexisting
    }

    public var target: String { "\(app.bundleID) pid \(app.pid) window \(windowID)" }
}

/// What the last capture saw; actions map points through it and check staleness with it.
public struct CaptureRecord: Equatable {
    public let pin: Pin
    /// Size of the pinned window at capture time, in points.
    public let windowSize: Point
    /// Capture rect origin minus the pinned window origin (non-zero when an attached menu
    /// or sheet extends past the window).
    public let offset: Point
    /// Capture rect size in points: the space of target-local points.
    public let size: Point
    public init(pin: Pin, windowSize: Point, offset: Point, size: Point) {
        self.pin = pin; self.windowSize = windowSize; self.offset = offset; self.size = size
    }
}

public enum Geometry {
    /// Smallest window the target choice considers a user window.
    static let minimumWindow = Point(64, 48)

    /// The target window: the app's `AXFocusedWindow`, else `AXMainWindow`, else its largest
    /// on-screen layer-0 window. A candidate counts only when it is on screen at layer 0.
    public static func targetWindow(pid: Int32, focused: UInt32?, main: UInt32?, windows: [WindowInfo]) -> WindowInfo? {
        let own = windows.filter {
            $0.pid == pid && $0.layer == 0 && $0.bounds.width >= minimumWindow.x && $0.bounds.height >= minimumWindow.y
        }
        for candidate in [focused, main] {
            if let id = candidate, let window = own.first(where: { $0.id == id }) { return window }
        }
        return own.max { $0.bounds.width * $0.bounds.height < $1.bounds.width * $1.bounds.height }
    }

    /// The hit set (review A2): the pinned window, its `AXSheet` children, and same-pid
    /// layer > 0 windows (menus, popovers) that appeared while the pin is live. Any other
    /// pid and any other same-pid layer-0 window are outside it. Order follows `windows`.
    public static func hitSet(pin: Pin, sheets: Set<UInt32>, windows: [WindowInfo]) -> [WindowInfo] {
        windows.filter { window in
            guard window.pid == pin.app.pid else { return false }
            if window.id == pin.windowID || sheets.contains(window.id) { return true }
            return window.layer > 0 && !pin.preexisting.contains(window.id)
        }
    }

    /// Union of the hit set bounds, clipped to the display.
    public static func captureRect(hitSet: [WindowInfo], display: Rect) -> Rect {
        guard let first = hitSet.first else { return Rect(0, 0, 0, 0) }
        return hitSet.dropFirst().reduce(first.bounds) { $0.union($1.bounds) }.intersection(display)
    }

    /// The topmost on-screen window at a global point must be in the hit set (§7 rule 3).
    public static func checkHit(_ point: Point, hitSet: [WindowInfo], windows: [WindowInfo]) -> HelperFailure? {
        guard let top = windows.first(where: { $0.bounds.contains(point) }) else {
            return HelperFailure(.hardDenied, "no window of the target is at that point")
        }
        if let dialog = HardDeny.promptName(top) {
            return HelperFailure(.hardDenied, "that point is on a \(dialog) dialog (credential or permission prompt); the user must answer it")
        }
        if hitSet.contains(where: { $0.id == top.id }) { return nil }
        if top.pid != hitSet.first?.pid {
            return HelperFailure(.hardDenied, "that point is covered by another app (pid \(top.pid)); take a screenshot")
        }
        return HelperFailure(.hardDenied, "that point is in another window of the app; select it first")
    }

    /// Checks that the live pinned window is the one the last capture saw: same window id,
    /// same process generation, same size. A moved window of the same size is fine.
    public static func checkFresh(_ record: CaptureRecord, liveWindow: WindowInfo?, liveApp: AppInfo?) -> HelperFailure? {
        let stale = HelperFailure(.stale, "the target changed since the last screenshot; take a screenshot")
        guard let liveWindow, let liveApp, liveApp.pid == record.pin.app.pid,
              liveApp.startTime == record.pin.app.startTime, liveWindow.id == record.pin.windowID,
              liveWindow.bounds.width == record.windowSize.x, liveWindow.bounds.height == record.windowSize.y
        else { return stale }
        return nil
    }

    /// Target-local point to global points, from the live window origin.
    public static func toGlobal(_ local: Point, record: CaptureRecord, liveWindow: WindowInfo) -> Point {
        Point(liveWindow.bounds.x + record.offset.x + local.x, liveWindow.bounds.y + record.offset.y + local.y)
    }

    public static func checkInside(_ local: Point, record: CaptureRecord) -> HelperFailure? {
        guard local.x >= 0, local.y >= 0, local.x < record.size.x, local.y < record.size.y else {
            return HelperFailure(.badRequest, "point (\(local.x), \(local.y)) is outside the screenshot")
        }
        return nil
    }
}
