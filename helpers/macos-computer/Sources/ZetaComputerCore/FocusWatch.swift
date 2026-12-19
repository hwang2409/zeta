import Foundation

/// One read of the system focus state: system-wide `AXFocusedApplication` pid and the real
/// cursor (`CGEvent(source: nil).location`). The frontmost pid comes from `NSWorkspace`.
public struct FocusSample: Equatable, Sendable {
    public let frontmostPID: Int32?
    public let focusedPID: Int32?
    public let cursor: Point
    public init(frontmostPID: Int32?, focusedPID: Int32?, cursor: Point) {
        self.frontmostPID = frontmostPID; self.focusedPID = focusedPID; self.cursor = cursor
    }
}

/// The focus watch (design §6.1). It detects, it does not prevent. The baseline is fixed at
/// `open_lease`; every later read compares with it, never with the previous read.
public struct FocusWatch: Equatable {
    public let baseline: FocusSample
    /// Sticky: set by the first activation of any app other than the baseline frontmost.
    public private(set) var latched: String?

    public init(baseline: FocusSample) { self.baseline = baseline }

    /// From `NSWorkspace.didActivateApplicationNotification` on the main thread.
    public mutating func applicationActivated(pid: Int32, name: String) {
        guard latched == nil, pid != baseline.frontmostPID else { return }
        latched = "\(name) (pid \(pid)) became the active app"
    }

    /// The change since the baseline, or nil. A latch always wins.
    public func change(_ sample: FocusSample) -> String? {
        if let latched { return latched }
        if sample.frontmostPID != baseline.frontmostPID {
            return "the frontmost app changed to pid \(sample.frontmostPID.map(String.init) ?? "none")"
        }
        if sample.focusedPID != baseline.focusedPID {
            return "keyboard focus moved to pid \(sample.focusedPID.map(String.init) ?? "none")"
        }
        if sample.cursor != baseline.cursor {
            return "the real cursor moved"
        }
        return nil
    }

    /// Sampling schedule (seconds): settle after an action, settle after `launch`, and the
    /// period of the background sampler while a lease is open.
    public static let actionSettle: Double = 0.15
    public static let launchSettle: Double = 2.0
    public static let samplePeriod: Double = 0.25
}
