import Foundation

/// Session facts read without prompting (preflight calls only).
public struct SessionState: Equatable, Sendable {
    public let locked: Bool
    /// `kCGSSessionSecureInputPID` when secure input is on.
    public let secureInputPID: Int32?
    public let accessibilityTrusted: Bool
    /// `CGPreflightScreenCaptureAccess()`; every ScreenCaptureKit call needs it true.
    public let screenCapturePermitted: Bool
    public init(locked: Bool, secureInputPID: Int32?, accessibilityTrusted: Bool, screenCapturePermitted: Bool) {
        self.locked = locked; self.secureInputPID = secureInputPID
        self.accessibilityTrusted = accessibilityTrusted; self.screenCapturePermitted = screenCapturePermitted
    }
}

/// One R1 (Accessibility) attempt on the pinned pid. Points are global.
public enum AXIntent: Equatable, Sendable {
    /// AXPress on the actionable element at the point (left click, no modifiers).
    case press(at: Point)
    /// AXShowMenu on the element at the point (right click).
    case showMenu(at: Point)
    /// Select the line under the point in a text element (triple click).
    case selectLine(at: Point)
    /// Set the scroll bar value of the scroll area at the point.
    case scroll(at: Point, dx: Int, dy: Int)
    /// Set `AXSelectedText` on the app-level focused element, then read back `AXValue`.
    case setText(String)
    /// Press the menu-bar item whose command char and modifiers match.
    case menuKey(Keys.Combo)
    /// Press the dialog default (Return) or cancel (Escape) button.
    case dialogKey(Keys.Combo)
}

public enum AXOutcome: Equatable, Sendable {
    /// Done; `verified` when a read-back confirmed the effect.
    case done(verified: Bool)
    /// R1 does not apply here; the ladder goes on to R2.
    case notApplicable
    /// The element is a secure text field.
    case secureField
    /// The element belongs to another window or pid.
    case outsideTarget
}

/// The captured image, already PNG-encoded.
public struct CapturedImage: Equatable, Sendable {
    public let pngBase64: String
    public let width: Int
    public let height: Int
    public init(pngBase64: String, width: Int, height: Int) {
        self.pngBase64 = pngBase64; self.width = width; self.height = height
    }
}

/// Everything the engine needs from macOS. The ZetaComputer target implements it with AX,
/// ScreenCaptureKit, CGEvent/SkyLight, libproc, and NSWorkspace; tests use a fake. The
/// engine calls AX members only for the pinned, lease-listed pid (data rule).
public protocol Platform: AnyObject {
    func now() -> Double

    // read-only facts
    func runningApps() -> [AppInfo]
    func processTable() -> [ProcInfo]
    /// On-screen windows of all pids, front to back. No titles.
    func windows() -> [WindowInfo]
    /// The display that contains most of `rect`: its bounds in points and pixel scale.
    func display(containing rect: Rect) -> (bounds: Rect, scale: Double)?
    func session() -> SessionState
    func focusSample() -> FocusSample
    func armToken() -> Arm.TokenFacts?
    func readArmLedger() -> Data?
    func writeArmLedger(_ data: Data)

    // Accessibility on the pinned pid
    func focusedWindows(pid: Int32) -> (focused: UInt32?, main: UInt32?)
    func sheets(pid: Int32, window: UInt32) -> Set<UInt32>
    func title(pid: Int32, window: UInt32) -> String?
    func accessibility(_ intent: AXIntent, route: Route) -> AXOutcome
    /// cua's in-app key-window move, then `AXFocusedWindow` re-read equals the window.
    func keyWindowProof(route: Route) -> Bool

    // effects
    /// `NSWorkspace.openApplication` with `activates = false`; returns the new app.
    func launch(bundleID: String) throws -> AppInfo
    func capture(windows: [UInt32], rect: Rect, scale: Double) throws -> CapturedImage
    /// Posts one event to the route's pid; false when the route's process generation is gone
    /// or the transport is not available.
    func post(_ event: InputEvent, route: Route) -> Bool
}
