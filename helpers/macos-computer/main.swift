// zeta computer-use helper: JSON-lines stdio protocol for native macOS capture + input.
// one request per line: {"id":int,"op":str,...args}
// one response per line: {"id":int,"ok":true,...} or {"id":int,"ok":false,"error":{"code","message"}}
// capture = ScreenCaptureKit; input = CGEvent. refuses while locked / secure input.
// kill switch: ctrl+opt+cmd+esc makes every later op fail with "killed" until restart.

import AppKit
import ApplicationServices
import Carbon.HIToolbox
import CoreGraphics
import Foundation
import ScreenCaptureKit

let helperVersion = "0.1.0"

// MARK: - errors

enum HelperError: Error {
    case locked
    case secureInput
    case notPermitted(String)
    case killed
    case staleElement
    case badRequest(String)
    case actionRefused(String)
    case outcomeUnverified
    case settleUnavailable
    case internalError(String)

    var code: String {
        switch self {
        case .locked: return "locked"
        case .secureInput: return "secure_input"
        case .notPermitted: return "not_permitted"
        case .killed: return "killed"
        case .staleElement: return "stale_element"
        case .badRequest: return "bad_request"
        case .actionRefused: return "action_refused"
        case .outcomeUnverified: return "outcome_unverified"
        case .settleUnavailable: return "settle_unavailable"
        case .internalError: return "internal"
        }
    }

    var message: String {
        switch self {
        case .locked: return "screen is locked"
        case .secureInput: return "secure input is enabled"
        case .notPermitted(let m): return m
        case .killed: return "kill switch engaged; restart the helper"
        case .staleElement: return "stale element id; take a fresh observation with observe"
        case .badRequest(let m), .actionRefused(let m): return m
        case .outcomeUnverified: return "AX edit outcome unverified; observe and read_text before retrying"
        case .settleUnavailable: return "settle unavailable"
        case .internalError(let m): return m
        }
    }
}

// MARK: - kill switch flag (set from the event-tap thread, read from the main loop)

final class Flag {
    private let lock = NSLock()
    private var value = false
    private var observers: [() -> Void] = []

    func observe(_ observer: @escaping () -> Void) {
        lock.lock()
        observers.append(observer)
        let alreadySet = value
        lock.unlock()
        if alreadySet { observer() }
    }

    func set() {
        lock.lock()
        guard !value else { lock.unlock(); return }
        value = true
        let callbacks = observers
        lock.unlock()
        callbacks.forEach { $0() }
    }

    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }

    // Linearize dispatch or reply against a concurrent stop without holding the lock across I/O.
    func claimIfLive() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return !value
    }
}

let killed = Flag()

func killCallback(
    proxy: CGEventTapProxy, type: CGEventType, event: CGEvent, userInfo: UnsafeMutableRawPointer?
) -> Unmanaged<CGEvent>? {
    if type == .keyDown {
        let keycode = event.getIntegerValueField(.keyboardEventKeycode)
        let flags = event.flags
        if keycode == Int64(kVK_Escape)
            && flags.contains(.maskControl)
            && flags.contains(.maskAlternate)
            && flags.contains(.maskCommand)
        {
            activeKill.set()
        }
    }
    return Unmanaged.passUnretained(event)
}

// best-effort: needs Accessibility. if it cannot be created (headless CI, no grant) the helper
// still runs; input ops just fail with not_permitted on their own.
private let killSwitchInstall = DispatchGroup()
private let killSwitchInstalled = Flag()

func installKillSwitch() {
    killSwitchInstall.enter()
    let thread = Thread {
        let mask = CGEventMask(1 << CGEventType.keyDown.rawValue)
        guard
            let tap = CGEvent.tapCreate(
                tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
                eventsOfInterest: mask, callback: killCallback, userInfo: nil),
            let source = CFMachPortCreateRunLoopSource(nil, tap, 0)
        else {
            killSwitchInstall.leave()
            FileHandle.standardError.write(
                Data("zeta-computer-helper: kill switch unavailable (grant Accessibility)\n".utf8))
            return
        }
        CFRunLoopAddSource(CFRunLoopGetCurrent(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        if CGEvent.tapIsEnabled(tap: tap) { killSwitchInstalled.set() }
        killSwitchInstall.leave()
        CFRunLoopRun()
    }
    thread.name = "zeta-computer-helper.killswitch"
    thread.start()
}

// MARK: - system state

func sessionDictionary() -> [String: Any] {
    guard let dict = CGSessionCopyCurrentDictionary() as? [String: Any] else { return [:] }
    return dict
}

func screenIsLocked() -> Bool {
    let dict = sessionDictionary()
    if let locked = dict["CGSSessionScreenIsLocked"] as? Int, locked == 1 { return true }
    if let onConsole = dict[kCGSessionOnConsoleKey as String] as? Bool, onConsole == false {
        return true
    }
    return false
}

func secureInputEnabled() -> Bool {
    return IsSecureEventInputEnabled()
}

func frontmostBundleID() -> String {
    return NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? ""
}

// cua (github.com/trycua/cua, MIT) refuses input while a macOS security/consent prompt owns the
// input — platform-macos/src/security_prompt.rs (KEYCHAIN_PROMPT_OWNERS). we borrow the idea in a
// minimal form: if the frontmost app is one of those prompt owners (keychain / admin password /
// Touch ID panel), refuse input. complements IsSecureEventInputEnabled, which cua lacks.
let securityPromptBundleIDs: Set<String> = [
    "com.apple.SecurityAgent",
    "com.apple.LocalAuthentication.UIAgent",
]

func securityPromptFrontmost() -> Bool {
    guard let bundleID = NSWorkspace.shared.frontmostApplication?.bundleIdentifier else {
        return false
    }
    return isSecurityPrompt(bundleID, confined: evalWindow.enabled)
}

func isSecurityPrompt(_ bundleID: String, confined: Bool) -> Bool {
    securityPromptBundleIDs.contains(bundleID) || (confined && ["com.apple.CoreServicesUIAgent", "com.apple.UserNotificationCenter"].contains(bundleID))
}

// MARK: - capture

struct Capture {
    let pngBase64: String
    let width: Int
    let height: Int
    let scale: Double
    let originX: Int
    let originY: Int
}

func captureWithSafety<T>(
    _ safety: @escaping () throws -> Void, _ capture: () async throws -> T
) async throws -> T {
    try safety()
    let value = try await capture()
    try safety()
    return value
}

func shareableContent() async throws -> SCShareableContent {
    try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
}

func rawCaptureImage(_ filter: SCContentFilter, _ config: SCStreamConfiguration) async throws -> CGImage {
    try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
}

func captureSynchronously<T>(_ capture: @escaping () async throws -> T) throws -> T {
    let sem = DispatchSemaphore(value: 0)
    var result: Result<T, Error>!
    Task {
        do { result = .success(try await capture()) }
        catch { result = .failure(error) }
        sem.signal()
    }
    sem.wait()
    return try result.get()
}

func claimedCaptureWindow(_ windows: [SCWindow], key: WindowIdentity.Key, frame: CGRect) throws -> SCWindow {
    let matches = windows.filter {
        $0.windowID == key.id && $0.owningApplication?.processID == key.pid && $0.windowLayer == 0
    }
    guard matches.count == 1, let window = matches.first else {
        throw HelperError.notPermitted("could not identify claimed capture window")
    }
    guard window.frame == frame else {
        throw HelperError.notPermitted("pinned capture bounds differ: AX/CG=\(frame), ScreenCaptureKit=\(window.frame)")
    }
    return window
}

func captureDisplay(_ index: Int) throws -> Capture {
    let confined = evalWindow.enabled
    if confined { _ = try evalWindow.captureScope() }
    return try captureSynchronously {
        let content = try await shareableContent()
        let filter: SCContentFilter
        let bounds: CGRect
        let crop: CGRect?
        if confined {
            let (key, frame, target) = try evalWindow.captureScope()
            let window = try claimedCaptureWindow(content.windows, key: key, frame: frame)
            filter = SCContentFilter(desktopIndependentWindow: window)
            bounds = target
            crop = CGRect(x: target.minX - frame.minX, y: target.minY - frame.minY,
                          width: target.width, height: target.height)
        } else {
            guard index >= 0, index < content.displays.count else {
                throw HelperError.badRequest("display \(index) out of range (have \(content.displays.count))")
            }
            let display = content.displays[index]
            filter = SCContentFilter(display: display, excludingWindows: [])
            bounds = CGDisplayBounds(display.displayID)
            crop = nil
        }
        let scale = Double(filter.pointPixelScale)
        let rect = filter.contentRect
        let config = SCStreamConfiguration()
        config.width = Int((rect.width * scale).rounded())
        config.height = Int((rect.height * scale).rounded())
        config.showsCursor = true
        if confined { config.ignoreShadowsSingleWindow = true }
        let capture = try await captureWithSafety({
            try guardSafety()
            if confined, try evalWindow.captureScope().2 != bounds {
                throw HelperError.notPermitted("claimed window moved during capture")
            }
        }) { try await rawCaptureImage(filter, config) }
        let cgImage: CGImage
        if let crop {
            let pixels = crop.applying(CGAffineTransform(scaleX: scale, y: scale)).integral
            guard let cropped = capture.cropping(to: pixels), cropped.width == Int(pixels.width),
                  cropped.height == Int(pixels.height) else { throw HelperError.notPermitted("invalid claimed capture bounds") }
            cgImage = cropped
        } else { cgImage = capture }
        let rep = NSBitmapImageRep(cgImage: cgImage)
        guard let png = rep.representation(using: .png, properties: [:]) else {
            throw HelperError.internalError("png encode failed")
        }
        // Refuse bytes if protection began during encoding as well.
        try guardSafety()
        if confined, try evalWindow.captureScope().2 != bounds {
            throw HelperError.notPermitted("claimed window moved during screenshot encoding")
        }
        return Capture(
            pngBase64: png.base64EncodedString(),
            width: cgImage.width, height: cgImage.height, scale: scale,
            originX: Int(bounds.origin.x), originY: Int(bounds.origin.y))
    }
}

// MARK: - input

let eventSource = CGEventSource(stateID: .combinedSessionState)

func mouseButton(_ name: String) throws -> (down: CGEventType, up: CGEventType, button: CGMouseButton)
{
    switch name {
    case "left": return (.leftMouseDown, .leftMouseUp, .left)
    case "right": return (.rightMouseDown, .rightMouseUp, .right)
    case "middle": return (.otherMouseDown, .otherMouseUp, .center)
    default: throw HelperError.badRequest("unknown button: \(name)")
    }
}

final class EventGate {
    private let lock = NSLock()
    private let killed: Flag
    private let poster: (CGEvent) -> Void
    struct Destination {
        let window: WindowIdentity.Key
        let hit: AXUIElement?
    }

    enum Input {
        case pointer(CGEvent, CGEventType, CGPoint, CGMouseButton)
        case key(CGEvent, CGKeyCode, CGEventFlags, Bool)
        case keyPair(CGEvent, CGEvent, CGKeyCode, CGEventFlags)
        case press(CGPoint)
        case element(CGPoint, WindowIdentity.Key, verify: (AXUIElement) -> Bool, write: () throws -> Void)

        var point: CGPoint? {
            switch self {
            case let .pointer(_, _, point, _), let .press(point), let .element(point, _, _, _): return point
            default: return nil
            }
        }
    }

    private let validation: (CGPoint?) throws -> Destination?
    private let browserPressValidation: ((CGPoint) throws -> Destination?)?
    private let addressedPoster: (CGEvent, WindowIdentity.Key) -> Void
    private let press: (AXUIElement) throws -> Void
    private var addressedReleases: [CGMouseButton: (CGEvent, WindowIdentity.Key)] = [:]

    private func postAddressedMouse(_ event: CGEvent, at point: CGPoint, to target: WindowIdentity.Key) {
        event.location = point
        event.setIntegerValueField(.mouseEventWindowUnderMousePointer, value: Int64(target.id))
        event.setIntegerValueField(.mouseEventWindowUnderMousePointerThatCanHandleThisEvent, value: Int64(target.id))
        addressedPoster(event, target)
    }

    // Release only to the original owner, even when focus, the AX hit, or the kill flag changed.
    private func releaseAddressedButtons() {
        for (event, target) in addressedReleases.values {
            postAddressedMouse(event, at: event.location, to: target)
        }
        addressedReleases.removeAll()
    }

    private var held: Set<CGMouseButton> = []
    private var heldKeys: [CGKeyCode: CGEventFlags] = [:]
    private var cursor = CGPoint.zero

    init(killed: Flag, validation: @escaping (CGPoint?) throws -> Destination? = { _ in nil },
         browserPressValidation: ((CGPoint) throws -> Destination?)? = nil,
         addressedPoster: @escaping (CGEvent, WindowIdentity.Key) -> Void = { $0.postToPid($1.pid) },
         press: @escaping (AXUIElement) throws -> Void = { hit in
             let status = AXUIElementPerformAction(hit, kAXPressAction as CFString)
             guard status == .success else {
                 throw HelperError.actionRefused("browser hit did not accept AXPress (AX error \(status.rawValue))")
             }
         }, poster: @escaping (CGEvent) -> Void) {
        self.killed = killed
        self.validation = validation
        self.browserPressValidation = browserPressValidation
        self.addressedPoster = addressedPoster
        self.press = press
        self.poster = poster
    }

    func deliver(_ input: Input) throws {
        lock.lock()
        defer { lock.unlock() }
        do {
            try checkKilled(killed)
            let target: Destination?
            if case let .press(point) = input, let browserPressValidation {
                target = try browserPressValidation(point)
            } else {
                target = try validation(input.point)
            }
            try checkKilled(killed)
            if let target {
                try confined(input, to: target)
                do {
                    try checkKilled(killed)
                    if case .element = input, try validation(nil)?.window != target.window {
                        throw HelperError.notPermitted("claimed window changed during AX action")
                    }
                    try checkKilled(killed)
                } catch let error as HelperError {
                    if case .element = input { throw PostAXGuardError(cause: error) }
                    throw error
                }
            } else {
                try global(input)
            }
        } catch {
            releaseAddressedButtons()
            throw error
        }
    }

    private func confined(_ input: Input, to target: Destination) throws {
        switch input {
        case .press:
            guard let hit = target.hit else { throw HelperError.actionRefused("browser click has no claimed hit") }
            try guardInput()
            try checkKilled(killed)
            try press(hit)
        case let .element(_, claim, verify, write):
            guard target.window == claim else { throw HelperError.staleElement }
            guard let hit = target.hit, verify(hit) else {
                throw HelperError.actionRefused("AX element is outside the claimed hit; observe again")
            }
            try checkKilled(killed)
            try guardInput()
            try write()
        case let .keyPair(down, up, _, _):
            addressedPoster(down, target.window)
            defer { addressedPoster(up, target.window) }
            try checkKilled(killed)
            guard try validation(nil)?.window == target.window else {
                throw HelperError.notPermitted("key pair target changed")
            }
        case .key:
            throw HelperError.actionRefused("held keys are disabled in confined mode")
        case let .pointer(event, type, point, button):
            if let (_, owner) = addressedReleases[button], owner != target.window {
                throw HelperError.notPermitted("pointer gesture target changed")
            }
            switch type {
            case .leftMouseDown, .rightMouseDown, .otherMouseDown:
                let up: CGEventType = type == .leftMouseDown ? .leftMouseUp :
                    type == .rightMouseDown ? .rightMouseUp : .otherMouseUp
                guard addressedReleases[button] == nil, let release = event.copy() else {
                    throw HelperError.notPermitted("could not reserve an addressed mouse release")
                }
                release.type = up
                release.location = point
                addressedReleases[button] = (release, target.window)
            case .leftMouseUp, .rightMouseUp, .otherMouseUp:
                guard addressedReleases.removeValue(forKey: button) != nil else { return }
            case .leftMouseDragged, .rightMouseDragged, .otherMouseDragged:
                addressedReleases[button]?.0.location = point
            default: break
            }
            postAddressedMouse(event, at: point, to: target.window)
        }
    }

    private func global(_ input: Input) throws {
        switch input {
        case .press, .element:
            throw HelperError.actionRefused("confined AX input requires a claimed hit")
        case let .key(event, keycode, flags, down):
            poster(event)
            if down { heldKeys[keycode] = flags } else { heldKeys.removeValue(forKey: keycode) }
        case let .keyPair(down, up, keycode, flags):
            poster(down)
            heldKeys[keycode] = flags
            try checkKilled(killed)
            _ = try validation(nil)
            try checkKilled(killed)
            poster(up)
            heldKeys.removeValue(forKey: keycode)
        case let .pointer(event, type, point, button):
            globalPointer(event, type: type, point: point, button: button)
        }
    }

    private func globalPointer(_ event: CGEvent, type: CGEventType, point: CGPoint, button: CGMouseButton) {
        poster(event)
        if type == .mouseMoved || type == .leftMouseDown || type == .leftMouseDragged ||
            type == .leftMouseUp || type == .rightMouseDown || type == .rightMouseDragged ||
            type == .rightMouseUp || type == .otherMouseDown || type == .otherMouseDragged ||
            type == .otherMouseUp || type == .scrollWheel {
            cursor = point
        }
        if type == .leftMouseDown || type == .rightMouseDown || type == .otherMouseDown {
            held.insert(button)
        } else if type == .leftMouseUp || type == .rightMouseUp || type == .otherMouseUp {
            held.remove(button)
        }
    }

    func kill() {
        killed.set()
        lock.lock()
        defer { lock.unlock() }
        releaseAddressedButtons()
        for button in held {
            let type: CGEventType = button == .left ? .leftMouseUp :
                button == .right ? .rightMouseUp : .otherMouseUp
            if let event = CGEvent(mouseEventSource: eventSource, mouseType: type,
                                   mouseCursorPosition: cursor, mouseButton: button) {
                // cleanup is committed under the same lock, at the current cursor position.
                poster(event)
            }
        }
        held.removeAll()
        for (keycode, flags) in heldKeys {
            if let event = CGEvent(keyboardEventSource: eventSource, virtualKey: keycode, keyDown: false) {
                event.flags = flags
                poster(event)
            }
        }
        heldKeys.removeAll()
    }
}

var eventGate = EventGate(killed: killed, validation: { point in
    guard evalWindow.enabled else { return nil }
    let scope = try evalWindow.scope(point: point)
    return .init(window: scope.target, hit: scope.hit)
}, browserPressValidation: { point in
    guard evalWindow.isBrowserTrial else { return nil }
    let indicatorWindows = DispatchQueue.main.sync { indicator.activeWindowKeys }
    let scope = try evalWindow.scope(point: point, browserPressIgnoring: indicatorWindows)
    return .init(window: scope.target, hit: scope.hit)
}) { $0.post(tap: .cghidEventTap) }
var activeKill = killed
killed.observe { DispatchQueue.global().async { eventGate.kill() } }
func currentKill() -> Flag { activeKill }

func modifierFlags(_ raw: Any?) -> CGEventFlags {
    guard let names = raw as? [String] else { return [] }
    var flags: CGEventFlags = []
    for name in names {
        switch name.lowercased() {
        case "cmd", "command", "meta", "super": flags.insert(.maskCommand)
        case "shift": flags.insert(.maskShift)
        case "ctrl", "control": flags.insert(.maskControl)
        case "opt", "option", "alt": flags.insert(.maskAlternate)
        case "fn", "function": flags.insert(.maskSecondaryFn)
        default: break
        }
    }
    return flags
}

func postMouse(_ type: CGEventType, _ point: CGPoint, _ button: CGMouseButton, clickState: Int = 1,
               flags: CGEventFlags = []) throws {
    guard let event = CGEvent(mouseEventSource: eventSource, mouseType: type,
                              mouseCursorPosition: point, mouseButton: button) else { return }
    if clickState > 1 || evalWindow.enabled { event.setIntegerValueField(.mouseEventClickState, value: Int64(clickState)) }
    event.flags = flags
    try eventGate.deliver(.pointer(event, type, point, button))
}

func moveMouse(_ point: CGPoint) throws {
    try postMouse(.mouseMoved, point, .left)
}

func checkKilled(_ source: Flag = killed) throws {
    if source.isSet { throw HelperError.killed }
}

func runInterruptibleSteps<Step>(
    _ steps: some Sequence<Step>, killSource: Flag, post: (Step) throws -> Void
) throws {
    for step in steps {
        try checkKilled(killSource)
        try post(step)
    }
}

func click(_ point: CGPoint, button name: String, count: Int, flags: CGEventFlags = []) throws {
    if evalWindow.isBrowserTrial {
        try eventGate.deliver(.press(point))
        return
    }
    let b = try mouseButton(name)
    let n = max(1, min(count, 3))
    try runInterruptibleSteps(1...n, killSource: currentKill()) { i in
        try postMouse(b.down, point, b.button, clickState: i, flags: flags)
        try postMouse(b.up, point, b.button, clickState: i, flags: flags)
    }
}

func drag(_ path: [CGPoint], killSource: Flag? = nil) throws {
    let killSource = killSource ?? currentKill()
    guard let start = path.first else { throw HelperError.badRequest("drag path is empty") }
    try checkKilled(killSource)
    try postMouse(.leftMouseDown, start, .left)
    var lastPostedPoint = start
    defer { try? postMouse(.leftMouseUp, lastPostedPoint, .left) }
    try runInterruptibleSteps(path.dropFirst(), killSource: killSource) { point in
        try postMouse(.leftMouseDragged, point, .left)
        lastPostedPoint = point
    }
    try checkKilled(killSource)
}

func makeScrollEvent(dx: Int, dy: Int) -> CGEvent? {
    CGEvent(
        scrollWheelEvent2Source: eventSource, units: .line, wheelCount: 2, wheel1: Int32(dy),
        wheel2: Int32(dx), wheel3: 0)
}

func scroll(at point: CGPoint, dx: Int, dy: Int, flags: CGEventFlags = []) throws {
    try moveMouse(point)
    guard let event = makeScrollEvent(dx: dx, dy: dy) else { return }
    event.flags = flags
    try eventGate.deliver(.pointer(event, .scrollWheel, point, .left))
}

func typeText(_ text: String, killSource: Flag? = nil) throws {
    try runInterruptibleSteps(Array(text), killSource: killSource ?? currentKill()) { ch in
        var utf16 = Array(String(ch).utf16)
        guard
            let down = CGEvent(keyboardEventSource: eventSource, virtualKey: 0, keyDown: true),
            let up = CGEvent(keyboardEventSource: eventSource, virtualKey: 0, keyDown: false)
        else { return }
        down.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: &utf16)
        up.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: &utf16)
        try eventGate.deliver(.keyPair(down, up, 0, down.flags))
    }
}

// name -> ANSI virtual keycode. covers letters, digits, and common named keys.
let keyCodes: [String: CGKeyCode] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11,
    "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "o": 31, "u": 32, "i": 34, "p": 35,
    "l": 37, "j": 38, "k": 40, "n": 45, "m": 46,
    "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "9": 25, "7": 26, "8": 28, "0": 29,
    "=": 24, "-": 27, "]": 30, "[": 33, "'": 39, ";": 41, "\\": 42, ",": 43, "/": 44, ".": 47,
    "`": 50,
    "return": 36, "enter": 36, "tab": 48, "space": 49, "delete": 51, "backspace": 51,
    "escape": 53, "esc": 53, "forwarddelete": 117, "fdelete": 117,
    "left": 123, "right": 124, "down": 125, "up": 126,
    "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
    "f9": 101, "f10": 109, "f11": 103, "f12": 111,
]

func keyCombo(_ combo: String, repeatCount: Int = 1, hold: Bool = false, release: Bool = false) throws {
    try checkKilled(currentKill())
    let parts = combo.lowercased().split(separator: "+").map(String.init)
    guard !parts.isEmpty else { throw HelperError.badRequest("empty key combo") }
    var flags: CGEventFlags = []
    var keycode: CGKeyCode?
    for part in parts {
        switch part {
        case "cmd", "command", "meta", "super": flags.insert(.maskCommand)
        case "shift": flags.insert(.maskShift)
        case "ctrl", "control": flags.insert(.maskControl)
        case "opt", "option", "alt": flags.insert(.maskAlternate)
        case "fn", "function": flags.insert(.maskSecondaryFn)
        default:
            guard let code = keyCodes[part] else {
                throw HelperError.badRequest("unknown key: \(part)")
            }
            keycode = code
        }
    }
    guard let code = keycode else { throw HelperError.badRequest("no key in combo: \(combo)") }
    guard
        let down = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: true),
        let up = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: false)
    else { throw HelperError.internalError("could not create key event") }
    down.flags = flags
    up.flags = flags
    let count = max(1, min(repeatCount, 100))
    if hold || release {
        try eventGate.deliver(.key(hold ? down : up, code, flags, hold))
    } else {
        for _ in 0..<count { try eventGate.deliver(.keyPair(down, up, code, flags)) }
    }
}

// MARK: - request handling

func intArg(_ req: [String: Any], _ key: String) throws -> Int {
    if let n = req[key] as? Int { return n }
    if let n = req[key] as? Double { return Int(n) }
    throw HelperError.badRequest("missing or invalid int arg: \(key)")
}

func pointArg(_ req: [String: Any]) throws -> CGPoint {
    if req["x"] == nil && req["y"] == nil {
        return CGEvent(source: nil)?.location ?? .zero
    }
    return CGPoint(x: Double(try intArg(req, "x")), y: Double(try intArg(req, "y")))
}

var selfTestMode = false
let evalWindow = EvalWindow()

func guardSafety() throws {
    if screenIsLocked() { throw HelperError.locked }
    if secureInputEnabled() || securityPromptFrontmost() { throw HelperError.secureInput }
}

func guardInput() throws {
    if selfTestMode { return }
    try guardSafety()
    if !AXIsProcessTrusted() { throw HelperError.notPermitted("Accessibility permission is required") }
}

func guardCoordinateInput() throws {
    try guardInput()
    invalidateAXGeneration()
}

func handle(_ op: String, _ req: [String: Any]) throws -> [String: Any] {
    if evalWindow.enabled { try evalWindow.allow(op, req) }
    switch op {
    case "confine_prepare", "confine_launch", "confine_claim", "confine_close", "confine_verify":
        invalidateAXGeneration()
        return try evalWindow.run(op, req)
    case "hello":
        // A stalled install must not advertise a shortcut or hold the request indefinitely.
        let installed = killSwitchInstall.wait(timeout: .now() + .seconds(2)) == .success
            && killSwitchInstalled.isSet
        return [
            "version": helperVersion,
            "screen_recording": CGPreflightScreenCaptureAccess(),
            "accessibility": AXIsProcessTrusted(),
            "kill_switch": installed,
        ]
    case "state":
        if evalWindow.enabled { try evalWindow.checkClaim() }
        return [
            "locked": screenIsLocked(),
            "secure_input": secureInputEnabled() || securityPromptFrontmost(),
            "frontmost_bundle_id": frontmostBundleID(),
        ]
    case "cursor_position":
        let loc = CGEvent(source: nil)?.location ?? .zero
        // Use the same nearest-integer rule as all integer input coordinates.
        return ["x": Int(loc.x.rounded()), "y": Int(loc.y.rounded())]
    case "screenshot":
        try guardSafety()
        if !CGPreflightScreenCaptureAccess() {
            throw HelperError.notPermitted(
                "Screen Recording permission is required; turn it on in System Settings > " +
                "Privacy & Security, then retry. macOS can take up to a minute to apply it")
        }
        let display = (req["display"] as? Int) ?? 0
        let cap = try captureDisplay(display)
        return [
            "png_b64": cap.pngBase64, "width": cap.width, "height": cap.height,
            "scale": cap.scale, "origin_x": cap.originX, "origin_y": cap.originY,
        ]
    case "fingerprint", "settle":
        return try visualOperation(op, req)
    case "ax_snapshot":
        return try accessibilitySnapshot(req)
    case "ax_action":
        return try accessibilityAction(req)
    case "ax_read":
        return try accessibilityRead(req)
    case "move":
        try guardCoordinateInput()
        try moveMouse(try pointArg(req))
        return [:]
    case "click":
        try guardCoordinateInput()
        let button = (req["button"] as? String) ?? "left"
        let count = (req["count"] as? Int) ?? 1
        try click(try pointArg(req), button: button, count: count, flags: modifierFlags(req["modifiers"]))
        return [:]
    case "mouse_down":
        try guardCoordinateInput()
        let b = try mouseButton((req["button"] as? String) ?? "left")
        try postMouse(b.down, try pointArg(req), b.button)
        return [:]
    case "mouse_up":
        try guardCoordinateInput()
        let b = try mouseButton((req["button"] as? String) ?? "left")
        try postMouse(b.up, try pointArg(req), b.button)
        return [:]
    case "drag":
        try guardCoordinateInput()
        guard let raw = req["path"] as? [[Any]] else {
            throw HelperError.badRequest("drag needs path:[[x,y],...]")
        }
        let path = try raw.map { pair -> CGPoint in
            guard pair.count == 2 else { throw HelperError.badRequest("drag point needs [x,y]") }
            func num(_ v: Any) throws -> Double {
                if let i = v as? Int { return Double(i) }
                if let d = v as? Double { return d }
                throw HelperError.badRequest("drag coord not a number")
            }
            return CGPoint(x: try num(pair[0]), y: try num(pair[1]))
        }
        if evalWindow.enabled {
            let content = try evalWindow.scope().content
            guard path.allSatisfy({ content.contains($0) }) else {
                throw HelperError.notPermitted("drag path leaves claimed window content")
            }
        }
        try drag(path)
        return [:]
    case "type":
        try guardCoordinateInput()
        guard let text = req["text"] as? String else {
            throw HelperError.badRequest("type needs text")
        }
        try typeText(text)
        return [:]
    case "key":
        try guardCoordinateInput()
        guard let combo = req["combo"] as? String else {
            throw HelperError.badRequest("key needs combo")
        }
        let repeatCount = (req["repeat"] as? Int) ?? 1
        let hold = (req["hold"] as? Bool) ?? false
        let release = (req["release"] as? Bool) ?? false
        if hold && release { throw HelperError.badRequest("hold and release are exclusive") }
        try keyCombo(combo, repeatCount: repeatCount, hold: hold, release: release)
        return [:]
    case "scroll":
        try guardCoordinateInput()
        try scroll(at: try pointArg(req), dx: try intArg(req, "dx"), dy: try intArg(req, "dy"), flags: modifierFlags(req["modifiers"]))
        return [:]
    default:
        throw HelperError.badRequest("unknown op: \(op)")
    }
}

// MARK: - indicator and application lifecycle

final class Indicator {
    private var windows: [NSWindow] = []
    private let statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)

    init() {
        let menu = NSMenu()
        menu.addItem(withTitle: "Zeta controls the desktop", action: nil, keyEquivalent: "")
        menu.addItem(withTitle: "kill: ctrl+opt+cmd+esc", action: nil, keyEquivalent: "")
        statusItem.menu = menu
        statusItem.button?.title = "Zeta controls the desktop"
        killed.observe { [weak self] in
            DispatchQueue.main.async { self?.showKilled() }
        }
    }

    var activeWindowKeys: Set<WindowIdentity.Key> {
        Set(windows.compactMap { window in
            guard window.ignoresMouseEvents, let id = CGWindowID(exactly: window.windowNumber), id != 0 else { return nil }
            return .init(pid: getpid(), id: id)
        })
    }

    func showActive() {
        guard !killed.isSet else { return }
        windows = NSScreen.screens.map { screen in
            let window = NSWindow(contentRect: screen.frame, styleMask: .borderless, backing: .buffered, defer: false)
            window.backgroundColor = .clear
            window.isOpaque = false
            window.ignoresMouseEvents = true
            window.level = .screenSaver
            window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
            let view = NSView(frame: window.contentView?.bounds ?? screen.frame)
            view.wantsLayer = true
            view.layer?.borderColor = NSColor.systemRed.cgColor
            view.layer?.borderWidth = 4
            view.autoresizingMask = [.width, .height]
            window.contentView = view
            window.orderFrontRegardless()
            return window
        }
    }

    func hide() {
        windows.forEach { $0.orderOut(nil) }
        windows.removeAll()
    }

    private func showKilled() {
        hide()
        statusItem.button?.title = "Zeta desktop control killed"
        statusItem.menu?.items.forEach { $0.isEnabled = false }
    }
}

// MARK: - stdio loop

let stdout = FileHandle.standardOutput
let responseLock = NSLock()
let actionQueue = DispatchQueue(label: "zeta-computer-helper.actions")

func shutdown(eventGate: EventGate, kill: Flag, queue: DispatchQueue) {
    // Stop new posts, drain accepted work, then release again. EventGate.kill is idempotent.
    kill.set()
    queue.sync {}
    eventGate.kill()
}

func writeResponse(_ dict: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: dict) else { return }
    responseLock.lock()
    stdout.write(data)
    stdout.write(Data([0x0a]))
    responseLock.unlock()
}

struct PostAXGuardError: Error {
    let cause: HelperError
}

func errorResponse(_ id: Int, _ error: Error) -> [String: Any] {
    let postAXGuard = error as? PostAXGuardError
    let he = postAXGuard?.cause ?? (error as? HelperError) ?? .internalError("\(error)")
    var detail: [String: Any] = ["code": he.code, "message": he.message]
    if postAXGuard != nil { detail["completed"] = true }
    return ["id": id, "ok": false, "error": detail]
}

func runRequest(
    id: Int, op: String, request: [String: Any], indicator: Indicator,
    beforeCommit: (() -> Void)? = nil, sink: @escaping ([String: Any]) -> Void
) {
    if ["confine_close", "confine_verify"].contains(op) && evalWindow.enabled {
        do {
            var reply = try evalWindow.run(op, request)
            reply["id"] = id
            reply["ok"] = true
            sink(reply)
        } catch { sink(errorResponse(id, error)) }
        return
    }
    if currentKill().isSet {
        sink(errorResponse(id, HelperError.killed))
        return
    }
    if !selfTestMode { DispatchQueue.main.sync { indicator.showActive() } }
    do {
        var payload = try handle(op, request)
        payload["id"] = id
        payload["ok"] = true
        beforeCommit?()
        if currentKill().claimIfLive() {
            sink(payload)
        } else if op == "ax_action" {
            if request["action"] as? String == "edit_text" {
                sink(errorResponse(id, HelperError.outcomeUnverified))
            } else {
                sink(errorResponse(id, PostAXGuardError(cause: .killed)))
            }
        } else {
            sink(errorResponse(id, HelperError.killed))
        }
    } catch {
        sink(errorResponse(id, error))
    }
    if !selfTestMode { DispatchQueue.main.sync { if !killed.isSet { indicator.hide() } } }
}

func selfTestKill() {
    selfTestMode = true
    let cases: [(String, String, Int)] = [
        ("drag", "drag", 2), ("type", "type", 1), ("mouse_down", "mouse_down", 1),
        ("kill_after_last_step", "type", 2), ("kill_before_commit", "type", 2),
        ("kill_after_commit", "type", 2),
    ]
    func triggerKill() {
        let event = CGEvent(keyboardEventSource: nil, virtualKey: 53, keyDown: true)!
        event.flags = [.maskControl, .maskAlternate, .maskCommand]
        _ = killCallback(proxy: OpaquePointer(bitPattern: 1)!, type: .keyDown, event: event, userInfo: nil)
    }
    for (name, op, blockAfter) in cases {
        let flag = Flag()
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let cleanup = DispatchSemaphore(value: 0)
        var events: [String] = []
        var posts = 0
        let gate = EventGate(killed: flag) { event in
            posts += 1
            if event.type == .leftMouseDown { events.append("mouse_down") }
            else if event.type == .leftMouseDragged { events.append("drag_\(posts - 1)") }
            else if event.type == .leftMouseUp { events.append("mouse_up") }
            else if event.type == .keyDown { events.append("key_down") }
            else if event.type == .keyUp { events.append("key_up") }
            if posts == blockAfter { entered.signal(); release.wait() }
        }
        eventGate = gate
        activeKill = flag
        flag.observe { DispatchQueue.global().async { gate.kill(); cleanup.signal() } }
        let replies = DispatchSemaphore(value: 0)
        var reply = ""
        actionQueue.async {
            let req: [String: Any] = op == "drag"
                ? ["path": [[1, 1], [2, 2], [3, 3]]]
                : op == "mouse_down" ? ["x": 4, "y": 5, "button": "left"]
                : ["text": "ab"]
            runRequest(
                id: 1, op: op, request: req, indicator: indicator,
                beforeCommit: name == "kill_before_commit" ? triggerKill : nil
            ) { response in
                reply = (response["ok"] as? Bool == true) ? "ok" :
                    ((response["error"] as? [String: Any])?["code"] as? String ?? "internal")
                replies.signal()
            }
        }
        entered.wait()
        if name == "kill_after_commit" {
            release.signal(); replies.wait(); triggerKill(); actionQueue.sync {}
        } else if name == "kill_before_commit" {
            release.signal(); actionQueue.sync {}
        } else {
            triggerKill()
            release.signal(); actionQueue.sync {}
        }
        var later = ""
        runRequest(id: 2, op: "type", request: ["text": "z"], indicator: indicator) { response in
            later = (response["ok"] as? Bool == true) ? "ok" :
                ((response["error"] as? [String: Any])?["code"] as? String ?? "internal")
        }
        if name != "kill_after_commit" { replies.wait() }
        cleanup.wait()
        print((try? JSONSerialization.data(withJSONObject: [
            "name": name, "events": events, "reply": reply, "later_reply": later,
        ])).flatMap { String(data: $0, encoding: .utf8) } ?? "{}")
    }
}

func selfTestScroll() {
    func values(dx: Int, dy: Int) -> (axis1: Int64, axis2: Int64) {
        guard let event = makeScrollEvent(dx: dx, dy: dy) else {
            preconditionFailure("scroll event construction failed")
        }
        return (
            event.getIntegerValueField(.scrollWheelEventDeltaAxis1),
            event.getIntegerValueField(.scrollWheelEventDeltaAxis2))
    }

    let up = values(dx: 0, dy: 3)
    precondition(up.axis1 == 3 && up.axis2 == 0, "up scroll axis mapping is wrong")
    let down = values(dx: 0, dy: -2)
    precondition(down.axis1 == -2 && down.axis2 == 0, "down scroll axis mapping is wrong")
    let horizontal = values(dx: 4, dy: 0)
    precondition(horizontal.axis1 == 0 && horizontal.axis2 == 4, "horizontal scroll axis mapping is wrong")
    print("scroll self-test ok")
}

func selfTestLifecycle() {
    selfTestMode = true
    let captureDone = DispatchSemaphore(value: 0)
    var captureResult = ""
    var safetyCalls = 0
    Task {
        do {
            _ = try await captureWithSafety({
                safetyCalls += 1
                if safetyCalls == 2 { throw HelperError.secureInput }
            }) { "png-bytes" }
            captureResult = "returned"
        } catch {
            captureResult = "refused"
        }
        captureDone.signal()
    }
    captureDone.wait()

    let flag = Flag()
    let queue = DispatchQueue(label: "zeta-computer-helper.selftest-shutdown")
    var events: [String] = []
    let gate = EventGate(killed: flag) { event in
        if event.type == .leftMouseDown { events.append("mouse_down") }
        if event.type == .leftMouseUp { events.append("mouse_up") }
        if event.type == .keyDown { events.append("key_down") }
        if event.type == .keyUp { events.append("key_up") }
    }
    let down = CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown,
                       mouseCursorPosition: .zero, mouseButton: .left)!
    let key = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: true)!
    try? gate.deliver(.pointer(down, .leftMouseDown, .zero, .left))
    try? gate.deliver(.key(key, 0, [], true))
    queue.async {
        try? gate.deliver(.pointer(down, .leftMouseDown, .zero, .left))
    }
    shutdown(eventGate: gate, kill: flag, queue: queue)
    print((try? JSONSerialization.data(withJSONObject: [
        "capture": captureResult, "safety_calls": safetyCalls, "events": events,
    ])).flatMap { String(data: $0, encoding: .utf8) } ?? "{}")
}

func selfTestConfinement() throws {
    selfTestMode = true
    let text = "unlisted café"
    var refusedText: [String] = []
    for (op, request) in [("type", ["text": text]), ("ax_action", ["action": "set_value", "text": text])] {
        do { try evalWindow.allow(op, request) }
        catch HelperError.actionRefused(let reason) { refusedText.append("\(request["action"] ?? op): \(reason)") }
    }
    guard refusedText.isEmpty else {
        throw HelperError.internalError("confinement refused unlisted UTF-8: \(refusedText.joined(separator: "; "))")
    }
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: folder) }
    let doc = folder.appendingPathComponent("fixture space.txt")
    try Data().write(to: doc)
    let aliasPath = "/var" + doc.path.components(separatedBy: "/var").last!
    guard canonicalDocumentPath(aliasPath) == canonicalDocumentPath(doc.absoluteString),
          canonicalDocumentPath(aliasPath)?.hasSuffix("/fixture space.txt") == true,
          canonicalDocumentPath("https://example.test/doc.txt") == nil else {
        throw HelperError.internalError("fixture path canonicalization failed")
    }
    func row(_ pid: pid_t, _ id: CGWindowID, _ title: String? = nil, x: CGFloat = 0, onscreen: Bool = true,
             height: CGFloat = 200, layer: Int = 0) throws -> WindowIdentity {
        var fields: [String: Any] = [
            kCGWindowOwnerPID as String: pid, kCGWindowNumber as String: id, kCGWindowLayer as String: layer,
            kCGWindowBounds as String: CGRect(x: x, y: 0, width: 200, height: height).dictionaryRepresentation,
            kCGWindowIsOnscreen as String: onscreen,
        ]
        fields[kCGWindowName as String] = title
        guard let window = WindowIdentity(fields) else {
            throw HelperError.internalError("could not parse synthetic window metadata")
        }
        return window
    }
    let claimed = try row(1, 2, "fixture")
    let otherApp = try row(2, 3)
    let otherWindow = try row(1, 4)
    let cases: [(String, [WindowIdentity], WindowIdentity.Key?, Bool, Bool)] = [
        ("claimed", [claimed], claimed.key, true, true),
        ("title changed", [try row(1, 2, "next page")], claimed.key, true, true),
        ("untitled", [try row(1, 2)], claimed.key, true, true),
        ("bounds changed", [try row(1, 2, x: 5)], claimed.key, false, true),
        ("gone", [], nil, false, false),
        ("foreign hit", [otherApp, claimed], otherApp.key, true, false),
        ("same-pid second window", [otherWindow, claimed], otherWindow.key, false, false),
        ("overlay not returned by AX", [otherApp, claimed], claimed.key, true, true),
        ("new id at fixture location", [otherWindow, try row(1, 6)], nil, false, false),
        ("never fall back to pre-existing window", [otherWindow], nil, false, false),
    ]
    let snapshot = WindowIdentity.snapshot([claimed], pids: [1])
    for (name, windows, hit, same, actionable) in cases {
        let unchanged = WindowIdentity.snapshot(windows, pids: [1]) == snapshot
        let canAct = WindowIdentity.isHit(claimed.key, pid: hit?.pid ?? 0, window: hit)
        guard unchanged == same, canAct == actionable else {
            throw HelperError.internalError("window identity table failed: \(name)")
        }
    }
    let start = Date(timeIntervalSince1970: 100)
    let owner = WindowIdentity.Ownership(pid: 1, started: start, windows: [claimed.key])
    let offscreen = try row(1, 5, onscreen: false)
    let menuSurface = try row(1, 6, height: 30)
    let ownershipCases: [(String, [WindowIdentity], [WindowIdentity.Key?], Date, Set<WindowIdentity.Key>, WindowIdentity.Ownership.TextEditCleanup)] = [
        ("fixture only", [claimed], [claimed.key], start, [], .closeFixture),
        ("only internal surfaces after close", [offscreen, menuSurface], [], start, [], .quitGracefully),
        ("fixture and unclaimed onscreen window", [claimed, otherWindow], [claimed.key, otherWindow.key], start, [otherWindow.key], .closeFixture),
        ("minimized or other-Space window after close", [offscreen], [offscreen.key], start, [], .leaveRunning),
        ("unmapped AX window after close", [], [nil], start, [], .leaveRunning),
        ("reused pid and window number", [claimed], [claimed.key], start.addingTimeInterval(1), [claimed.key], .leaveRunning),
    ]
    for (name, windows, topLevelWindows, birth, wanted, cleanup) in ownershipCases {
        let excluded = owner.windows.filter { owner.owns($0, currentStart: birth) }
        let snapshot = WindowIdentity.snapshot(windows, pids: [1], excluding: excluded)
        guard Set(snapshot.keys) == wanted, owner.textEditCleanup(topLevelWindows, currentStart: birth) == cleanup else {
            throw HelperError.internalError("ownership table failed: \(name)")
        }
    }
    let userWindow = try row(4, 7, "user title")
    let pre = WindowIdentity.snapshot([userWindow], pids: [4])
    let added = try row(4, 8, "another user title")
    let moved = try row(4, 7, x: 5)
    let changes = WindowIdentity.changes(from: pre, to: [moved.key: moved, added.key: added], bundle: "fixture.bundle")
    let removed = WindowIdentity.changes(from: pre, to: [:], bundle: "fixture.bundle")
    guard changes.compactMap({ $0["change"] as? String }) == ["bounds-changed", "added"],
          removed.first?["change"] as? String == "removed",
          (changes + removed).allSatisfy({
              Set($0.keys) == ["bundle_id", "pid", "window_number", "layer", "change"] &&
                  $0["bundle_id"] as? String == "fixture.bundle" && $0["pid"] as? pid_t == 4
          }) else { throw HelperError.internalError("window diff attribution failed") }
    var frontmost = "com.apple.TextEdit"
    var posts = 0
    let gate = EventGate(killed: Flag(), validation: { _ in
        if isSecurityPrompt(frontmost, confined: true) { throw HelperError.secureInput }
        return nil
    }) { _ in
        posts += 1
        frontmost = "com.apple.CoreServicesUIAgent"
    }
    let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: true)!
    do {
        try gate.deliver(.keyPair(event, event, 0, []))
        throw HelperError.internalError("system dialog did not stop the second event")
    } catch HelperError.secureInput {
        guard posts == 1 else { throw HelperError.internalError("posted input under system dialog") }
    }
    let point = CGPoint(x: 132, y: 417)
    let hit = AXUIElementCreateApplication(claimed.key.pid)
    for row in ["success", "outside", "claim lost", "kill during", "claim lost during"] {
        let flag = Flag()
        var validations = 0
        var writes = 0
        let gate = EventGate(killed: flag, validation: { candidate in
            validations += 1
            if row == "claim lost" || (row == "claim lost during" && candidate == nil) { return nil }
            return .init(window: claimed.key, hit: candidate == point ? hit : nil)
        }) { _ in writes += 100 }
        let input = EventGate.Input.element(point, claimed.key, verify: { element in
            row != "outside" && CFEqual(element, hit)
        }, write: {
            writes += 1
            if row == "kill during" { flag.set() }
        })
        let outcome: String
        do { try gate.deliver(input); outcome = "success" }
        catch let error as PostAXGuardError { outcome = error.cause.code }
        catch HelperError.actionRefused { outcome = "refused" }
        let expected = switch row {
        case "success": ("success", 2, 1)
        case "kill during": ("killed", 1, 1)
        case "claim lost during": ("not_permitted", 2, 1)
        default: ("refused", 1, 0)
        }
        guard (outcome, validations, writes) == expected else {
            throw HelperError.internalError("confined semantic delivery failed: \(row), \(outcome), \(validations), \(writes)")
        }
    }
    let popup = try row(1, 8, layer: 101)
    let foreignPopup = try row(2, 8, layer: 101)
    let popupPoint = CGPoint(x: 120, y: 100)
    let baseline: Set<WindowIdentity.Key> = [claimed.key]
    let popupCases: [(String, Set<WindowIdentity.Key>?, pid_t, [WindowIdentity], String, Int)] = [
        ("new CfT item", baseline, 1, [popup], "success", 1),
        ("own click-through indicator above popup", baseline, 1, [try row(3, 10, layer: 1000), popup], "success", 1),
        ("unlisted helper window above popup", baseline, 1, [try row(3, 11, layer: 1000), popup], "not_permitted", 0),
        ("other AX pid", baseline, 2, [popup], "not_permitted", 0),
        ("other window pid", baseline, 1, [foreignPopup], "not_permitted", 0),
        ("present at claim", baseline.union([popup.key]), 1, [popup], "not_permitted", 0),
        ("TextEdit", nil, 1, [popup], "not_permitted", 0),
        ("secondary top-level window", baseline, 1, [otherWindow], "not_permitted", 0),
        ("closed", baseline, 1, [], "not_permitted", 0),
        ("obscured", baseline, 1, [otherApp, popup], "not_permitted", 0),
        ("ambiguous", baseline, 1, [popup, try row(1, 9, layer: 101)], "not_permitted", 0),
        ("scroll", baseline, 1, [popup], "not_permitted", 0),
        ("kill during validation", baseline, 1, [popup], "killed", 0),
        ("kill during press", baseline, 1, [popup], "killed", 1),
        ("AXPress failure", baseline, 1, [popup], "action_refused", 1),
    ]
    for (name, baseline, pid, windows, expected, count) in popupCases {
        let flag = Flag()
        var presses = 0
        var posts = 0
        let gate = EventGate(killed: flag, validation: { _ in
            throw HelperError.notPermitted("not the claimed window")
        }, browserPressValidation: { point in
            guard WindowIdentity.isBrowserPopup(claimed.key, baseline: baseline, pid: pid, role: kAXMenuItemRole,
                                                window: nil, point: point, onscreen: windows,
                                                indicatorWindows: [.init(pid: 3, id: 10)]) else {
                throw HelperError.notPermitted("not a browser popup")
            }
            if name == "kill during validation" { flag.set() }
            return .init(window: claimed.key, hit: hit)
        }, addressedPoster: { _, _ in posts += 1 }, press: { element in
            guard CFEqual(element, hit) else { throw HelperError.internalError("wrong popup AX hit") }
            presses += 1
            if name == "kill during press" { flag.set() }
            if name == "AXPress failure" { throw HelperError.actionRefused("injected popup press failure") }
        }) { _ in posts += 1 }
        let input: EventGate.Input = name == "scroll" ? .pointer(event, .scrollWheel, popupPoint, .left) : .press(popupPoint)
        let outcome: String
        do { try gate.deliver(input); outcome = "success" }
        catch let error as HelperError { outcome = error.code }
        guard outcome == expected, presses == count, posts == 0 else {
            throw HelperError.internalError("popup delivery table failed: \(name), \(outcome), presses=\(presses), posts=\(posts)")
        }
    }
    for route in ["pid", "AXPress"] {
        for stop in ["success", "before", "validation-kill", "delivery-kill", "refusal", "failure", "duplicate", "concurrent-kill", "shutdown"] {
            if route == "AXPress" && ["duplicate", "shutdown"].contains(stop) { continue }
            if route == "pid" && stop == "failure" { continue } // Quartz post has no failure return.
            let flag = Flag()
            let entered = DispatchSemaphore(value: 0)
            let release = DispatchSemaphore(value: 0)
            let killing = DispatchSemaphore(value: 0)
            let killedDone = DispatchSemaphore(value: 0)
            let requests = DispatchGroup()
            flag.observe { killing.signal() }
            func deliveryStep() {
                if stop == "delivery-kill" { flag.set() }
                if stop == "concurrent-kill" { entered.signal(); release.wait() }
            }
            var steps: [String] = []
            var routed: [CGEventType] = []
            let gate = EventGate(killed: flag, validation: { candidate in
                steps.append("validate")
                guard candidate == point, stop != "refusal" else { throw HelperError.secureInput }
                if stop == "validation-kill" { flag.set() }
                return .init(window: claimed.key, hit: hit)
            }, addressedPoster: { event, target in
                routed.append(event.type)
                if target != claimed.key || event.location != point ||
                    event.getIntegerValueField(.mouseEventWindowUnderMousePointer) != Int64(claimed.key.id) ||
                    event.getIntegerValueField(.mouseEventWindowUnderMousePointerThatCanHandleThisEvent) != Int64(claimed.key.id) {
                    steps.append("bad target")
                }
                if event.type == .leftMouseDown {
                    steps.append("deliver")
                    deliveryStep()
                }
            }, press: { element in
                steps.append(CFEqual(element, hit) ? "deliver" : "bad hit")
                deliveryStep()
                if stop == "failure" { throw HelperError.actionRefused("injected AX failure") }
            }) { _ in steps.append("HID") }
            let event = CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: point, mouseButton: .left)!
            let input: EventGate.Input = route == "pid" ? .pointer(event, .leftMouseDown, point, .left) : .press(point)
            if stop == "before" { gate.kill() }
            let accepted = DispatchSemaphore(value: 0)
            func attempt() -> String {
                do { try gate.deliver(input); return "success" }
                catch HelperError.killed { return "kill" }
                catch HelperError.secureInput { return "refusal" }
                catch HelperError.actionRefused { return "failure" }
                catch { return "unexpected \(error)" }
            }
            let result: String
            if stop == "concurrent-kill" {
                DispatchQueue.global().async(group: requests) { if attempt() == "kill" { accepted.signal() } }
                defer { release.signal() }
                guard entered.wait(timeout: .now() + 2) == .success else {
                    throw HelperError.internalError("delivery did not enter its locked step")
                }
                DispatchQueue.global().async(group: requests) { gate.kill(); killedDone.signal() }
                guard killing.wait(timeout: .now() + 2) == .success,
                      killedDone.wait(timeout: .now() + 0.05) == .timedOut else {
                    throw HelperError.internalError("kill returned during confined delivery")
                }
                DispatchQueue.global().async(group: requests) { if attempt() == "kill" { accepted.signal() } }
                release.signal()
                guard requests.wait(timeout: .now() + 2) == .success,
                      accepted.wait(timeout: .now()) == .success, accepted.wait(timeout: .now()) == .success else {
                    throw HelperError.internalError("concurrent delivery or kill did not stop both requests")
                }
                result = "kill"
            } else {
                result = attempt()
            }
            let expected = ["before", "validation-kill", "delivery-kill", "concurrent-kill"].contains(stop) ? "kill" :
                ["refusal", "failure"].contains(stop) ? stop : "success"
            var expectedSteps = stop == "before" ? [] : ["validate"]
            let started = !["before", "validation-kill", "refusal"].contains(stop)
            if started { expectedSteps.append("deliver") }
            if stop == "duplicate" {
                DispatchQueue.global().sync {
                    do { try gate.deliver(input); steps.append("duplicated") }
                    catch HelperError.notPermitted {} catch { steps.append("wrong refusal") }
                }
                expectedSteps.append("validate")
                guard routed == [.leftMouseDown, .leftMouseUp] else {
                    throw HelperError.internalError("duplicate did not release the original button")
                }
            }
            if stop == "shutdown" {
                shutdown(eventGate: gate, kill: flag, queue: DispatchQueue(label: "selftest.confinement"))
                guard routed == [.leftMouseDown, .leftMouseUp] else {
                    throw HelperError.internalError("shutdown did not release the original button")
                }
            }
            gate.kill()
            do { try gate.deliver(input); steps.append("after kill") }
            catch HelperError.killed {}
            let expectedEvents: [CGEventType] = route == "pid" && started ? [.leftMouseDown, .leftMouseUp] : []
            guard result == expected, steps == expectedSteps, routed == expectedEvents else {
                throw HelperError.internalError("confined delivery table failed: \(route)/\(stop), \(result), \(steps), \(routed)")
            }
        }
    }
    print("confinement self-test ok")
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let indicator = Indicator()
killed.observe { DispatchQueue.main.async { indicator.hide() } }
if CommandLine.arguments.contains("--selftest-kill") {
    selfTestKill()
    exit(0)
}
if CommandLine.arguments.contains("--selftest-lifecycle") {
    selfTestLifecycle()
    exit(0)
}
if CommandLine.arguments.contains("--selftest-scroll") {
    selfTestScroll()
    exit(0)
}
if CommandLine.arguments.contains("--selftest-ax-snapshot") {
    selfTestAXSnapshot()
    exit(0)
}
if CommandLine.arguments.contains("--selftest-visual-settle") {
    do { try selfTestVisualSettle(); exit(0) }
    catch { print(error); exit(1) }
}
if CommandLine.arguments.contains("--selftest-confinement") {
    do { try selfTestConfinement(); exit(0) }
    catch { print(error); exit(1) }
}
installKillSwitch()
let confinementStop: DispatchSourceSignal? = evalWindow.enabled ? DispatchSource.makeSignalSource(signal: SIGUSR1) : nil
if let confinementStop {
    signal(SIGUSR1, SIG_IGN)
    confinementStop.setEventHandler { killed.set() }
    confinementStop.resume()
}

Thread {
    while let line = readLine(strippingNewline: true) {
        if line.isEmpty { continue }
        guard let data = line.data(using: .utf8),
            let req = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else {
            writeResponse([
                "id": 0, "ok": false,
                "error": ["code": "bad_request", "message": "malformed request line"],
            ])
            continue
        }
        let id = (req["id"] as? Int) ?? 0
        guard let op = req["op"] as? String else {
            writeResponse(errorResponse(id, HelperError.badRequest("missing op")))
            continue
        }
        actionQueue.async {
            runRequest(id: id, op: op, request: req, indicator: indicator, sink: writeResponse)
        }
    }
    shutdown(eventGate: eventGate, kill: activeKill, queue: actionQueue)
    if evalWindow.enabled {
        actionQueue.sync { _ = try? evalWindow.cleanup() }
    }
    DispatchQueue.main.sync {
        indicator.hide()
        app.terminate(nil)
    }
}.start()

app.run()
