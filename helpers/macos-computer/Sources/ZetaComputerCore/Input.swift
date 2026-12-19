import Foundation

public enum MouseButton: String, Sendable { case left, right, middle }

public struct Modifiers: OptionSet, Hashable, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }
    public static let command = Modifiers(rawValue: 1)
    public static let shift = Modifiers(rawValue: 2)
    public static let control = Modifiers(rawValue: 4)
    public static let option = Modifiers(rawValue: 8)
    public static let function = Modifiers(rawValue: 16)

    /// xdotool and macOS names (the model uses xdotool syntax; `super` maps to command).
    static let names: [String: Modifiers] = [
        "cmd": .command, "command": .command, "super": .command, "meta": .command, "win": .command,
        "shift": .shift, "ctrl": .control, "control": .control,
        "alt": .option, "opt": .option, "option": .option, "fn": .function,
    ]

    public static func parse(_ names: [String]) throws -> Modifiers {
        try names.reduce(into: []) { result, name in
            guard let flag = Modifiers.names[name.lowercased()] else {
                throw HelperFailure(.badRequest, "unknown modifier: \(name)")
            }
            result.insert(flag)
        }
    }
}

/// One input event. Points are global display points; the platform also stamps them
/// window-local from `Route.windowOrigin`.
public enum InputEvent: Equatable, Sendable {
    case mouseMove(at: Point)
    case mouseDown(MouseButton, at: Point, clicks: Int, flags: Modifiers)
    case mouseUp(MouseButton, at: Point, clicks: Int, flags: Modifiers)
    case mouseDrag(MouseButton, at: Point, flags: Modifiers)
    case scroll(dx: Int, dy: Int, at: Point, flags: Modifiers)
    case keyDown(UInt16, flags: Modifiers)
    case keyUp(UInt16, flags: Modifiers)
    /// One unicode key press (down and up) for one character.
    case text(String)
}

/// Which event transport an app class takes (one transport per event, design §6).
public enum Transport: Equatable, Sendable {
    /// public `CGEvent.postToPid`
    case appKit
    /// `SLEventPostToPid`, keys with `SLSEventAuthenticationMessage`
    case skyLight

    /// Chromium bundle prefixes, ported from Peekaboo `WindowRoutedApplicationClassifier`
    /// (MIT, see THIRD_PARTY_NOTICES.md).
    static let chromiumPrefixes = [
        "com.google.chrome", "org.chromium.chromium", "com.microsoft.edgemac", "com.brave.browser",
        "com.vivaldi.vivaldi", "company.thebrowser.browser",
    ]
    /// Electron apps by bundle id. Peekaboo reads the bundle to find Electron; the helper
    /// reads no other app's files (data rule), so this is a static table.
    static let electronBundles: Set<String> = [
        "com.tinyspeck.slackmacgap", "com.hnc.discord", "com.spotify.client", "notion.id", "md.obsidian",
        "com.figma.desktop", "com.linear", "com.microsoft.teams2", "net.whatsapp.whatsapp",
    ]

    /// The transport for an app, from its bundle id alone (no binary inspection).
    public static func forApp(bundleID: String) -> Transport {
        let id = bundleID.lowercased()
        if chromiumPrefixes.contains(where: id.hasPrefix) || electronBundles.contains(id) { return .skyLight }
        return .appKit
    }
}

/// Where one event goes: the pinned process generation and window.
public struct Route: Equatable, Sendable {
    public let pid: Int32
    public let startTime: Double
    public let windowID: UInt32
    public let windowOrigin: Point
    public let transport: Transport
    public init(pid: Int32, startTime: Double, windowID: UInt32, windowOrigin: Point, transport: Transport) {
        self.pid = pid; self.startTime = startTime; self.windowID = windowID
        self.windowOrigin = windowOrigin; self.transport = transport
    }
}

public enum Keys {
    /// Name -> ANSI virtual key code. xdotool names first (`Delete` is forward delete,
    /// `BackSpace` is the macOS Delete key). Ported from the archived zeta helper.
    public static let codes: [String: UInt16] = [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11,
        "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "o": 31, "u": 32, "i": 34, "p": 35,
        "l": 37, "j": 38, "k": 40, "n": 45, "m": 46,
        "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "9": 25, "7": 26, "8": 28, "0": 29,
        "=": 24, "-": 27, "]": 30, "[": 33, "'": 39, ";": 41, "\\": 42, ",": 43, "/": 44, ".": 47, "`": 50,
        "return": 36, "enter": 36, "kp_enter": 76, "tab": 48, "space": 49, "backspace": 51,
        "delete": 117, "forwarddelete": 117, "escape": 53, "esc": 53,
        "left": 123, "right": 124, "down": 125, "up": 126,
        "home": 115, "end": 119, "pageup": 116, "page_up": 116, "prior": 116,
        "pagedown": 121, "page_down": 121, "next": 121,
        "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
        "f9": 101, "f10": 109, "f11": 103, "f12": 111,
        "minus": 27, "equal": 24, "comma": 43, "period": 47, "slash": 44, "semicolon": 41,
        "apostrophe": 39, "grave": 50, "backslash": 42, "bracketleft": 33, "bracketright": 30,
    ]

    public static let returnKey: UInt16 = 36
    public static let tabKey: UInt16 = 48

    public struct Combo: Equatable, Sendable {
        public let code: UInt16
        public let name: String
        public let flags: Modifiers
    }

    /// Parses `ctrl+shift+t`, `Return`, `super+c`.
    public static func parse(_ text: String) throws -> Combo {
        let parts = text.split(separator: "+", omittingEmptySubsequences: false).map { $0.lowercased() }
        guard let last = parts.last, !last.isEmpty else { throw HelperFailure(.badRequest, "empty key: \(text)") }
        let flags = try Modifiers.parse(Array(parts.dropLast()))
        guard let code = codes[last] else { throw HelperFailure(.badRequest, "unknown key: \(last)") }
        return Combo(code: code, name: last, flags: flags)
    }

    /// Combos the system handles before any app (app switcher, Spotlight, Spaces, force quit,
    /// screenshots, lock). Pid-routed events cannot do them, and they would act outside the
    /// target, so they fail with `needs_foreground`.
    public static func isSystemCombo(_ combo: Combo) -> Bool {
        let f = combo.flags
        switch combo.name {
        case "tab": return f.contains(.command)
        case "space": return f.contains(.command) || f.contains(.control)
        case "left", "right", "up", "down": return f.contains(.control) && !f.contains(.command)
        case "escape", "esc": return f.contains(.command) && f.contains(.option)
        case "q": return f.contains(.command) && f.contains(.control)
        case "3", "4", "5": return f.contains(.command) && f.contains(.shift)
        case "f3", "f4", "f11", "f12": return f.isEmpty || f == [.function]
        default: return false
        }
    }
}

/// One step of a `type` plan (design §6, M5).
public enum TypeSegment: Equatable {
    case text(String)
    case returnKey
    case tab
}

public enum TypePlan {
    /// Splits at `\r\n`, `\n`, `\r`, `\t`; each control char becomes a routed key.
    public static func segments(_ text: String) -> [TypeSegment] {
        var result: [TypeSegment] = []
        var current = ""
        func flush() { if !current.isEmpty { result.append(.text(current)); current = "" } }
        for character in text {
            switch character {
            case "\r\n", "\n", "\r": flush(); result.append(.returnKey)
            case "\t": flush(); result.append(.tab)
            default: current.append(character)
            }
        }
        flush()
        return result
    }
}

/// Held buttons and keys, each with the route that got its down event. Releases go only to
/// that original route (process generation and window), never to a new target.
public struct HeldLedger: Equatable {
    var buttons: [MouseButton: (route: Route, at: Point)] = [:]
    var keys: [UInt16: (route: Route, flags: Modifiers)] = [:]

    public init() {}

    public static func == (lhs: HeldLedger, rhs: HeldLedger) -> Bool {
        lhs.buttons.keys.sorted { $0.rawValue < $1.rawValue } == rhs.buttons.keys.sorted { $0.rawValue < $1.rawValue }
            && lhs.keys.keys.sorted() == rhs.keys.keys.sorted()
    }

    public var isEmpty: Bool { buttons.isEmpty && keys.isEmpty }

    public func isHeld(_ button: MouseButton) -> Bool { buttons[button] != nil }

    public mutating func record(_ event: InputEvent, route: Route) {
        switch event {
        case let .mouseDown(button, at, _, _): buttons[button] = (route, at)
        case let .mouseUp(button, _, _, _): buttons[button] = nil
        case let .mouseDrag(button, at, _): if let held = buttons[button] { buttons[button] = (held.route, at) }
        case let .keyDown(code, flags): keys[code] = (route, flags)
        case let .keyUp(code, _): keys[code] = nil
        default: break
        }
    }

    /// The release events, in a stable order, and an empty ledger.
    public mutating func drain() -> [(InputEvent, Route)] {
        var events: [(InputEvent, Route)] = []
        for (button, held) in buttons.sorted(by: { $0.key.rawValue < $1.key.rawValue }) {
            events.append((.mouseUp(button, at: held.at, clicks: 1, flags: []), held.route))
        }
        for (code, held) in keys.sorted(by: { $0.key < $1.key }) {
            events.append((.keyUp(code, flags: held.flags), held.route))
        }
        buttons = [:]
        keys = [:]
        return events
    }
}

/// The cancel flag of one op. `release_all`, `stop`, a closed socket, and the focus watch
/// set it from other threads; the op checks it between events and in its waits.
public final class CancelToken: @unchecked Sendable {
    private let condition = NSCondition()
    private var reason: HelperFailure?

    public init() {}

    public var cancellation: HelperFailure? {
        condition.lock(); defer { condition.unlock() }
        return reason
    }

    public func cancel(_ failure: HelperFailure) {
        condition.lock()
        if reason == nil { reason = failure }
        condition.broadcast()
        condition.unlock()
    }

    /// Waits up to `seconds`; returns the cancellation if it came first.
    public func wait(_ seconds: Double) -> HelperFailure? {
        let deadline = Date(timeIntervalSinceNow: seconds)
        condition.lock(); defer { condition.unlock() }
        while reason == nil, condition.wait(until: deadline) {}
        return reason
    }
}
