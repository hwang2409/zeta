import ApplicationServices
import Darwin
import Foundation
import ZetaComputerCore

/// Private SkyLight and CoreGraphics calls, resolved once with `dlsym`. A missing symbol
/// makes its route unavailable (`unsupported`); there is never a fallback to the HID tap.
///
/// Ported from Peekaboo `WindowRoutedPointerSPI` (window location, `SLEventPostToPid`) and
/// cua `input/skylight.rs` (authentication message, key-window records). MIT; see
/// THIRD_PARTY_NOTICES.md.
enum SPI {
    private typealias SetWindowLocation = @convention(c) (CGEvent, CGFloat, CGFloat) -> Void
    private typealias PostToPid = @convention(c) (pid_t, CGEvent) -> Void
    private typealias SetAuthMessage = @convention(c) (CGEvent, AnyObject) -> Void
    private typealias PostEventRecordTo = @convention(c) (UnsafeRawPointer, UnsafePointer<UInt8>) -> Int32
    private typealias GetProcessForPID = @convention(c) (pid_t, UnsafeMutableRawPointer) -> Int32
    private typealias AuthFactory = @convention(c) (AnyClass, Selector, UnsafeMutableRawPointer, Int32, UInt32) -> Unmanaged<AnyObject>?
    private typealias GetWindow = @convention(c) (AXUIElement, UnsafeMutablePointer<CGWindowID>) -> AXError

    private static let skyLight: UnsafeMutableRawPointer? =
        dlopen("/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight", RTLD_LAZY | RTLD_GLOBAL)

    private static func symbol<T>(_ name: String, _ type: T.Type) -> T? {
        _ = skyLight
        guard let pointer = dlsym(UnsafeMutableRawPointer(bitPattern: -2), name) else { return nil }
        return unsafeBitCast(pointer, to: type)
    }

    private static let setWindowLocationFunction = symbol("CGEventSetWindowLocation", SetWindowLocation.self)
    private static let postToPidFunction = symbol("SLEventPostToPid", PostToPid.self)
    private static let setAuthMessageFunction = symbol("SLEventSetAuthenticationMessage", SetAuthMessage.self)
    private static let postEventRecordFunction = symbol("SLPSPostEventRecordTo", PostEventRecordTo.self)
    private static let processForPIDFunction = symbol("GetProcessForPID", GetProcessForPID.self)
    private static let getWindowFunction = symbol("_AXUIElementGetWindow", GetWindow.self)
    private static let objcMsgSend = symbol("objc_msgSend", AuthFactory.self)

    static var available: Bool { setWindowLocationFunction != nil && postToPidFunction != nil }

    static func setWindowLocation(_ event: CGEvent, _ point: CGPoint) -> Bool {
        guard let setWindowLocationFunction else { return false }
        setWindowLocationFunction(event, point.x, point.y)
        return true
    }

    static func skyLightPost(_ event: CGEvent, pid: pid_t, authenticate: Bool) -> Bool {
        guard let postToPidFunction else { return false }
        if authenticate { attachAuthenticationMessage(event, pid: pid) }
        postToPidFunction(pid, event)
        return true
    }

    /// `+[SLSEventAuthenticationMessage messageWithEventRecord:pid:version:]` (macOS 15+),
    /// attached to key events for Chromium-class targets. Absent selector: posted without it.
    private static func attachAuthenticationMessage(_ event: CGEvent, pid: pid_t) {
        guard let cls = NSClassFromString("SLSEventAuthenticationMessage"), let factory = objcMsgSend,
              let setAuthMessageFunction else { return }
        let selector = NSSelectorFromString("messageWithEventRecord:pid:version:")
        guard class_respondsToSelector(object_getClass(cls), selector) else { return }
        // `__CGEvent` is {CFRuntimeBase, uint32_t, SLSEventRecord *}; probe like cua does.
        let base = Unmanaged.passUnretained(event).toOpaque()
        for offset in [24, 32, 16] {
            let record = base.load(fromByteOffset: offset, as: UnsafeMutableRawPointer?.self)
            guard let record else { continue }
            if let message = factory(cls, selector, record, pid, 0)?.takeUnretainedValue() {
                setAuthMessageFunction(event, message)
            }
            return
        }
    }

    /// `_AXUIElementGetWindow`: the CGWindowID of an AX window element.
    static func windowID(_ element: AXUIElement) -> CGWindowID? {
        guard let getWindowFunction else { return nil }
        var id: CGWindowID = 0
        return getWindowFunction(element, &id) == .success && id != 0 ? id : nil
    }

    /// cua `post_window_key_records`: move key status inside `pid` to `target` with
    /// records posted to that process only. No front-process call, no raise, no pointer.
    static func postKeyWindowRecords(pid: pid_t, current: CGWindowID?, target: CGWindowID) -> Bool {
        guard let postEventRecordFunction, let processForPIDFunction else { return false }
        var psn = [UInt8](repeating: 0, count: 8)
        guard psn.withUnsafeMutableBytes({ processForPIDFunction(pid, $0.baseAddress!) }) == 0 else { return false }
        func send(_ record: [UInt8]) -> Bool {
            psn.withUnsafeBytes { psnBytes in
                record.withUnsafeBufferPointer { postEventRecordFunction(psnBytes.baseAddress!, $0.baseAddress!) == 0 }
            }
        }
        var ok = true
        if let current, current != target {
            var defocus = focusRecord(current)
            defocus[0x8A] = 0x02
            ok = send(defocus) && ok
            usleep(120_000)
        }
        var focus = focusRecord(target)
        focus[0x8A] = 0x01
        ok = send(focus) && ok
        usleep(120_000)
        for kind: UInt8 in [0x01, 0x02] { ok = send(makeKeyRecord(target, kind: kind)) && ok }
        return ok
    }

    private static func focusRecord(_ window: CGWindowID) -> [UInt8] {
        var record = [UInt8](repeating: 0, count: 0xF8)
        record[0x04] = 0xF8
        record[0x08] = 0x0D
        withUnsafeBytes(of: window.littleEndian) { record.replaceSubrange(0x3C..<0x40, with: $0) }
        return record
    }

    private static func makeKeyRecord(_ window: CGWindowID, kind: UInt8) -> [UInt8] {
        var record = [UInt8](repeating: 0, count: 0xF8)
        record[0x04] = 0xF8
        record[0x08] = kind
        record[0x3A] = 0x10
        withUnsafeBytes(of: window.littleEndian) { record.replaceSubrange(0x3C..<0x40, with: $0) }
        for index in 0x20..<0x30 { record[index] = 0xFF }
        return record
    }
}

/// Builds and posts one `InputEvent` to the route's pid. Pointer events carry the
/// window-local point and the routing fields of a real click (Peekaboo
/// `WindowRoutedPointerDriver.stampRoutingFields`).
enum EventPoster {
    /// A private source: posted events never pick up the user's held keys or buttons.
    private static let source = CGEventSource(stateID: .privateState)

    static func post(_ event: InputEvent, route: Route) -> Bool {
        guard Processes.startTime(route.pid) == route.startTime else { return false }
        let events: [CGEvent]
        if case let .text(text) = event {
            events = [true, false].compactMap { unicode(text, down: $0) }
            guard events.count == 2 else { return false }
        } else {
            guard let single = make(event, route: route) else { return false }
            events = [single]
        }
        for cgEvent in events {
            switch route.transport {
            case .appKit:
                cgEvent.postToPid(route.pid)
            case .skyLight:
                guard SPI.skyLightPost(cgEvent, pid: route.pid, authenticate: event.isKey) else { return false }
            }
        }
        return true
    }

    private static func unicode(_ text: String, down: Bool) -> CGEvent? {
        guard let key = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: down) else { return nil }
        let units = Array(text.utf16)
        key.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
        key.flags = []
        return key
    }

    private static func make(_ event: InputEvent, route: Route) -> CGEvent? {
        switch event {
        case let .mouseMove(at):
            return mouse(.mouseMoved, .left, at, clicks: 0, flags: [], route: route)
        case let .mouseDown(button, at, clicks, flags):
            return mouse(button.down, button.cg, at, clicks: clicks, flags: flags, route: route)
        case let .mouseUp(button, at, clicks, flags):
            return mouse(button.up, button.cg, at, clicks: clicks, flags: flags, route: route)
        case let .mouseDrag(button, at, flags):
            return mouse(button.dragged, button.cg, at, clicks: 1, flags: flags, route: route)
        case let .scroll(dx, dy, at, flags):
            guard let event = CGEvent(scrollWheelEvent2Source: source, units: .line, wheelCount: 2,
                                      wheel1: Int32(dy), wheel2: Int32(dx), wheel3: 0) else { return nil }
            event.location = CGPoint(x: at.x, y: at.y)
            event.flags = flags.cg
            stamp(event, at: at, route: route)
            return event
        case let .keyDown(code, flags), let .keyUp(code, flags):
            let down = if case .keyDown = event { true } else { false }
            let key = CGEvent(keyboardEventSource: source, virtualKey: code, keyDown: down)
            key?.flags = flags.cg
            return key
        case .text:
            return nil // posted as a down/up pair by `post`
        }
    }

    private static func mouse(_ type: CGEventType, _ button: CGMouseButton, _ at: Point, clicks: Int,
                              flags: Modifiers, route: Route) -> CGEvent? {
        guard let event = CGEvent(mouseEventSource: source, mouseType: type,
                                  mouseCursorPosition: CGPoint(x: at.x, y: at.y), mouseButton: button) else { return nil }
        event.flags = flags.cg
        if clicks > 0 { event.setIntegerValueField(.mouseEventClickState, value: Int64(clicks)) }
        guard stamp(event, at: at, route: route) else { return nil }
        return event
    }

    @discardableResult
    private static func stamp(_ event: CGEvent, at: Point, route: Route) -> Bool {
        let local = CGPoint(x: at.x - route.windowOrigin.x, y: at.y - route.windowOrigin.y)
        guard SPI.setWindowLocation(event, local) else { return false }
        let window = Int64(route.windowID)
        event.setIntegerValueField(.eventTargetUnixProcessID, value: Int64(route.pid))
        event.setIntegerValueField(.mouseEventWindowUnderMousePointer, value: window)
        event.setIntegerValueField(.mouseEventWindowUnderMousePointerThatCanHandleThisEvent, value: window)
        if let field = CGEventField(rawValue: 51) { event.setIntegerValueField(field, value: window) }
        return true
    }
}

extension InputEvent {
    var isKey: Bool {
        switch self {
        case .keyDown, .keyUp, .text: return true
        default: return false
        }
    }
}

extension MouseButton {
    var cg: CGMouseButton {
        switch self {
        case .left: return .left
        case .right: return .right
        case .middle: return .center
        }
    }
    var down: CGEventType { self == .left ? .leftMouseDown : self == .right ? .rightMouseDown : .otherMouseDown }
    var up: CGEventType { self == .left ? .leftMouseUp : self == .right ? .rightMouseUp : .otherMouseUp }
    var dragged: CGEventType { self == .left ? .leftMouseDragged : self == .right ? .rightMouseDragged : .otherMouseDragged }
}

extension Modifiers {
    var cg: CGEventFlags {
        var flags: CGEventFlags = []
        if contains(.command) { flags.insert(.maskCommand) }
        if contains(.shift) { flags.insert(.maskShift) }
        if contains(.control) { flags.insert(.maskControl) }
        if contains(.option) { flags.insert(.maskAlternate) }
        if contains(.function) { flags.insert(.maskSecondaryFn) }
        return flags
    }
}
