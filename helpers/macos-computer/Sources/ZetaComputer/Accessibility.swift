import ApplicationServices
import Foundation
import ZetaComputerCore

/// R1: Accessibility on the pinned pid only. Every element gets a messaging timeout so a
/// hung app cannot block the helper.
enum Accessibility {
    static let messagingTimeout: Float = 1.0

    static func app(_ pid: pid_t) -> AXUIElement {
        let element = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(element, messagingTimeout)
        return element
    }

    static func attribute<T>(_ element: AXUIElement, _ name: String, as type: T.Type = T.self) -> T? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success, let value else { return nil }
        return value as? T
    }

    static func element(_ element: AXUIElement, _ name: String) -> AXUIElement? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success, let value,
              CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
        return (value as! AXUIElement)
    }

    static func children(_ element: AXUIElement) -> [AXUIElement] {
        attribute(element, kAXChildrenAttribute, as: [AXUIElement].self) ?? []
    }

    static func role(_ element: AXUIElement) -> String { attribute(element, kAXRoleAttribute, as: String.self) ?? "" }
    static func subrole(_ element: AXUIElement) -> String { attribute(element, kAXSubroleAttribute, as: String.self) ?? "" }

    static func actions(_ element: AXUIElement) -> [String] {
        var names: CFArray?
        guard AXUIElementCopyActionNames(element, &names) == .success else { return [] }
        return names as? [String] ?? []
    }

    static func isSettable(_ element: AXUIElement, _ name: String) -> Bool {
        var settable: DarwinBoolean = false
        return AXUIElementIsAttributeSettable(element, name as CFString, &settable) == .success && settable.boolValue
    }

    static func pid(_ element: AXUIElement) -> pid_t? {
        var pid: pid_t = 0
        return AXUIElementGetPid(element, &pid) == .success ? pid : nil
    }

    static func isSecure(_ element: AXUIElement) -> Bool {
        role(element) == "AXSecureTextField" || subrole(element) == "AXSecureTextField"
    }

    // MARK: - windows

    static func focusedWindows(pid: pid_t) -> (focused: UInt32?, main: UInt32?) {
        let app = app(pid)
        return (element(app, kAXFocusedWindowAttribute).flatMap(SPI.windowID),
                element(app, kAXMainWindowAttribute).flatMap(SPI.windowID))
    }

    static func window(pid: pid_t, id: UInt32) -> AXUIElement? {
        (attribute(app(pid), kAXWindowsAttribute, as: [AXUIElement].self) ?? []).first { SPI.windowID($0) == id }
    }

    static func sheets(pid: pid_t, window id: UInt32) -> Set<UInt32> {
        guard let window = window(pid: pid, id: id) else { return [] }
        return Set(children(window).filter { role($0) == "AXSheet" }.compactMap(SPI.windowID))
    }

    static func title(pid: pid_t, window id: UInt32) -> String? {
        window(pid: pid, id: id).flatMap { attribute($0, kAXTitleAttribute, as: String.self) }
    }

    // MARK: - intents

    static func perform(_ intent: AXIntent, route: Route) -> AXOutcome {
        let app = app(route.pid)
        switch intent {
        case let .press(at):
            guard let hit = hit(app, at, route) else { return .notApplicable }
            if case .outsideTarget = hit { return .outsideTarget }
            guard case let .element(element) = hit else { return .notApplicable }
            // text elements take a routed click, which also places the caret
            if ["AXTextField", "AXTextArea", "AXSecureTextField", "AXComboBox"].contains(role(element)) { return .notApplicable }
            guard let target = actionable(element, kAXPressAction) else { return .notApplicable }
            return AXUIElementPerformAction(target, kAXPressAction as CFString) == .success ? .done(verified: false) : .notApplicable
        case let .showMenu(at):
            guard case let .element(element)? = hit(app, at, route) else { return .notApplicable }
            guard let target = actionable(element, kAXShowMenuAction) else { return .notApplicable }
            return AXUIElementPerformAction(target, kAXShowMenuAction as CFString) == .success ? .done(verified: false) : .notApplicable
        case let .selectLine(at):
            guard case let .element(element)? = hit(app, at, route) else { return .notApplicable }
            return selectLine(element, at)
        case let .scroll(at, _, dy):
            guard case let .element(element)? = hit(app, at, route) else { return .notApplicable }
            return scroll(element, dy: dy)
        case let .setText(text):
            guard let focused = element(app, kAXFocusedUIElementAttribute) else { return .notApplicable }
            if isSecure(focused) { return .secureField }
            guard pid(focused) == route.pid, isSettable(focused, kAXSelectedTextAttribute) else { return .notApplicable }
            guard AXUIElementSetAttributeValue(focused, kAXSelectedTextAttribute as CFString, text as CFString) == .success
            else { return .notApplicable }
            let value = attribute(focused, kAXValueAttribute, as: String.self) ?? ""
            return .done(verified: value.contains(text))
        case let .menuKey(combo):
            guard let item = menuItem(app, combo) else { return .notApplicable }
            return AXUIElementPerformAction(item, kAXPressAction as CFString) == .success ? .done(verified: false) : .notApplicable
        case let .dialogKey(combo):
            guard let window = window(pid: route.pid, id: route.windowID) else { return .notApplicable }
            let name = ["escape", "esc"].contains(combo.name) ? kAXCancelButtonAttribute : kAXDefaultButtonAttribute
            let candidates = [window] + children(window).filter { role($0) == "AXSheet" }
            for container in candidates.reversed() {
                if let button = element(container, name) {
                    return AXUIElementPerformAction(button, kAXPressAction as CFString) == .success ? .done(verified: false) : .notApplicable
                }
            }
            return .notApplicable
        }
    }

    enum Hit { case element(AXUIElement), outsideTarget }

    /// The element at a global point, asked of the target app only.
    static func hit(_ app: AXUIElement, _ at: Point, _ route: Route) -> Hit? {
        var element: AXUIElement?
        guard AXUIElementCopyElementAtPosition(app, Float(at.x), Float(at.y), &element) == .success, let element else { return nil }
        AXUIElementSetMessagingTimeout(element, messagingTimeout)
        return pid(element) == route.pid ? .element(element) : .outsideTarget
    }

    /// The element or its nearest ancestor (up to four levels) that offers `action`.
    static func actionable(_ element: AXUIElement, _ action: String) -> AXUIElement? {
        var current: AXUIElement? = element
        for _ in 0..<5 {
            guard let candidate = current else { return nil }
            if actions(candidate).contains(action) { return candidate }
            current = self.element(candidate, kAXParentAttribute)
        }
        return nil
    }

    static func parameterized<T>(_ element: AXUIElement, _ name: String, _ parameter: CFTypeRef, as type: T.Type) -> T? {
        var value: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(element, name as CFString, parameter, &value) == .success,
              let value else { return nil }
        return value as? T
    }

    static func selectLine(_ element: AXUIElement, _ at: Point) -> AXOutcome {
        guard ["AXTextArea", "AXTextField"].contains(role(element)), !isSecure(element),
              isSettable(element, kAXSelectedTextRangeAttribute) else { return .notApplicable }
        var point = CGPoint(x: at.x, y: at.y)
        guard let pointValue = AXValueCreate(.cgPoint, &point),
              let rangeValue = parameterized(element, kAXRangeForPositionParameterizedAttribute, pointValue, as: AXValue.self)
        else { return .notApplicable }
        var range = CFRange()
        guard AXValueGetValue(rangeValue, .cfRange, &range),
              let line = parameterized(element, kAXLineForIndexParameterizedAttribute, range.location as CFNumber, as: NSNumber.self),
              let lineRange = parameterized(element, kAXRangeForLineParameterizedAttribute, line, as: AXValue.self)
        else { return .notApplicable }
        guard AXUIElementSetAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, lineRange) == .success
        else { return .notApplicable }
        return .done(verified: true)
    }

    static func scroll(_ element: AXUIElement, dy: Int) -> AXOutcome {
        var current: AXUIElement? = element
        for _ in 0..<8 {
            guard let candidate = current else { return .notApplicable }
            if role(candidate) == "AXScrollArea", let bar = self.element(candidate, kAXVerticalScrollBarAttribute),
               let value = attribute(bar, kAXValueAttribute, as: NSNumber.self), isSettable(bar, kAXValueAttribute) {
                // a wheel line down is a negative dy; move a tenth of the range per three lines
                let next = min(1, max(0, value.doubleValue - Double(dy) / 30))
                guard AXUIElementSetAttributeValue(bar, kAXValueAttribute as CFString, next as CFNumber) == .success
                else { return .notApplicable }
                let after = attribute(bar, kAXValueAttribute, as: NSNumber.self)?.doubleValue
                return .done(verified: after.map { abs($0 - next) < 0.001 } ?? false)
            }
            current = self.element(candidate, kAXParentAttribute)
        }
        return .notApplicable
    }

    /// A menu-bar item whose command char and modifiers match. AXMenuItemCmdModifiers:
    /// bit 0 shift, bit 1 option, bit 2 control, bit 3 no command.
    static func menuItem(_ app: AXUIElement, _ combo: Keys.Combo) -> AXUIElement? {
        guard combo.name.count == 1, let bar = element(app, kAXMenuBarAttribute) else { return nil }
        var wanted = 0
        if combo.flags.contains(.shift) { wanted |= 1 }
        if combo.flags.contains(.option) { wanted |= 2 }
        if combo.flags.contains(.control) { wanted |= 4 }
        var queue = children(bar).map { ($0, 0) }
        while !queue.isEmpty {
            let (item, depth) = queue.removeFirst()
            if role(item) == "AXMenuItem", attribute(item, kAXEnabledAttribute, as: Bool.self) == true,
               let char = attribute(item, kAXMenuItemCmdCharAttribute, as: String.self),
               char.lowercased() == combo.name,
               (attribute(item, kAXMenuItemCmdModifiersAttribute, as: NSNumber.self)?.intValue ?? 0) == wanted {
                return item
            }
            if depth < 3 { queue += children(item).map { ($0, depth + 1) } }
        }
        return nil
    }

    /// Key-window proof (design §6): the app's `AXFocusedWindow` is the target, or becomes
    /// it after cua's in-app key-window records (sent at most twice).
    static func keyWindowProof(route: Route) -> Bool {
        let current = focusedWindows(pid: route.pid).focused
        if current == route.windowID { return true }
        for _ in 0..<2 {
            if SPI.postKeyWindowRecords(pid: route.pid, current: current, target: route.windowID),
               focusedWindows(pid: route.pid).focused == route.windowID { return true }
        }
        return false
    }
}
