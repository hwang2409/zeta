import AppKit
import ApplicationServices
import Foundation

private let axMaxNodes = 300
private let axMaxDepth = 12
private let axMaxText = 120  // Unicode scalars (also bounds UTF-8 bytes).
private let axBaseAttributes = [kAXRoleAttribute, kAXSubroleAttribute]
private let axDetailAttributes = [
    kAXTitleAttribute, kAXDescriptionAttribute, kAXHelpAttribute, kAXEnabledAttribute,
    kAXFocusedAttribute, kAXPositionAttribute, kAXSizeAttribute,
]
private let axValueRoles: Set<String> = [
    "AXStaticText", "AXTextField", "AXTextArea", "AXComboBox", "AXCheckBox", "AXRadioButton",
    "AXSlider", "AXIncrementor", "AXProgressIndicator", "AXPopUpButton",
]
private let axContainerRoles: Set<String> = [
    "AXGroup", "AXLayoutArea", "AXLayoutItem", "AXScrollArea", "AXSplitGroup", "AXUnknown",
]

private func walkAX<Node>(
    _ root: Node, withinBudget: () -> Bool, visit: (Node) throws -> Bool,
    children: (Node, Int) -> [Node]
) rethrows -> Bool {
    var queue = [(root, 0)]
    var index = 0
    var partial = false
    while index < queue.count {
        guard withinBudget() else { return true }
        let (node, depth) = queue[index]
        index += 1
        // Read one extra child to detect truncation without copying a large child array.
        guard try visit(node) else { continue }
        let room = depth < axMaxDepth ? axMaxNodes - queue.count : 0
        let next = children(node, room + 1)
        partial = partial || next.count > room
        queue.append(contentsOf: next.prefix(room).map { ($0, depth + 1) })
    }
    return partial || !withinBudget()
}

private func axText(_ value: Any?) -> String? {
    guard let text = value as? String, !text.isEmpty else { return nil }
    return String(text.unicodeScalars.prefix(axMaxText))
}

private func secureRole(_ role: String, _ subrole: String?) -> Bool {
    return role == "AXSecureTextField" || subrole == "AXSecureTextField"
}

private func readableSubrole(_ value: Any?) -> Bool {
    if value is String { return true }
    guard let value else { return false }
    let object = value as AnyObject
    guard CFGetTypeID(object) == AXValueGetTypeID() else { return false }
    var error = AXError.failure
    return AXValueGetValue(unsafeDowncast(object, to: AXValue.self), .axError, &error)
        && (error == .noValue || error == .attributeUnsupported)
}

private func axBounds(_ position: Any?, _ size: Any?) -> [CGFloat]? {
    guard let position, let size else { return nil }
    let p = position as AnyObject
    let s = size as AnyObject
    guard CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID() else { return nil }
    var origin = CGPoint.zero
    var extent = CGSize.zero
    guard AXValueGetValue(unsafeDowncast(p, to: AXValue.self), .cgPoint, &origin),
        AXValueGetValue(unsafeDowncast(s, to: AXValue.self), .cgSize, &extent)
    else { return nil }
    let bounds = [origin.x, origin.y, extent.width, extent.height]
    return bounds.allSatisfy(\.isFinite) && extent.width > 0 && extent.height > 0 ? bounds : nil
}

func accessibilitySnapshot(_ req: [String: Any]) throws -> [String: Any] {
    guard let bundle = req["frontmost_bundle_id"] as? String, !bundle.isEmpty else {
        throw HelperError.badRequest("ax_snapshot needs frontmost_bundle_id")
    }
    let expectedPID = req["pid"] as? Int
    func checkedFrontmost() throws -> pid_t {
        try checkKilled(currentKill())
        try guardInput()
        guard let app = NSWorkspace.shared.frontmostApplication, app.bundleIdentifier == bundle,
            expectedPID == nil || expectedPID == Int(app.processIdentifier)
        else { throw HelperError.notPermitted("frontmost app changed; observe again") }
        return app.processIdentifier
    }
    let pid = try checkedFrontmost()
    let application = AXUIElementCreateApplication(pid)
    let systemWide = AXUIElementCreateSystemWide()
    let deadline = DispatchTime.now().uptimeNanoseconds + 300_000_000
    var timedOut = false
    func available() -> Bool {
        return !currentKill().isSet && DispatchTime.now().uptimeNanoseconds < deadline
    }
    func query(_ read: () -> AXError) -> Bool {
        let now = DispatchTime.now().uptimeNanoseconds
        guard now < deadline, !currentKill().isSet else { timedOut = true; return false }
        // The system-wide timeout supplies the default for our new element proxies.
        let remaining = Float(deadline - now) / 1_000_000_000
        guard AXUIElementSetMessagingTimeout(systemWide, min(0.04, remaining)) == .success else {
            timedOut = true
            return false
        }
        let result = read()
        if result == .cannotComplete { timedOut = true }
        return result == .success
    }
    func focusedWindow() -> AXUIElement? {
        var value: CFTypeRef?
        guard query({ AXUIElementCopyAttributeValue(application, kAXFocusedWindowAttribute as CFString, &value) }),
            let value, CFGetTypeID(value) == AXUIElementGetTypeID()
        else { return nil }
        return unsafeDowncast(value, to: AXUIElement.self)
    }
    func attributes(_ element: AXUIElement, _ keys: [String]) -> [String: Any] {
        var values: CFArray?
        guard query({ AXUIElementCopyMultipleAttributeValues(element, keys as CFArray, [], &values) }),
            let values = values as? [Any]
        else { return [:] }
        return Dictionary(uniqueKeysWithValues: zip(keys, values))
    }
    defer { AXUIElementSetMessagingTimeout(systemWide, 0) }
    let generation = UUID().uuidString.lowercased()
    var nodes: [[String: Any]] = []
    var partial = false
    let window = focusedWindow()
    if let window {
        partial = try walkAX(window, withinBudget: available) { element in
            try checkKilled(currentKill())
            let base = attributes(element, axBaseAttributes)
            // Do not read fields or descendants if the AX server could not classify the node.
            guard let role = axText(base[kAXRoleAttribute]), readableSubrole(base[kAXSubroleAttribute]) else {
                timedOut = true
                return false
            }
            let subrole = axText(base[kAXSubroleAttribute])
            let secure = secureRole(role, subrole)
            let keys = secure ? Array(axDetailAttributes.dropFirst(3)) : axDetailAttributes
            let details = attributes(element, keys)
            let labels = [kAXTitleAttribute, kAXDescriptionAttribute, kAXHelpAttribute].compactMap { axText(details[$0]) }
            if !axContainerRoles.contains(role) || !labels.isEmpty {
                var node: [String: Any] = ["id": "\(generation):\(nodes.count + 1)", "role": role]
                node["subrole"] = subrole
                node["label"] = labels.first
                if !secure, axValueRoles.contains(role) {
                    let value = attributes(element, [kAXValueAttribute])[kAXValueAttribute]
                    node["value"] = axText(value) ?? (value as? NSNumber).flatMap { axText($0.stringValue) }
                }
                node["enabled"] = details[kAXEnabledAttribute] as? Bool
                node["focused"] = details[kAXFocusedAttribute] as? Bool
                node["bounds"] = axBounds(details[kAXPositionAttribute], details[kAXSizeAttribute])
                nodes.append(node)
            }
            return !secure
        } children: { element, limit in
            var result: CFArray?
            guard query({ AXUIElementCopyAttributeValues(element, kAXChildrenAttribute as CFString, 0, limit, &result) })
            else { return [] }
            return (result as? [AXUIElement]) ?? []
        }
    }
    guard try checkedFrontmost() == pid else {
        throw HelperError.notPermitted("frontmost app changed; observe again")
    }
    return ["nodes": nodes, "partial": partial || timedOut, "has_window": window != nil]
}

func selfTestAXSnapshot() {
    var visited = 0
    precondition(walkAX(0, withinBudget: { true }, visit: { _ in visited += 1; return true },
        children: { node, limit in node == 0 ? Array(1...limit) : [] }))
    precondition(visited == 300)
    visited = 0
    precondition(walkAX(0, withinBudget: { true }, visit: { _ in visited += 1; return true },
        children: { node, _ in [node + 1] }))
    precondition(visited == 13)
    visited = 0
    precondition(walkAX(0, withinBudget: { visited < 2 }, visit: { _ in visited += 1; return true },
        children: { node, _ in [node + 1] }))
    precondition(visited == 2)
    precondition(!walkAX(0, withinBudget: { true }, visit: { _ in false },
        children: { _, _ in preconditionFailure("visited secure descendants") }))
    precondition(axText(String(repeating: "🙂", count: 121))?.utf8.count == 480)
    precondition(secureRole("AXTextField", "AXSecureTextField") && secureRole("AXSecureTextField", nil))
    precondition(!readableSubrole(nil))
    var missing = AXError.attributeUnsupported
    precondition(readableSubrole(AXValueCreate(.axError, &missing)))
    print("AX snapshot self-test ok")
}
