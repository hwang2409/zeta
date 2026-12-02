import AppKit
import ApplicationServices
import CryptoKit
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
private let axRowMaxCells = 12
private let axCellMaxDescendants = 6
private let axCellMaxText = 40  // Unicode scalars per cell.
private let axCellControlRoles: Set<String> = [
    "AXCheckBox", "AXRadioButton", "AXButton", "AXLink", "AXTextField", "AXPopUpButton", "AXComboBox",
]

private func walkAX<Node, Target>(
    _ root: Node, withinBudget: () -> Bool, inScope: (Node) -> Bool,
    classify: (Node) throws -> Target?, readDetails: (Node, Target) throws -> Bool,
    children: (Node, Int) -> [Node]
) rethrows -> Bool {
    var queue = [(root, 0)]
    var index = 0
    var partial = false
    while index < queue.count {
        guard withinBudget() else { return true }
        let (node, depth) = queue[index]
        index += 1
        guard inScope(node), let target = try classify(node),
              inScope(node), try readDetails(node, target) else { continue }
        // Read one extra child to detect truncation without copying a large child array.
        let room = depth < axMaxDepth ? axMaxNodes - queue.count : 0
        guard inScope(node) else { continue }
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

/// Element ids of one generation; `valid_element_id` accepts 1-999.
private struct AXIDCounter {
    private(set) var last = 0
    var exhausted: Bool { last >= 999 }

    mutating func next() -> Int? {
        guard !exhausted else { return nil }
        last += 1
        return last
    }
}

/// Reads one table row as at most `axRowMaxCells` cells (the row's children). Each cell reads itself and at most
/// `axCellMaxDescendants` descendants depth-first: static text joins into "text", and the first control becomes the
/// cell's element, with an id unless it is secure. A secure node's value and subtree are never read.
private func compactRow<Node>(
    _ row: Node, ids: inout AXIDCounter, inScope: (Node) -> Bool, classify: (Node) throws -> AXTarget?,
    text: (Node) -> String?, control: (Node, AXTarget, Int?) -> [String: Any], children: (Node, Int) -> [Node]
) rethrows -> (cells: [[String: Any]], partial: Bool) {
    let found = children(row, axRowMaxCells + 1)
    var partial = found.count > axRowMaxCells
    var cells: [[String: Any]] = []
    for cell in found.prefix(axRowMaxCells) {
        var entry: [String: Any] = [:]
        var texts: [String] = []
        var stack = [cell]
        var room = axCellMaxDescendants
        while let node = stack.popLast() {
            guard inScope(node), let target = try classify(node), inScope(node) else { continue }
            let secure = secureRole(target.role, target.subrole)
            if entry.isEmpty, secure || axCellControlRoles.contains(target.role) {
                let id = secure ? nil : ids.next()
                partial = partial || (!secure && id == nil)
                entry = control(node, target, id)
            }
            if !secure, target.role == "AXStaticText", let value = text(node) { texts.append(value) }
            // A control or text describes itself; reading its subtree would repeat its label.
            guard !secure, target.role != "AXStaticText", !axCellControlRoles.contains(target.role) else { continue }
            let next = children(node, room + 1)
            partial = partial || next.count > room
            let kept = next.prefix(room)
            room -= kept.count
            stack.append(contentsOf: kept.reversed())
        }
        let joined = texts.joined(separator: " ")
        if !joined.isEmpty { entry["text"] = String(joined.unicodeScalars.prefix(axCellMaxText)) }
        cells.append(entry)
    }
    return (cells, partial)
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

private struct AXTarget {
    let element: AXUIElement
    let role: String
    let subrole: String?
}

private struct AXGeneration {
    let pid: pid_t
    let window: AXUIElement
    let claim: WindowIdentity.Key?
    let targets: [String: AXTarget]
}

// Only the helper action queue reads or writes the latest generation.
private var latestAXGeneration: AXGeneration?

func invalidateAXGeneration() {
    latestAXGeneration = nil
}

private func checkedAXFrontmost(_ bundle: String) throws -> pid_t? {
    try checkKilled(currentKill())
    try guardInput()
    guard let app = NSWorkspace.shared.frontmostApplication, app.bundleIdentifier == bundle else { return nil }
    return app.processIdentifier
}

private final class AXReader {
    private let systemWide = AXUIElementCreateSystemWide()
    private let deadline: UInt64
    private let perQuery: Float
    var partial = false

    init(deadline seconds: Double = 0.3, perQuery: Float = 0.04) {
        deadline = DispatchTime.now().uptimeNanoseconds + UInt64(seconds * 1_000_000_000)
        self.perQuery = perQuery
    }

    var available: Bool { !currentKill().isSet && DispatchTime.now().uptimeNanoseconds < deadline }

    func query(_ read: () -> AXError) -> AXError {
        let now = DispatchTime.now().uptimeNanoseconds
        guard now < deadline, !currentKill().isSet else { partial = true; return .cannotComplete }
        // The system-wide timeout supplies the default for our new element proxies.
        let remaining = Float(deadline - now) / 1_000_000_000
        guard AXUIElementSetMessagingTimeout(systemWide, min(perQuery, remaining)) == .success else {
            partial = true
            return .cannotComplete
        }
        let result = read()
        if result == .cannotComplete { partial = true }
        return result
    }

    func related(_ element: AXUIElement, _ key: String) -> AXUIElement? {
        var value: CFTypeRef?
        guard query({ AXUIElementCopyAttributeValue(element, key as CFString, &value) }) == .success,
            let value, CFGetTypeID(value) == AXUIElementGetTypeID()
        else { return nil }
        return unsafeDowncast(value, to: AXUIElement.self)
    }

    func attributes(_ element: AXUIElement, _ keys: [String]) -> [String: Any] {
        var values: CFArray?
        guard query({ AXUIElementCopyMultipleAttributeValues(element, keys as CFArray, [], &values) }) == .success,
            let values = values as? [Any]
        else { return [:] }
        return Dictionary(uniqueKeysWithValues: zip(keys, values))
    }

    func classify(_ element: AXUIElement) -> AXTarget? {
        let base = attributes(element, axBaseAttributes)
        guard let role = axText(base[kAXRoleAttribute]), readableSubrole(base[kAXSubroleAttribute]) else {
            partial = true
            return nil
        }
        return AXTarget(element: element, role: role, subrole: axText(base[kAXSubroleAttribute]))
    }

    func descends(_ element: AXUIElement, from root: AXUIElement) -> Bool {
        var node = element
        // A cell control sits up to a cell plus its descendants below a row at the walk's depth limit.
        for _ in 0..<(axMaxDepth + 1 + axCellMaxDescendants) {
            if CFEqual(node, root) { return true }
            guard let parent = related(node, kAXParentAttribute), let target = classify(parent),
                  !secureRole(target.role, target.subrole) else { return false }
            node = parent
        }
        return CFEqual(node, root)
    }

    deinit { AXUIElementSetMessagingTimeout(systemWide, 0) }
}

func focusedWindowGeometry(_ pid: pid_t) -> (AXUIElement, CGRect)? {
    let reader = AXReader()
    guard let window = reader.related(AXUIElementCreateApplication(pid), kAXFocusedWindowAttribute) else { return nil }
    let attrs = reader.attributes(window, [kAXPositionAttribute, kAXSizeAttribute])
    guard !reader.partial, let bounds = axBounds(attrs[kAXPositionAttribute], attrs[kAXSizeAttribute]) else { return nil }
    return (window, CGRect(x: bounds[0], y: bounds[1], width: bounds[2], height: bounds[3]))
}

func accessibilitySnapshot(_ req: [String: Any]) throws -> [String: Any] {
    invalidateAXGeneration()
    guard let bundle = req["frontmost_bundle_id"] as? String, !bundle.isEmpty else {
        throw HelperError.badRequest("ax_snapshot needs frontmost_bundle_id")
    }
    guard let pid = try checkedAXFrontmost(bundle) else {
        throw HelperError.notPermitted("frontmost app changed; observe again")
    }
    let reader = AXReader()
    let application = AXUIElementCreateApplication(pid)
    let generation = UUID().uuidString.lowercased()
    var nodes: [[String: Any]] = []
    var targets: [String: AXTarget] = [:]
    var partial = false
    var rowsPartial = false
    var ids = AXIDCounter()
    let scope = evalWindow.enabled ? try evalWindow.scope() : nil
    guard scope == nil || scope?.target.pid == pid else { throw HelperError.staleElement }
    let window = scope?.root ?? reader.related(application, kAXFocusedWindowAttribute)
    func inScope(_ element: AXUIElement) -> Bool {
        guard let scope else { return true }
        var elementPID: pid_t = 0
        guard AXUIElementGetPid(element, &elementPID) == .success, elementPID == scope.target.pid else { return false }
        if CFEqual(element, scope.root) { return true }
        return reader.related(element, kAXWindowAttribute).map { CFEqual($0, scope.root) } ?? false
    }
    func classify(_ element: AXUIElement) throws -> AXTarget? {
        try checkKilled(currentKill())
        guard let target = reader.classify(element) else { return nil }
        if let scope, !CFEqual(element, scope.root), [kAXWindowRole, kAXSheetRole].contains(target.role) { return nil }
        return target
    }
    func children(_ element: AXUIElement, _ limit: Int) -> [AXUIElement] {
        var result: CFArray?
        guard reader.query({ AXUIElementCopyAttributeValues(element, kAXChildrenAttribute as CFString, 0, limit, &result) }) == .success
        else { return [] }
        return (result as? [AXUIElement]) ?? []
    }
    func details(_ element: AXUIElement, _ target: AXTarget) -> [String: Any] {
        let secure = secureRole(target.role, target.subrole)
        var keys = secure ? Array(axDetailAttributes.dropFirst(3)) : axDetailAttributes
        if !secure, axValueRoles.contains(target.role) { keys.append(kAXValueAttribute) }
        let details = reader.attributes(element, keys)
        var node: [String: Any] = ["role": target.role]
        node["subrole"] = target.subrole
        node["label"] = [kAXTitleAttribute, kAXDescriptionAttribute, kAXHelpAttribute].lazy.compactMap { axText(details[$0]) }.first
        if !secure, axValueRoles.contains(target.role) {
            let value = details[kAXValueAttribute]
            node["value"] = axText(value) ?? (value as? NSNumber).flatMap { axText($0.stringValue) }
        }
        node["enabled"] = details[kAXEnabledAttribute] as? Bool
        node["focused"] = details[kAXFocusedAttribute] as? Bool
        node["bounds"] = axBounds(details[kAXPositionAttribute], details[kAXSizeAttribute])
        return node
    }
    /// Numbers a listed element; a non-secure one becomes an action target.
    func identify(_ node: inout [String: Any], _ target: AXTarget, _ number: Int?) {
        guard let number else { return }
        let id = "\(generation):\(number)"
        node["id"] = id
        if !secureRole(target.role, target.subrole) { targets[id] = target }
    }
    if let window {
        partial = try walkAX(window, withinBudget: { reader.available && !ids.exhausted }, inScope: inScope,
            classify: classify, readDetails: { element, target in
            let secure = secureRole(target.role, target.subrole)
            var node = details(element, target)
            guard !axContainerRoles.contains(target.role) || node["label"] != nil else { return !secure }
            if target.role == "AXRow" {
                // The row has no id: its cells carry the actionable ids, and a row id would cost ~40 bytes
                // of the observe text budget per row. The walk does not enter the read row.
                let row = try compactRow(element, ids: &ids, inScope: inScope, classify: classify, text: { cell in
                    axText(reader.attributes(cell, [kAXValueAttribute])[kAXValueAttribute])
                }, control: { cell, target, number in
                    var control = details(cell, target)
                    identify(&control, target, number)
                    return control
                }, children: children)
                node["cells"] = row.cells
                rowsPartial = rowsPartial || row.partial
                nodes.append(node)
                return false
            }
            // An exhausted counter ends the walk as partial (withinBudget).
            guard let number = ids.next() else { return false }
            identify(&node, target, number)
            nodes.append(node)
            // A column repeats the cells of every row.
            return !secure && target.role != "AXColumn"
        }, children: children)
    }
    guard try checkedAXFrontmost(bundle) == pid else {
        throw HelperError.notPermitted("frontmost app changed; observe again")
    }
    if let scope, try evalWindow.scope().target != scope.target { throw HelperError.staleElement }
    if let window { latestAXGeneration = AXGeneration(pid: pid, window: window, claim: scope?.target, targets: targets) }
    return ["nodes": nodes, "partial": partial || rowsPartial || reader.partial, "has_window": window != nil]
}

private func observedAXTarget(_ id: String, pid: pid_t?) throws -> (AXGeneration, AXTarget) {
    guard let generation = latestAXGeneration, pid == generation.pid, let target = generation.targets[id] else {
        throw HelperError.staleElement
    }
    return (generation, target)
}

/// Resolves an element id of the current generation while its observed window is still focused and holds it.
private func resolveAXTarget(
    _ id: String, _ bundle: String, _ reader: AXReader
) throws -> (AXGeneration, AXTarget, () -> Bool) {
    let (generation, target) = try observedAXTarget(id, pid: checkedAXFrontmost(bundle))
    let application = AXUIElementCreateApplication(generation.pid)
    func sameWindow() -> Bool {
        guard let focused = reader.related(application, kAXFocusedWindowAttribute) else { return false }
        return CFEqual(focused, generation.window)
    }
    guard sameWindow() else { throw HelperError.staleElement }
    guard reader.descends(target.element, from: generation.window) else { throw HelperError.staleElement }
    return (generation, target, sameWindow)
}

private let axReadRoles: Set<String> = ["AXStaticText", "AXTextField", "AXTextArea", "AXComboBox"]
private let axReadMaxBytes = 262_144

/// read_text reads a text role only while the live element keeps the non-secure role it had at observe time.
private func axTextReadable(_ role: String, _ subrole: String?, live: AXTarget?) -> Bool {
    guard let live else { return false }
    return axReadRoles.contains(role) && live.role == role && live.subrole == subrole && !secureRole(live.role, live.subrole)
}

private func requireAXTextScope(
    _ target: AXTarget, inWindow: () throws -> Bool, classify: () -> AXTarget?
) throws {
    guard try inWindow(), axTextReadable(target.role, target.subrole, live: classify()) else {
        try checkKilled(currentKill())
        throw HelperError.staleElement
    }
}

private func axReadTooLarge(_ size: Int) -> HelperError {
    .notPermitted("text too large (\(size) characters); read_text supports up to 256 KiB")
}

/// Returns the exact AXValue text of one element. A read posts no input, so it skips EventGate and
/// keeps the generation; it rechecks the claim, window, and role before and after the copy instead.
func accessibilityRead(_ req: [String: Any]) throws -> [String: Any] {
    guard let bundle = req["frontmost_bundle_id"] as? String,
        let id = req["element_id"] as? String, id.utf8.count <= 64
    else { throw HelperError.badRequest("ax_read needs frontmost_bundle_id and element_id") }
    // A long AXValue copy can outlast the snapshot's 40 ms query budget.
    let reader = AXReader(deadline: 1, perQuery: 0.5)
    let (generation, target, sameWindow) = try resolveAXTarget(id, bundle, reader)
    guard axReadRoles.contains(target.role) else {
        throw HelperError.notPermitted("read_text supports AXTextArea, AXTextField, AXComboBox, and AXStaticText elements")
    }
    func checkScope() throws {
        if let claim = generation.claim {
            guard try evalWindow.scope().target == claim else { throw HelperError.staleElement }
        } else if evalWindow.enabled {
            throw HelperError.staleElement
        }
        try requireAXTextScope(target, inWindow: {
            try checkedAXFrontmost(bundle) == generation.pid && sameWindow() &&
                reader.descends(target.element, from: generation.window)
        }, classify: { reader.classify(target.element) })
    }
    try checkScope()
    var count: CFTypeRef?
    if reader.query({ AXUIElementCopyAttributeValue(target.element, kAXNumberOfCharactersAttribute as CFString, &count) }) == .success,
       let size = count as? Int, size > axReadMaxBytes {
        throw axReadTooLarge(size)
    }
    var value: CFTypeRef?
    switch reader.query({ AXUIElementCopyAttributeValue(target.element, kAXValueAttribute as CFString, &value) }) {
    case .success: break
    case .noValue: value = nil
    case .invalidUIElement: throw HelperError.staleElement
    case .cannotComplete:
        try checkKilled(currentKill())
        throw HelperError.internalError("AX text read timed out; observe again before retrying")
    default: throw HelperError.notPermitted("AX text read is unavailable for this element")
    }
    guard value == nil || value is String else { throw HelperError.notPermitted("element has no text value") }
    let text = value as? String ?? ""
    guard text.utf8.count <= axReadMaxBytes else { throw axReadTooLarge(text.utf16.count) }
    // Discard the copy if the claim, window, or role changed while it was read.
    try checkScope()
    return ["text": text]
}

/// Returns the UTF-16 range (the unit of AXSelectedTextRange) of one literal, non-overlapping match of `anchor`.
func anchorRange(_ text: String, _ anchor: String, occurrence: Int?, includeOverlapping: Bool = false) throws -> NSRange {
    let value = text as NSString
    var matches: [NSRange] = []
    var start = 0
    while start < value.length {
        let found = value.range(of: anchor, options: .literal, range: NSRange(location: start, length: value.length - start))
        if found.location == NSNotFound { break }
        matches.append(found)
        start = found.location + (includeOverlapping ? 1 : max(found.length, 1))
    }
    if matches.isEmpty { throw HelperError.actionRefused("text not found in element; read_text to check exact text") }
    let index = (occurrence ?? 1) - 1
    guard (occurrence != nil || matches.count == 1), matches.indices.contains(index) else {
        throw HelperError.actionRefused(
            "text occurs \(matches.count) times; add surrounding text or pass occurrence (1-\(matches.count))")
    }
    return matches[index]
}

private let axEditableRoles: Set<String> = ["AXTextField", "AXTextArea", "AXComboBox"]

private let axEditMaxBytes = 16_384

private enum AXTextEdit {
    case replace(String, String, Int?)
    case append(String, String?)

    static func parse(_ raw: Any?) throws -> [Self] {
        let invalid = HelperError.badRequest("edit_text requires 1–32 literal edits, up to 16384 UTF-8 bytes total")
        guard let edits = raw as? [[String: Any]], (1...32).contains(edits.count) else { throw invalid }
        var bytes = 0
        var seen = Set<[Data]>()
        return try edits.map { edit in
            let keys = Set(edit.keys)
            let strings = edit.values.compactMap { $0 as? String }
            for text in strings {
                bytes += text.utf8.count
                guard bytes <= axEditMaxBytes else { throw invalid }
            }
            let item: Self
            if keys == ["old", "new"] || keys == ["old", "new", "occurrence"],
               let old = edit["old"] as? String, !old.isEmpty, let new = edit["new"] as? String {
                var occurrence: Int?
                if let raw = edit["occurrence"] {
                    guard let number = raw as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                          let index = raw as? Int, (1...1_000).contains(index) else { throw invalid }
                    occurrence = index
                }
                item = .replace(old, new, occurrence)
            } else if keys == ["append"] || keys == ["append", "require_suffix"],
                      let text = edit["append"] as? String, !text.isEmpty,
                      edit["require_suffix"] == nil || edit["require_suffix"] is String {
                item = .append(text, edit["require_suffix"] as? String)
            } else { throw invalid }
            let identity = edit.sorted { $0.key < $1.key }.flatMap { key, value in
                [Data(key.utf8), Data(String(describing: value).utf8)]
            }
            guard seen.insert(identity).inserted else { throw HelperError.actionRefused("duplicate edit operation") }
            return item
        }
    }
}

/// The only text that leaves this module on success is a digest of the exact readback.
private func performExactEdit(
    _ edits: [AXTextEdit], read: () throws -> String, beforeWrite: () throws -> Void,
    write: (String) throws -> Void, readback: () throws -> String
) throws -> [String: Any] {
    let original = try read()
    let tooLarge = HelperError.actionRefused("edit_text source and result must fit within 256 KiB")
    guard original.utf8.count <= axReadMaxBytes else { throw tooLarge }
    var replacements: [(NSRange, String)] = []
    var appends: [String] = []
    var changed = 0
    for edit in edits {
        switch edit {
        case let .replace(old, new, occurrence):
            let range = try anchorRange(original, old, occurrence: occurrence, includeOverlapping: true)
            replacements.append((range, new))
            if !old.utf8.elementsEqual(new.utf8) { changed += 1 }
        case let .append(text, suffix):
            if let suffix, !original.utf8.suffix(suffix.utf8.count).elementsEqual(suffix.utf8) {
                throw HelperError.actionRefused("required suffix does not match live text")
            }
            appends.append(text)
            changed += 1
        }
    }
    replacements.sort { $0.0.location < $1.0.location }
    var end = 0
    for (range, _) in replacements {
        guard range.location >= end else { throw HelperError.actionRefused("edit ranges overlap") }
        end = NSMaxRange(range)
    }
    let edited = NSMutableString(string: original)
    for (range, text) in replacements.reversed() { edited.replaceCharacters(in: range, with: text) }
    for text in appends { edited.append(text) }
    let text = edited as String
    let bytes = Data(text.utf8)
    guard bytes.count <= axReadMaxBytes else { throw tooLarge }
    try beforeWrite()
    try write(text)
    guard let actual = try? readback(), actual.utf8.elementsEqual(bytes) else { throw HelperError.outcomeUnverified }
    let lines = bytes.reduce(0) { $0 + ($1 == 10 ? 1 : 0) } + (bytes.last.map { $0 != 10 } == true ? 1 : 0)
    return ["changed_operations": changed, "final_chars": text.unicodeScalars.count, "final_lines": lines,
            "revision": SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()]
}

/// Performs one element action. set_value replies `value_differs` when the field does not read back the requested text.
func accessibilityAction(_ req: [String: Any]) throws -> [String: Any] {
    guard let operation = req["action"] as? String, ["press", "focus", "set_value", "select_text", "edit_text"].contains(operation),
        let bundle = req["frontmost_bundle_id"] as? String,
        let id = req["element_id"] as? String, id.utf8.count <= 64
    else { throw HelperError.badRequest("ax_action needs action, frontmost_bundle_id and element_id") }
    let text = req["text"] as? String
    let occurrence = req["occurrence"] as? Int
    if operation == "set_value" {
        guard let text, text.utf8.count <= 16_384 else {
            throw HelperError.badRequest("set_value requires text of at most 16384 UTF-8 bytes")
        }
    }
    if operation == "select_text" {
        guard let text, (1...4_096).contains(text.utf8.count), occurrence.map({ (1...1_000).contains($0) }) ?? true else {
            throw HelperError.badRequest("select_text requires text of 1 to 4096 UTF-8 bytes and occurrence 1-1000")
        }
    }
    let edits = operation == "edit_text" ? try AXTextEdit.parse(req["edits"]) : nil
    // Text operations and the readbacks copy a whole AXValue, which can outlast the snapshot's 40 ms query budget.
    let reader = ["press", "focus"].contains(operation) ? AXReader() : AXReader(deadline: 1, perQuery: 0.5)
    let (generation, target, sameWindow) = try resolveAXTarget(id, bundle, reader)
    let unavailable = "AX \(operation) is unavailable for this element; use a coordinate action if appropriate"
    let fallback = generation.claim != nil ? HelperError.actionRefused(unavailable) : .notPermitted(unavailable)
    let status = reader.attributes(target.element, [kAXEnabledAttribute])[kAXEnabledAttribute]
    if status as? Bool == false { throw fallback }
    var attribute: String?
    var value: CFTypeRef?
    if operation == "focus" {
        attribute = kAXFocusedAttribute
        value = kCFBooleanTrue
    } else if operation == "set_value", let text {
        guard axEditableRoles.contains(target.role) else { throw fallback }
        attribute = kAXValueAttribute
        value = text as CFString
    } else if operation == "select_text" {
        guard axEditableRoles.contains(target.role) else { throw fallback }
        attribute = kAXSelectedTextRangeAttribute
    }
    if let attribute {
        var settable = DarwinBoolean(false)
        let result = reader.query { AXUIElementIsAttributeSettable(target.element, attribute as CFString, &settable) }
        if result == .invalidUIElement { throw HelperError.staleElement }
        guard result == .success, settable.boolValue else { throw fallback }
    }
    var selection = CFRange()
    var valueDiffers = false
    var editReceipt: [String: Any]?
    func editScope() throws {
        try requireAXTextScope(target, inWindow: {
            try checkedAXFrontmost(bundle) == generation.pid && sameWindow() &&
                reader.descends(target.element, from: generation.window)
        }, classify: { reader.classify(target.element) })
        if let claim = generation.claim {
            guard try evalWindow.scope().target == claim else { throw HelperError.staleElement }
        }
    }
    func write() throws {
        guard let current = reader.classify(target.element), current.role == target.role, current.subrole == target.subrole,
              !secureRole(current.role, current.subrole), try checkedAXFrontmost(bundle) == generation.pid
        else {
            try checkKilled(currentKill())
            throw HelperError.staleElement
        }
        if let edits {
            guard axEditableRoles.contains(target.role) else { throw fallback }
            func readValue() throws -> String {
                var value: CFTypeRef?
                let result = reader.query { AXUIElementCopyAttributeValue(target.element, kAXValueAttribute as CFString, &value) }
                try checkKilled(currentKill())
                if result == .invalidUIElement { throw HelperError.staleElement }
                guard result == .success, let text = value as? String else { throw fallback }
                return text
            }
            editReceipt = try performExactEdit(edits, read: {
                try editScope()
                var settable = DarwinBoolean(false)
                guard reader.query({ AXUIElementIsAttributeSettable(target.element, kAXValueAttribute as CFString, &settable) }) == .success,
                      settable.boolValue else {
                    try checkKilled(currentKill())
                    throw fallback
                }
                try editScope()
                return try readValue()
            }, beforeWrite: {
                _ = try observedAXTarget(id, pid: generation.pid)
                try editScope()
            }, write: { final in
                let value = final as CFString
                var dispatched = false
                let result = reader.query {
                    guard currentKill().claimIfLive() else { return .cannotComplete }
                    dispatched = true
                    invalidateAXGeneration()
                    return AXUIElementSetAttributeValue(target.element, kAXValueAttribute as CFString, value)
                }
                guard dispatched else {
                    try checkKilled(currentKill())
                    throw HelperError.actionRefused("AX edit expired before writing; observe again")
                }
                guard result == .success else { throw HelperError.outcomeUnverified }
            }, readback: {
                try editScope()
                let text = try readValue()
                try editScope()
                return text
            })
            return
        }
        if operation == "select_text", let text {
            // Match the live value, after the secure-role recheck, so the range cannot go stale between a read and the write.
            var live: CFTypeRef?
            switch reader.query({ AXUIElementCopyAttributeValue(target.element, kAXValueAttribute as CFString, &live) }) {
            case .success: break
            case .invalidUIElement: throw HelperError.staleElement
            case .cannotComplete:
                try checkKilled(currentKill())
                throw HelperError.internalError("AX text read timed out; observe again before retrying")
            default: throw fallback
            }
            guard let live = live as? String else { throw fallback }
            let match = try anchorRange(live, text, occurrence: occurrence)
            selection = CFRange(location: match.location, length: match.length)
            value = AXValueCreate(.cfRange, &selection)
        }
        // A dispatched write consumes the snapshot, even when the OS cannot confirm the result.
        invalidateAXGeneration()
        let result = reader.query {
            // Like confined browser AXPress, AX cannot make the ancestry check and write atomic.
            // The harness verifies the launched PID's birth and vetoes cleanup if any window is not owned;
            // a reparent within that process can only reach another harness-owned window.
            if let attribute, let value {
                return AXUIElementSetAttributeValue(target.element, attribute as CFString, value)
            }
            return AXUIElementPerformAction(target.element, kAXPressAction as CFString)
        }
        let uncertain = HelperError.internalError("AX action result is uncertain; observe again before retrying")
        switch result {
        case .success: break
        case .invalidUIElement: throw HelperError.staleElement
        case .actionUnsupported, .attributeUnsupported, .notImplemented: throw fallback
        default: throw uncertain
        }
        guard let attribute, operation != "focus" else { return }
        func readsBack() -> Bool {
            var readback: CFTypeRef?
            guard reader.query({ AXUIElementCopyAttributeValue(target.element, attribute as CFString, &readback) }) == .success,
                  let readback else { return false }
            if operation == "set_value" { return readback as? String == text }
            var range = CFRange()
            return CFGetTypeID(readback) == AXValueGetTypeID()
                && AXValueGetValue(unsafeDowncast(readback, to: AXValue.self), .cfRange, &range)
                && range.location == selection.location && range.length == selection.length
        }
        // Chrome applies the write asynchronously (the selection reads back about 50 ms later), so poll up to ~300 ms.
        var confirmed = readsBack()
        var polls = 0
        while !confirmed, polls < 15, reader.available {
            usleep(20_000)
            polls += 1
            confirmed = readsBack()
        }
        if operation == "set_value" {
            valueDiffers = !confirmed
        } else if !confirmed {
            // Typing over an unconfirmed selection could edit the wrong text, so a mismatch fails the action.
            throw uncertain
        }
    }
    if let claim = generation.claim {
        let attrs = reader.attributes(target.element, [kAXPositionAttribute, kAXSizeAttribute])
        guard !CFEqual(target.element, generation.window),
              let bounds = axBounds(attrs[kAXPositionAttribute], attrs[kAXSizeAttribute])
        else { throw HelperError.actionRefused("AX element has no claimed content hit") }
        let point = CGPoint(x: bounds[0] + bounds[2] / 2, y: bounds[1] + bounds[3] / 2)
        do {
            try eventGate.deliver(.element(point, claim, verify: { hit in
                sameWindow() && reader.descends(target.element, from: generation.window) && reader.descends(hit, from: target.element)
            }, write: write))
        } catch is PostAXGuardError where edits != nil {
            throw HelperError.outcomeUnverified
        }
    } else {
        guard !evalWindow.enabled, sameWindow() else { throw HelperError.staleElement }
        try write()
    }
    do {
        guard try checkedAXFrontmost(bundle) == generation.pid else {
            throw HelperError.notPermitted("frontmost app changed during AX action")
        }
    } catch let error as HelperError {
        if edits != nil { throw HelperError.outcomeUnverified }
        throw PostAXGuardError(cause: error)
    }
    if let editReceipt { return editReceipt }
    return valueDiffers ? ["value_differs": true] : [:]
}

private func selfTestCompactRow() {
    // Node -> (role, subrole, children); a static text node's text is "t<node>".
    var tree: [Int: (String, String?, [Int])] = [0: ("AXRow", nil, Array(1...13))]
    for cell in 1...13 { tree[cell] = ("AXCell", nil, []) }
    tree[1] = ("AXCell", nil, [100, 101, 102])
    tree[100] = ("AXStaticText", nil, [])
    tree[101] = ("AXCheckBox", nil, [])
    tree[102] = ("AXButton", nil, [])
    tree[2] = ("AXCell", nil, [200, 202])
    tree[200] = ("AXSecureTextField", nil, [201])
    tree[201] = ("AXStaticText", nil, [])
    tree[202] = ("AXButton", nil, [])
    tree[3] = ("AXCell", nil, [300])
    for node in 300..<310 { tree[node] = ("AXGroup", nil, [node + 100, node + 1]); tree[node + 100] = ("AXStaticText", nil, []) }
    tree[4] = ("AXCell", nil, [500, 501])
    tree[500] = ("AXLink", nil, [])
    tree[501] = ("AXRadioButton", nil, [])
    tree[5] = ("AXCell", nil, [600])
    tree[600] = ("AXStaticText", nil, [])
    let element = AXUIElementCreateSystemWide()
    var read: [Int] = []
    func build(_ ids: inout AXIDCounter) -> (cells: [[String: Any]], partial: Bool) {
        read = []
        return compactRow(0, ids: &ids, inScope: { _ in true }, classify: { node in
            read.append(node)
            return tree[node].map { AXTarget(element: element, role: $0.0, subrole: $0.1) }
        }, text: { node in node == 600 ? String(repeating: "x", count: 50) : "t\(node)" }, control: { _, target, id in
            var cell: [String: Any] = ["role": target.role]
            cell["id"] = id
            return cell
        }, children: { node, limit in
            precondition(node != 200, "read inside a secure field")
            return Array((tree[node]?.2 ?? []).prefix(limit))
        })
    }
    var ids = AXIDCounter()
    let row = build(&ids)
    precondition(row.partial && row.cells.count == 12 && !read.contains(13), "12-cell cap")
    precondition(row.cells[0]["text"] as? String == "t100" && row.cells[0]["role"] as? String == "AXCheckBox"
        && row.cells[0]["id"] as? Int == 1, "one control per cell")
    precondition(row.cells[1]["role"] as? String == "AXSecureTextField" && row.cells[1]["id"] == nil
        && row.cells[1]["text"] == nil && !read.contains(201), "secure descendant has no id and no text")
    precondition(read.filter { (300..<500).contains($0) }.count == 6
        && row.cells[2]["text"] as? String == "t400 t401 t402", "6-descendant cap, depth first")
    precondition(row.cells[3]["role"] as? String == "AXLink" && row.cells[3]["id"] as? Int == 2 && ids.last == 2)
    precondition((row.cells[4]["text"] as? String)?.count == 40, "cell text cap")
    // The counter stops at 999: the control past it is listed without an id and the row is partial.
    while ids.last < 998 { _ = ids.next() }
    let exhausted = build(&ids)
    precondition(exhausted.cells[0]["id"] as? Int == 999 && exhausted.cells[3]["id"] == nil
        && exhausted.cells[3]["role"] as? String == "AXLink" && ids.exhausted && ids.next() == nil, "id counter <= 999")
}

private func selfTestExactEdit() throws {
    let original = "private: ab ab 😀\r\nend\rX\r\n"
    typealias Row = (String, [[String: Any]], String?, String?)
    let rows: [Row] = [
        ("replace, delete, append", [["old": "ab", "new": "xyz", "occurrence": 2],
            ["old": "😀", "new": ""], ["append": "z\n", "require_suffix": "end\rX\r\n"]],
            "private: ab xyz \r\nend\rX\r\nz\n", nil),
        ("ambiguous", [["old": "ab", "new": "z"]], nil, "text occurs 2 times"),
        ("explicit occurrence", [["old": "ab", "new": "z", "occurrence": 2]], "private: ab z 😀\r\nend\rX\r\n", nil),
        ("overlapping anchor ambiguous", [["old": "aa", "new": "z"]], nil, "text occurs 2 times"),
        ("overlapping anchor occurrence", [["old": "aa", "new": "z", "occurrence": 2]], "az", nil),
        ("missing", [["old": "missing", "new": "z"]], nil, "text not found"),
        ("overlap", [["old": "private", "new": "z"], ["old": "ivate:", "new": "q"]], nil, "ranges overlap"),
        ("suffix", [["append": "x", "require_suffix": "end\n"]], nil, "required suffix"),
        ("duplicate", [["append": "x"], ["append": "x"]], nil, "duplicate edit operation"),
        ("write failure", [["append": "x"]], nil, "outcome unverified"),
        ("readback mismatch", [["append": "é"]], original + "e\u{301}", "outcome unverified"),
        ("stale generation", [["append": "x"]], nil, "stale element"),
        ("stale window", [["append": "x"]], nil, "stale element"),
        ("secure role", [["append": "x"]], nil, "stale element"),
        ("oversize input", [["append": String(repeating: "é", count: 8_193)]], nil, "up to 16384"),
        ("oversize output", [["append": "x"]], nil, "result must fit"),
    ]
    for (name, raw, expected, error) in rows {
        let source: String
        switch name {
        case "oversize output": source = String(repeating: "x", count: axReadMaxBytes)
        case "overlapping anchor ambiguous", "overlapping anchor occurrence": source = "aaa"
        default: source = original
        }
        var value = source
        var calls: [String] = []
        do {
            let element = AXUIElementCreateSystemWide()
            let target = AXTarget(element: element, role: "AXTextArea", subrole: nil)
            latestAXGeneration = AXGeneration(pid: 1, window: element, claim: nil, targets: ["observed": target])
            defer { invalidateAXGeneration() }
            let receipt = try performExactEdit(AXTextEdit.parse(raw), read: { calls.append("read"); return value }, beforeWrite: {
                if name == "stale generation" {
                    invalidateAXGeneration()
                }
                let (_, current) = try observedAXTarget("observed", pid: 1)
                try requireAXTextScope(current, inWindow: { name != "stale window" }, classify: {
                    name == "secure role" ? AXTarget(element: element, role: "AXTextArea", subrole: "AXSecureTextField") : target
                })
            }, write: {
                calls.append("write")
                if name == "write failure" { throw HelperError.outcomeUnverified }
                value = $0
            }, readback: {
                calls.append("readback")
                return name == "readback mismatch" ? expected! : value
            })
            precondition(error == nil && value.utf8.elementsEqual(expected!.utf8), name)
            precondition(receipt["changed_operations"] as? Int == raw.count, name)
            precondition(receipt["final_chars"] as? Int == expected!.unicodeScalars.count, name)
            precondition(receipt["final_lines"] as? Int == (raw.count == 3 ? 3 : expected == "az" ? 1 : 2), name)
            precondition((receipt["revision"] as? String)?.count == 64, name)
            precondition(calls == ["read", "write", "readback"], name)
        } catch let failure as HelperError {
            precondition(error.map { failure.message.contains($0) } == true, name)
            if name == "readback mismatch" {
                precondition(calls == ["read", "write", "readback"], name)
            } else if name == "write failure" {
                precondition(calls == ["read", "write"], name)
            } else {
                precondition(value == source && !calls.contains("write"), name)
            }
        }
    }
}

func selfTestAXSnapshot() {
    var visited = 0
    precondition(walkAX(0, withinBudget: { true }, inScope: { _ in true }, classify: { $0 },
        readDetails: { _, _ in visited += 1; return true },
        children: { node, limit in node == 0 ? Array(1...limit) : [] }))
    precondition(visited == 300)
    visited = 0
    precondition(walkAX(0, withinBudget: { true }, inScope: { _ in true }, classify: { $0 },
        readDetails: { _, _ in visited += 1; return true },
        children: { node, _ in [node + 1] }))
    precondition(visited == 13)
    visited = 0
    precondition(walkAX(0, withinBudget: { visited < 2 }, inScope: { _ in true }, classify: { $0 },
        readDetails: { _, _ in visited += 1; return true },
        children: { node, _ in [node + 1] }))
    precondition(visited == 2)
    precondition(!walkAX(0, withinBudget: { true }, inScope: { _ in true }, classify: { $0 }, readDetails: { _, _ in false },
        children: { _, _ in preconditionFailure("visited secure descendants") }))
    let phases = ["classify", "details/value", "children"]
    for readsBeforeMove in 0...phases.count {
        var reads: [String] = []
        var visitedSibling = false
        func read(_ node: Int, _ phase: String) {
            if node == 1 { reads.append(phase) }
            if node == 2 { visitedSibling = true }
        }
        // Node 1 is queued by the root, then changes windows after the selected number of reads.
        _ = walkAX(0, withinBudget: { true }, inScope: { $0 != 1 || reads.count < readsBeforeMove },
            classify: { read($0, phases[0]); return $0 }, readDetails: { node, _ in read(node, phases[1]); return true },
            children: { node, _ in read(node, phases[2]); return node == 0 ? [1, 2] : [] })
        guard reads == Array(phases.prefix(readsBeforeMove)), visitedSibling else {
            FileHandle.standardError.write(Data("scoped AX walk read outside the claim after \(readsBeforeMove) reads: \(reads)\n".utf8))
            exit(1)
        }
    }
    selfTestCompactRow()
    precondition(axText(String(repeating: "🙂", count: 121))?.utf8.count == 480)
    precondition(secureRole("AXTextField", "AXSecureTextField") && secureRole("AXSecureTextField", nil))
    precondition(!readableSubrole(nil))
    let element = AXUIElementCreateSystemWide()
    func live(_ role: String, _ subrole: String?) -> AXTarget { AXTarget(element: element, role: role, subrole: subrole) }
    precondition(axTextReadable("AXTextArea", nil, live: live("AXTextArea", nil)))
    precondition(axTextReadable("AXStaticText", nil, live: live("AXStaticText", nil)))
    precondition(!axTextReadable("AXTextField", nil, live: live("AXTextField", "AXSecureTextField")))
    precondition(!axTextReadable("AXTextField", nil, live: live("AXSecureTextField", nil)))
    precondition(!axTextReadable("AXTextArea", nil, live: live("AXStaticText", nil)))
    precondition(!axTextReadable("AXButton", nil, live: live("AXButton", nil)))
    precondition(!axTextReadable("AXTextArea", nil, live: nil))
    var missing = AXError.attributeUnsupported
    precondition(readableSubrole(AXValueCreate(.axError, &missing)))
    func refusal(_ text: String, _ anchor: String, _ occurrence: Int?) -> String? {
        do { _ = try anchorRange(text, anchor, occurrence: occurrence); return nil }
        catch HelperError.actionRefused(let message) { return message }
        catch { return nil }
    }
    precondition(refusal("abc", "x", nil)?.hasPrefix("text not found") == true)
    precondition(refusal("ab ab", "ab", nil)?.hasPrefix("text occurs 2 times") == true)
    precondition(try! anchorRange("ab ab", "ab", occurrence: 2) == NSRange(location: 3, length: 2))
    precondition(refusal("ab ab", "ab", 3)?.hasPrefix("text occurs 2 times") == true)
    precondition(try! anchorRange("aaa", "aa", occurrence: nil) == NSRange(location: 0, length: 2))
    precondition(refusal("aaa", "aa", 2) != nil)
    precondition(try! anchorRange("🙂 Status: draft", "Status: draft", occurrence: nil) == NSRange(location: 3, length: 13))
    precondition(try! anchorRange("a\r\nEnd of notes\r\nx", "End of notes\r\n", occurrence: nil) == NSRange(location: 3, length: 14))
    precondition(try! anchorRange("a\r\nb", "\n", occurrence: nil) == NSRange(location: 2, length: 1))
    try! selfTestExactEdit()
    print("AX snapshot self-test ok")
}
