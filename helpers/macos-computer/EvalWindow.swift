// Eval-only AX operations. They never send Apple Events or post keyboard/mouse input.
import AppKit
import ApplicationServices

final class EvalWindow {
    private var claimed: AXUIElement?
    private var bundleID = ""
    private var marker = ""
    private var documentRoot = ""
    private var before: [AXUIElement] = []

    private func attr<T>(_ element: AXUIElement, _ name: String) -> T? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else { return nil }
        return value as? T
    }

    private func application() throws -> AXUIElement? {
        let matches = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
        guard matches.count <= 1 else { throw refused("multiple instances of fixture app") }
        guard let process = matches.first else { return nil }
        let app = AXUIElementCreateApplication(process.processIdentifier)
        AXUIElementSetMessagingTimeout(app, 1)
        return app
    }

    private func windows() throws -> [AXUIElement] {
        guard let app = try application() else { return [] }
        guard let windows: [AXUIElement] = attr(app, kAXWindowsAttribute) else {
            throw refused("could not enumerate fixture app windows")
        }
        return windows
    }

    private func refused(_ reason: String) -> HelperError { .notPermitted(reason) }

    private func matches(_ window: AXUIElement) -> Bool {
        if bundleID == "com.apple.TextEdit" {
            let item: String = attr(window, kAXDocumentAttribute) ?? ""
            guard let url = URL(string: item), url.isFileURL else { return false }
            return url.standardizedFileURL.path.hasPrefix(documentRoot)
        }
        let title: String = attr(window, kAXTitleAttribute) ?? ""
        return title == marker
    }

    private func claim() throws -> AXUIElement? {
        if let claimed { return claimed }
        guard !bundleID.isEmpty else { return nil }
        let candidates = try windows().filter { window in
            !before.contains(where: { CFEqual($0, window) }) && matches(window)
        }
        guard candidates.count <= 1 else { throw refused("ambiguous fixture window") }
        claimed = candidates.first
        return claimed
    }

    private func sheets(_ window: AXUIElement) -> [AXUIElement] {
        let children: [AXUIElement] = attr(window, kAXChildrenAttribute) ?? []
        return children.filter { (attr($0, kAXRoleAttribute) as String?) == "AXSheet" }
    }

    private func close(_ window: AXUIElement) throws {
        if let sheet = sheets(window).first {
            guard bundleID == "com.apple.TextEdit" else { throw refused("unexpected fixture dialog") }
            let controls: [AXUIElement] = attr(sheet, kAXChildrenAttribute) ?? []
            guard let discard = controls.first(where: {
                let role: String? = attr($0, kAXRoleAttribute)
                let title: String = attr($0, kAXTitleAttribute) ?? ""
                return role == "AXButton" && ["Don’t Save", "Don't Save"].contains(title)
            }), AXUIElementPerformAction(discard, kAXPressAction as CFString) == .success else {
                throw refused("unexpected dialog on the owned TextEdit document; refusing to save")
            }
        } else {
            guard let button: AXUIElement = attr(window, kAXCloseButtonAttribute),
                  AXUIElementPerformAction(button, kAXPressAction as CFString) == .success else {
                throw refused("could not close fixture window via Accessibility")
            }
        }
    }

    private func bounds(_ window: AXUIElement) throws -> [Int] {
        guard let pos: AXValue = attr(window, kAXPositionAttribute),
              let size: AXValue = attr(window, kAXSizeAttribute) else { throw refused("fixture window has no bounds") }
        var point = CGPoint.zero
        var dim = CGSize.zero
        guard AXValueGetValue(pos, .cgPoint, &point), AXValueGetValue(size, .cgSize, &dim) else {
            throw refused("invalid fixture window bounds")
        }
        return [Int(point.x), Int(point.y), Int(point.x + dim.width), Int(point.y + dim.height)]
    }

    func run(_ op: String, _ req: [String: Any]) throws -> [String: Any] {
        guard CommandLine.arguments.contains("--eval-window-control") else { throw refused("eval window control disabled") }
        try guardSafety()
        guard AXIsProcessTrusted() else { throw refused("Accessibility permission is required") }
        switch op {
        case "eval_prepare_window":
            guard claimed == nil, let bundle = req["bundle"] as? String,
                  ["com.apple.Safari", "com.apple.TextEdit", "com.apple.finder"].contains(bundle),
                  let title = req["marker"] as? String, !title.isEmpty,
                  let root = req["document_root"] as? String else { throw refused("invalid fixture window request") }
            bundleID = bundle
            marker = title
            documentRoot = root
            before = try windows()
            // LaunchServices may reuse a Safari or Finder window instead of opening a new one.
            if bundle != "com.apple.TextEdit" && !before.isEmpty {
                bundleID = ""
                throw refused("close existing \(bundle) windows before running this task")
            }
            return [:]
        case "eval_claim_window":
            return ["claimed": try claim() != nil]
        case "eval_window_bounds":
            guard let window = claimed, matches(window),
                  let app = try application(),
                  let focused: AXUIElement = attr(app, kAXFocusedWindowAttribute), CFEqual(window, focused),
                  frontmostBundleID() == bundleID else { throw refused("left the owned fixture window") }
            return ["bounds": try bounds(window), "sheet": !sheets(window).isEmpty]
        case "eval_close_window":
            guard let window = try claim() else { return ["closed": true] }
            if try windows().contains(where: { CFEqual($0, window) }) {
                try close(window)
            }
            return ["closed": try !windows().contains(where: { CFEqual($0, window) })]
        default:
            throw refused("unknown eval window operation")
        }
    }
}
