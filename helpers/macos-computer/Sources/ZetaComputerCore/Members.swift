import Foundation

/// The computer members and their ladder (design §6): R1 Accessibility where the table has
/// a route, else R2 pid-routed events, else a typed failure.
extension Engine {
    /// Sends events one at a time, checking the cancel flag and the stop file before each
    /// (review A1).
    func send(_ events: [InputEvent], _ action: Action, _ state: Op) throws {
        for event in events {
            if let cancelled = state.token.cancellation { throw cancelled }
            try checkStopped()
            guard platform.post(event, route: action.route) else {
                throw HelperFailure(.unsupported, "the event transport refused the event")
            }
            locked { ledger.record(event, route: action.route) }
            state.sent += 1
        }
    }

    func ax(_ intent: AXIntent, _ action: Action, _ state: Op) throws -> String? {
        if let cancelled = state.token.cancellation { throw cancelled }
        try checkStopped()
        switch platform.accessibility(intent, route: action.route) {
        case .done(let verified):
            state.sent += 1
            return verified ? "OK" : Engine.unverified
        case .notApplicable: return nil
        case .secureField: throw HelperFailure(.hardDenied, "the element is a secure text field")
        case .outsideTarget: throw HelperFailure(.hardDenied, "the element is outside the target window")
        }
    }

    static let unverified = "OK (delivered, not verified; take a screenshot)"

    func localPoint(_ args: Args, _ action: Action, _ key: String = "") throws -> Point {
        let local = try args.point(key)
        if let failure = Geometry.checkInside(local, record: action.record) { throw failure }
        return local
    }

    func checkHit(_ global: Point, _ action: Action) throws {
        if let failure = Geometry.checkHit(global, hitSet: action.gate.hitSet, windows: action.gate.windows) { throw failure }
    }

    // MARK: - members

    func pointer(_ args: Args, _ action: Action, _ state: Op) throws -> String {
        let kind = try args.string("action")
        let flags = try Modifiers.parse(args.strings("modifiers"))
        switch kind {
        case "click":
            let button = MouseButton(rawValue: args.optionalString("button") ?? "left") ?? .left
            let clicks = max(1, min(3, args.optionalInt("clicks") ?? 1))
            let local = try localPoint(args, action)
            let at = action.global(local)
            try checkHit(at, action)
            updateLease(state) { $0.pointer = local }
            if flags.isEmpty, button == .left, clicks == 1, let effect = try ax(.press(at: at), action, state) { return effect }
            if flags.isEmpty, button == .right, clicks == 1, let effect = try ax(.showMenu(at: at), action, state) { return effect }
            if flags.isEmpty, button == .left, clicks == 3, let effect = try ax(.selectLine(at: at), action, state) { return effect }
            var events: [InputEvent] = [.mouseMove(at: at)]
            for n in 1...clicks {
                events.append(.mouseDown(button, at: at, clicks: n, flags: flags))
                events.append(.mouseUp(button, at: at, clicks: n, flags: flags))
            }
            try send(events, action, state)
        case "move":
            let local = try localPoint(args, action)
            let at = action.global(local)
            try checkHit(at, action)
            updateLease(state) { $0.pointer = local }
            try send([.mouseMove(at: at)], action, state)
        case "down", "up":
            guard let local = action.pointer else { throw HelperFailure(.badRequest, "take a screenshot first") }
            let at = action.global(local)
            let held = locked { ledger.isHeld(.left) }
            if kind == "down" {
                if held { throw HelperFailure(.badRequest, "the left button is already down") }
                try checkHit(at, action)
                try send([.mouseDown(.left, at: at, clicks: 1, flags: flags)], action, state)
            } else {
                if !held { throw HelperFailure(.badRequest, "the left button is not down") }
                try send([.mouseUp(.left, at: at, clicks: 1, flags: flags)], action, state)
            }
        case "drag":
            let path = try args.points("path")
            guard path.count >= 2 else { throw HelperFailure(.badRequest, "a drag needs at least two points") }
            for local in path { if let failure = Geometry.checkInside(local, record: action.record) { throw failure } }
            let start = action.global(path[0])
            try checkHit(start, action)
            var events: [InputEvent] = [.mouseMove(at: start), .mouseDown(.left, at: start, clicks: 1, flags: flags)]
            for (a, b) in zip(path, path.dropFirst()) {
                for step in 1...Engine.dragSamples {
                    let t = Double(step) / Double(Engine.dragSamples)
                    let local = Point(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
                    events.append(.mouseDrag(.left, at: action.global(local), flags: flags))
                }
            }
            events.append(.mouseUp(.left, at: action.global(path[path.count - 1]), clicks: 1, flags: flags))
            updateLease(state) { $0.pointer = path[path.count - 1] }
            try send(events, action, state)
        default:
            throw HelperFailure(.badRequest, "unknown pointer action: \(kind)")
        }
        return Engine.unverified
    }

    static let dragSamples = 10

    func scroll(_ args: Args, _ action: Action, _ state: Op) throws -> String {
        let local = try localPoint(args, action)
        let at = action.global(local)
        try checkHit(at, action)
        let dx = args.optionalInt("dx") ?? 0, dy = args.optionalInt("dy") ?? 0
        let flags = try Modifiers.parse(args.strings("modifiers"))
        updateLease(state) { $0.pointer = local }
        if action.route.transport == .appKit {
            try send([.mouseMove(at: at), .scroll(dx: dx, dy: dy, at: at, flags: flags)], action, state)
            return Engine.unverified
        }
        if flags.isEmpty, let effect = try ax(.scroll(at: at, dx: dx, dy: dy), action, state) { return effect }
        throw HelperFailure(.unsupported, "this app has no background scroll route here")
    }

    func requireKeyWindow(_ action: Action, _ state: Op, _ what: String) throws {
        if let cancelled = state.token.cancellation { throw cancelled }
        guard platform.keyWindowProof(route: action.route) else {
            throw HelperFailure(.needsForeground, "\(what) needs the target to be the key window, which could not be proved")
        }
    }

    func type(_ text: String, _ action: Action, _ state: Op) throws -> String {
        var verified = true
        for (index, segment) in TypePlan.segments(text).enumerated() {
            do {
                switch segment {
                case .text(let chunk):
                    if let effect = try ax(.setText(chunk), action, state) {
                        verified = verified && effect == "OK"
                        continue
                    }
                    try requireKeyWindow(action, state, "typing")
                    try send(chunk.map { .text(String($0)) }, action, state)
                    verified = false
                case .returnKey, .tab:
                    let code = segment == .tab ? Keys.tabKey : Keys.returnKey
                    try requireKeyWindow(action, state, segment == .tab ? "Tab" : "Return")
                    try send([.keyDown(code, flags: []), .keyUp(code, flags: [])], action, state)
                    verified = false
                }
            } catch var failure as HelperFailure {
                if failure.kind == .needsForeground || failure.kind == .hardDenied {
                    failure = HelperFailure(failure.kind, "\(failure.message) (segment \(index) of the text)")
                }
                throw failure
            }
        }
        return verified ? "OK" : Engine.unverified
    }

    func key(_ args: Args, _ action: Action, _ state: Op) throws -> String {
        let combo = try Keys.parse(args.string("key"))
        if Keys.isSystemCombo(combo) {
            throw HelperFailure(.needsForeground, "\(try args.string("key")) is a system shortcut that only real input can do")
        }
        let count = max(1, min(100, args.optionalInt("repeat") ?? 1))
        var effect: String?
        for _ in 0..<count {
            if combo.flags.contains(.command) {
                effect = try ax(.menuKey(combo), action, state)
            } else if combo.flags.isEmpty, ["return", "enter", "escape", "esc"].contains(combo.name) {
                effect = try ax(.dialogKey(combo), action, state)
            }
            if effect == nil {
                try requireKeyWindow(action, state, "a key press")
                try send([.keyDown(combo.code, flags: combo.flags), .keyUp(combo.code, flags: combo.flags)], action, state)
            }
        }
        return effect ?? Engine.unverified
    }

    static let maxHold: Double = 300

    func holdKey(_ args: Args, _ action: Action, _ state: Op) throws -> String {
        let combo = try Keys.parse(args.string("key"))
        if Keys.isSystemCombo(combo) { throw HelperFailure(.needsForeground, "a system shortcut cannot be held") }
        let seconds = min(Engine.maxHold, max(0, args.optionalDouble("seconds") ?? 0))
        try requireKeyWindow(action, state, "holding a key")
        try send([.keyDown(combo.code, flags: combo.flags)], action, state)
        // the stop file can appear at any time: look at it four times a second
        var left = seconds
        while left > 0 {
            if let cancelled = state.token.wait(min(left, 0.25)) { throw cancelled }
            try checkStopped()
            left -= 0.25
        }
        try send([.keyUp(combo.code, flags: combo.flags)], action, state)
        return Engine.unverified
    }
}

/// Typed access to request fields.
struct Args {
    let raw: [String: Any]
    init(_ raw: [String: Any]) { self.raw = raw }

    func string(_ key: String) throws -> String {
        guard let value = raw[key] as? String, !value.isEmpty else { throw HelperFailure(.badRequest, "missing \(key)") }
        return value
    }

    func optionalString(_ key: String) -> String? { raw[key] as? String }
    func optionalDouble(_ key: String) -> Double? { (raw[key] as? NSNumber)?.doubleValue }
    func optionalInt(_ key: String) -> Int? { (raw[key] as? NSNumber)?.intValue }

    func strings(_ key: String) throws -> [String] {
        guard let value = raw[key] else { return [] }
        guard let list = value as? [String] else { throw HelperFailure(.badRequest, "\(key) must be a list of strings") }
        return list
    }

    func point(_ prefix: String = "") throws -> Point {
        guard let x = optionalDouble(prefix + "x"), let y = optionalDouble(prefix + "y"), x.isFinite, y.isFinite else {
            throw HelperFailure(.badRequest, "missing point")
        }
        return Point(x, y)
    }

    func points(_ key: String) throws -> [Point] {
        guard let list = raw[key] as? [[Any]] else { throw HelperFailure(.badRequest, "\(key) must be a list of [x, y]") }
        return try list.map { pair in
            guard pair.count == 2, let x = (pair[0] as? NSNumber)?.doubleValue, let y = (pair[1] as? NSNumber)?.doubleValue
            else { throw HelperFailure(.badRequest, "\(key) must be a list of [x, y]") }
            return Point(x, y)
        }
    }
}
