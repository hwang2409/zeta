import Foundation

/// The helper's whole policy and protocol (design r3). One instance per helper process.
///
/// Threads: `handle` for lease ops runs on one serial action queue; `status`, `stop`,
/// `start`, and `release_all` (`isAlwaysServed`) run on the socket queue at any time, also
/// while an op runs. All state is behind `lock`; slow platform calls run outside it.
public final class Engine {
    let platform: Platform
    private let lock = NSLock()

    private var lease: Lease?
    var ledger = HeldLedger()
    private var inFlight: CancelToken?
    private var denyTable: (time: Double, table: [ProcInfo])?

    /// One client at a time holds the desktop; its pin and last capture live here.
    struct Lease {
        let id: String
        let connection: Int
        let session: String
        var pin: Pin?
        var record: CaptureRecord?
        var pointer: Point?
        var title: String?
    }

    public init(platform: Platform) { self.platform = platform }

    public static func isAlwaysServed(_ op: String) -> Bool {
        ["status", "stop", "start", "release_all"].contains(op)
    }

    static let stoppedFailure = HelperFailure(.killed, "computer use is stopped; run zeta computer start to resume")

    func locked<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock(); defer { lock.unlock() }
        return try body()
    }

    // MARK: - entry points

    /// Handles one decoded request and returns the reply object. Replies echo `id`.
    public func handle(_ request: [String: Any], connection: Int) -> [String: Any] {
        let id = request["id"] ?? NSNull()
        let args = Args(request)
        do {
            var reply = try dispatch(args.string("op"), args, connection: connection)
            reply["id"] = id
            reply["ok"] = true
            return reply
        } catch let failure as HelperFailure {
            return Engine.failureReply(id: id, failure)
        } catch {
            return Engine.failureReply(id: id, HelperFailure(.internal, "\(error)"))
        }
    }

    public static func failureReply(id: Any, _ failure: HelperFailure) -> [String: Any] {
        ["id": id, "ok": false, "kind": failure.kind.rawValue, "message": failure.message, "completed": failure.completed]
    }

    /// A closed socket aborts its op, releases held input, and closes its lease.
    public func connectionClosed(_ connection: Int) {
        let releases: [(InputEvent, Route)] = locked {
            guard lease?.connection == connection else { return [] }
            lease = nil
            return cancelOrDrain(HelperFailure(.aborted, "the connection closed"))
        }
        postReleases(releases)
    }

    // MARK: - dispatch

    private func dispatch(_ op: String, _ args: Args, connection: Int) throws -> [String: Any] {
        switch op {
        case "status": return status()
        case "stop": return stop()
        case "start":
            platform.setStopped(false)
            return [:]
        case "release_all": return releaseAll()
        case "open_lease": return try openLease(args.string("session_id"), connection: connection)
        case "close_lease":
            let releases: [(InputEvent, Route)] = locked {
                guard lease?.connection == connection else { return [] }
                lease = nil
                return cancelOrDrain(HelperFailure(.aborted, "the lease closed"))
            }
            postReleases(releases)
            return [:]
        case "targets", "select", "launch", "capture", "cursor_position", "pointer", "scroll", "type", "key", "hold_key":
            return try leaseOp(op, args, connection: connection)
        default:
            throw HelperFailure(.badRequest, "unknown op: \(op)")
        }
    }

    private func status() -> [String: Any] {
        let session = platform.session()
        let stopped = platform.isStopped()
        return locked {
            [
                "stopped": stopped,
                "lease": lease.map { ["id": $0.id, "session_id": $0.session] as [String: Any] } ?? NSNull(),
                "busy": inFlight != nil,
                "locked": session.locked,
                "secure_input": session.secureInputPID.map { Int($0) } ?? NSNull(),
                "accessibility": session.accessibilityTrusted,
                "screen_recording": session.screenCapturePermitted,
            ]
        }
    }

    /// The kill switch: writes the stop file and stops the in-flight op at its next event.
    /// Anyone, the agent included, may clear it with `start`.
    private func stop() -> [String: Any] {
        platform.setStopped(true)
        postReleases(locked { cancelOrDrain(Engine.stoppedFailure) })
        return [:]
    }

    private func releaseAll() -> [String: Any] {
        postReleases(locked { cancelOrDrain(HelperFailure(.aborted, "aborted")) })
        return [:]
    }

    private func openLease(_ session: String, connection: Int) throws -> [String: Any] {
        try locked {
            if let lease { throw HelperFailure(.notAllowed, "busy (lease held by \(lease.session))") }
            let id = UUID().uuidString
            lease = Lease(id: id, connection: connection, session: session)
            return ["lease_id": id]
        }
    }

    // MARK: - cancel (call with lock held)

    /// Cancels the in-flight op (it releases its own input at the next event boundary), or
    /// drains the ledger now when no op runs.
    private func cancelOrDrain(_ failure: HelperFailure) -> [(InputEvent, Route)] {
        if let inFlight {
            inFlight.cancel(failure)
            return []
        }
        return ledger.drain()
    }

    func postReleases(_ releases: [(InputEvent, Route)]) {
        for (event, route) in releases { _ = platform.post(event, route: route) }
    }

    // MARK: - lease ops

    /// State of one running op.
    final class Op {
        let token = CancelToken()
        let connection: Int
        let leaseID: String
        var sent = 0
        init(connection: Int, leaseID: String) { self.connection = connection; self.leaseID = leaseID }
    }

    private func leaseOp(_ op: String, _ args: Args, connection: Int) throws -> [String: Any] {
        let (state, current) = try locked { () throws -> (Op, Lease) in
            guard let lease, lease.connection == connection else {
                throw HelperFailure(.notAllowed, "no lease; open one first")
            }
            if inFlight != nil { throw HelperFailure(.notAllowed, "busy (another op is running)") }
            let state = Op(connection: connection, leaseID: lease.id)
            inFlight = state.token
            return (state, lease)
        }
        var reply: [String: Any] = [:]
        var failure: HelperFailure?
        do {
            reply = try run(op, args, state, current)
            if let cancelled = state.token.cancellation { throw cancelled }
        } catch let error as HelperFailure {
            failure = error
        } catch {
            failure = HelperFailure(.internal, "\(error)")
        }
        let (releases, cancelled): ([(InputEvent, Route)], HelperFailure?) = locked {
            inFlight = nil
            let cancelled = state.token.cancellation
            guard failure != nil || cancelled != nil else { return ([], nil) }
            return (ledger.drain(), cancelled)
        }
        postReleases(releases)
        if var failure = failure ?? cancelled {
            if let cancelled, failure.kind != cancelled.kind { failure = cancelled }
            failure.completed = failure.completed || state.sent > 0
            throw failure
        }
        return reply
    }

    func updateLease(_ state: Op, _ body: (inout Lease) -> Void) {
        locked {
            guard var current = lease, current.id == state.leaseID else { return }
            body(&current)
            lease = current
        }
    }

    private func run(_ op: String, _ args: Args, _ state: Op, _ lease: Lease) throws -> [String: Any] {
        switch op {
        case "targets": return try targets(lease)
        case "select": return try select(args, state, lease)
        case "launch": return try launch(args.string("bundle_id"), state)
        default: break
        }
        let ctx = try gate(lease, state)
        switch op {
        case "capture": return try capture(ctx, state)
        case "cursor_position":
            guard let pointer = lease.pointer, lease.record != nil else {
                throw HelperFailure(.badRequest, "take a screenshot first")
            }
            return ["target": ctx.pin.target, "x": pointer.x, "y": pointer.y]
        default: break
        }
        let action = try actionContext(ctx, lease)
        let effect: String
        switch op {
        case "pointer": effect = try pointer(args, action, state)
        case "scroll": effect = try scroll(args, action, state)
        case "type": effect = try type(args.string("text"), action, state)
        case "key": effect = try key(args, action, state)
        case "hold_key": effect = try holdKey(args, action, state)
        default: throw HelperFailure(.badRequest, "unknown op: \(op)")
        }
        var reply: [String: Any] = ["effect": effect]
        if let title = platform.title(pid: ctx.pin.app.pid, window: ctx.pin.windowID), title != lease.title {
            reply["effect"] = "\(effect); window title is now \"\(title)\""
            updateLease(state) { $0.title = title }
        }
        return reply
    }

    // MARK: - targets, select, launch

    private func processTable() -> [ProcInfo] {
        let now = platform.now()
        if let cached = locked({ denyTable }), now - cached.time < 1 { return cached.table }
        let table = platform.processTable()
        locked { denyTable = (now, table) }
        return table
    }

    private func targets(_ lease: Lease) throws -> [String: Any] {
        let table = processTable()
        let windows = platform.windows()
        let apps = platform.runningApps().filter { HardDeny.reason(for: $0, table: table) == nil }
        let rows: [[String: Any]] = apps.map { app in
            let own = windows.filter { $0.pid == app.pid && $0.layer == 0 }
            return ["bundle_id": app.bundleID, "pid": Int(app.pid), "windows": own.map { window in
                ["id": Int(window.id), "title": platform.title(pid: app.pid, window: window.id) ?? ""] as [String: Any]
            }]
        }
        return ["targets": rows]
    }

    /// Rule 1 from the bundle id string alone: no platform call.
    private func checkBundle(_ bundleID: String) throws {
        guard HardDeny.isBundleID(bundleID) else { throw HelperFailure(.badRequest, "not a bundle id: \(bundleID)") }
        if let reason = HardDeny.staticOwner(bundleID: bundleID) {
            throw HelperFailure(.hardDenied, "\(bundleID) is never allowed (\(reason))")
        }
    }

    private func checkTree(_ app: AppInfo) throws {
        if let reason = HardDeny.reason(for: app, table: processTable()) {
            throw HelperFailure(.hardDenied, "\(app.bundleID) is never allowed (\(reason))")
        }
    }

    private func select(_ args: Args, _ state: Op, _ lease: Lease) throws -> [String: Any] {
        let bundleID = try args.string("bundle_id")
        try checkBundle(bundleID)
        guard let app = platform.runningApps().first(where: { HardDeny.normalizeBundleID($0.bundleID) == HardDeny.normalizeBundleID(bundleID) }) else {
            throw HelperFailure(.notAllowed, "\(bundleID) is not running; launch it first")
        }
        try checkTree(app)
        let windows = platform.windows()
        let window: WindowInfo?
        if let wanted = args.optionalString("window_title") {
            window = windows.first { $0.pid == app.pid && $0.layer == 0 && platform.title(pid: app.pid, window: $0.id) == wanted }
        } else {
            let (focused, main) = platform.focusedWindows(pid: app.pid)
            window = Geometry.targetWindow(pid: app.pid, focused: focused, main: main, windows: windows)
        }
        guard let window else { throw HelperFailure(.unsupported, "\(bundleID) has no on-screen window") }
        let preexisting = Set(windows.filter { $0.pid == app.pid && $0.layer > 0 }.map(\.id))
        let pin = Pin(app: app, windowID: window.id, preexisting: preexisting)
        let title = platform.title(pid: app.pid, window: window.id)
        updateLease(state) {
            $0.pin = pin; $0.record = nil; $0.pointer = nil; $0.title = title
        }
        return ["target": pin.target, "title": title ?? ""]
    }

    /// Launches without activation. An app that brings itself forward anyway is allowed.
    private func launch(_ bundleID: String, _ state: Op) throws -> [String: Any] {
        try checkBundle(bundleID)
        try checkStopped()
        let app = try platform.launch(bundleID: bundleID)
        state.sent += 1
        try checkTree(app)
        return ["bundle_id": app.bundleID, "pid": Int(app.pid)]
    }

    func checkStopped() throws {
        if platform.isStopped() { throw Engine.stoppedFailure }
    }

    // MARK: - gates

    struct Gate {
        let pin: Pin
        let app: AppInfo
        let windows: [WindowInfo]
        let hitSet: [WindowInfo]
        let pinned: WindowInfo
    }

    /// The checks every capture and action passes, in order: stop switch, pin, hard deny,
    /// lock, secure input, live target.
    private func gate(_ lease: Lease, _ state: Op) throws -> Gate {
        try checkStopped()
        guard let pin = lease.pin else { throw HelperFailure(.notAllowed, "no target selected; use computer_target select") }
        try checkTree(pin.app)
        let windows = platform.windows()
        let session = platform.session()
        if session.locked { throw HelperFailure(.locked, "the screen is locked") }
        if let owner = session.secureInputPID {
            throw HelperFailure(.secureInput, "secure input is on (owner pid \(owner))")
        }
        guard let app = platform.runningApps().first(where: { $0.pid == pin.app.pid }),
              app.startTime == pin.app.startTime,
              let pinned = windows.first(where: { $0.id == pin.windowID && $0.pid == pin.app.pid })
        else { throw HelperFailure(.stale, "the target window is gone; select it again") }
        let hitSet = Geometry.hitSet(pin: pin, sheets: platform.sheets(pid: pin.app.pid, window: pin.windowID), windows: windows)
        return Gate(pin: pin, app: app, windows: windows, hitSet: hitSet, pinned: pinned)
    }

    private func capture(_ ctx: Gate, _ state: Op) throws -> [String: Any] {
        guard platform.session().screenCapturePermitted else {
            throw HelperFailure(.notPermitted, "Screen Recording is not granted; run zeta computer setup")
        }
        guard let display = platform.display(containing: ctx.pinned.bounds) else {
            throw HelperFailure(.unsupported, "the target window is not on a display")
        }
        let rect = Geometry.captureRect(hitSet: ctx.hitSet, display: display.bounds)
        guard !rect.isEmpty else { throw HelperFailure(.unsupported, "the target window is off screen") }
        let image = try platform.capture(windows: ctx.hitSet.map(\.id), rect: rect, scale: display.scale)
        let record = CaptureRecord(
            pin: ctx.pin, windowSize: Point(ctx.pinned.bounds.width, ctx.pinned.bounds.height),
            offset: Point(rect.x - ctx.pinned.bounds.x, rect.y - ctx.pinned.bounds.y),
            size: Point(rect.width, rect.height))
        let title = platform.title(pid: ctx.pin.app.pid, window: ctx.pin.windowID)
        updateLease(state) {
            $0.record = record; $0.title = title
            if $0.pointer == nil { $0.pointer = Point(rect.width / 2, rect.height / 2) }
        }
        return ["png_base64": image.pngBase64, "width": image.width, "height": image.height,
                "scale": display.scale, "origin_x": rect.x, "origin_y": rect.y,
                "size": [rect.width, rect.height], "target": ctx.pin.target, "title": title ?? ""]
    }

    struct Action {
        let gate: Gate
        let record: CaptureRecord
        let route: Route
        var pointer: Point?

        func global(_ local: Point) -> Point { Geometry.toGlobal(local, record: record, liveWindow: gate.pinned) }
    }

    private func actionContext(_ ctx: Gate, _ lease: Lease) throws -> Action {
        guard let record = lease.record, record.pin == ctx.pin else {
            throw HelperFailure(.badRequest, "take a screenshot first")
        }
        if let stale = Geometry.checkFresh(record, liveWindow: ctx.pinned, liveApp: ctx.app) { throw stale }
        let transport = Transport.forApp(bundleID: ctx.pin.app.bundleID)
        let route = Route(pid: ctx.pin.app.pid, startTime: ctx.pin.app.startTime, windowID: ctx.pin.windowID,
                          windowOrigin: ctx.pinned.bounds.origin, transport: transport)
        return Action(gate: ctx, record: record, route: route, pointer: lease.pointer)
    }
}
