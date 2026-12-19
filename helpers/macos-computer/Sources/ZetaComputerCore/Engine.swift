import Foundation

/// The helper's whole policy and protocol (design §5-§9). One instance per helper process.
///
/// Threads: `handle` for lease ops runs on one serial action queue; `stop`, `status`,
/// `release_all`, and `arm` (`isAlwaysServed`) run on the socket queue at any time, also
/// while an op runs; `applicationActivated` comes from the main thread and `focusTick`
/// from the sampler. All state is behind `lock`; slow platform calls run outside it.
public final class Engine {
    let platform: Platform
    let rule: Arm.Rule
    private let lock = NSLock()

    private var ceiling: Arm.Token?
    private var history: Arm.History
    /// Why the helper is disarmed, when a stop or safety rule did it (`killed`, `focus_changed`).
    private var disarmReason: HelperFailure?
    private var lease: Lease?
    var ledger = HeldLedger()
    private var inFlight: CancelToken?
    private var denyTable: (time: Double, table: [ProcInfo])?

    struct Lease {
        let id: String
        let connection: Int
        let session: String
        let apps: Set<String>
        var watch: FocusWatch
        var pin: Pin?
        var record: CaptureRecord?
        var pointer: Point?
        var title: String?
    }

    public init(platform: Platform, rule: Arm.Rule = Arm.rule) {
        self.platform = platform
        self.rule = rule
        history = Arm.History(helperStart: platform.now())
        if let token = Arm.restoreAtStart(platform.armToken(), ledger: platform.readArmLedger(), rule: rule) {
            ceiling = token
            history.usedNonces.insert(token.nonce)
        }
    }

    public static func isAlwaysServed(_ op: String) -> Bool {
        ["status", "stop", "release_all", "arm"].contains(op)
    }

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

    /// From `NSWorkspace.didActivateApplicationNotification` (main thread). Never blocks.
    public func applicationActivated(pid: Int32, name: String) {
        let releases: [(InputEvent, Route)] = locked {
            guard var current = lease else { return [] }
            current.watch.applicationActivated(pid: pid, name: name)
            lease = current
            guard let reason = current.watch.latched else { return [] }
            return trip(reason)
        }
        postReleases(releases)
    }

    /// The 4 Hz sampler (off main, AX messaging timeout set by the platform).
    public func focusTick() {
        guard locked({ lease != nil }) else { return }
        let sample = platform.focusSample()
        checkFocus(sample)
    }

    // MARK: - dispatch

    private func dispatch(_ op: String, _ args: Args, connection: Int) throws -> [String: Any] {
        switch op {
        case "status": return status()
        case "stop": return stop()
        case "release_all": return releaseAll()
        case "arm": return try arm(args.string("nonce"))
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
        let sample = platform.focusSample()
        return locked {
            var reply: [String: Any] = [
                "armed": ceiling != nil,
                "apps": ceiling?.apps ?? [],
                "lease": lease.map { ["id": $0.id, "session_id": $0.session] as [String: Any] } ?? NSNull(),
                "busy": inFlight != nil,
                "locked": session.locked,
                "secure_input": session.secureInputPID.map { Int($0) } ?? NSNull(),
                "accessibility": session.accessibilityTrusted,
                "screen_recording": session.screenCapturePermitted,
                "frontmost": sample.frontmostPID.map { Int($0) } ?? NSNull(),
                "cursor": [sample.cursor.x, sample.cursor.y],
            ]
            if let disarmReason { reply["disarmed"] = "\(disarmReason.kind.rawValue): \(disarmReason.message)" }
            return reply
        }
    }

    private func stop() -> [String: Any] {
        let releases: [(InputEvent, Route)] = locked {
            disarm(.userStop, HelperFailure(.killed, "stopped by the user; run zeta computer arm to resume"))
        }
        postReleases(releases)
        return [:]
    }

    private func releaseAll() -> [String: Any] {
        postReleases(locked { cancelOrDrain(HelperFailure(.aborted, "aborted")) })
        return [:]
    }

    private func arm(_ nonce: String) throws -> [String: Any] {
        let facts = platform.armToken()
        let now = platform.now()
        let token = try locked { () throws -> Arm.Token in
            let token = try Arm.accept(facts, nonce: nonce, history: history, now: now).get()
            history.usedNonces.insert(token.nonce)
            ceiling = token
            disarmReason = nil
            return token
        }
        platform.writeArmLedger(Arm.Ledger(nonce: token.nonce, armed: true).encoded())
        return ["apps": token.apps]
    }

    private func openLease(_ session: String, connection: Int) throws -> [String: Any] {
        let baseline = platform.focusSample()
        return try locked {
            guard let ceiling else { throw disarmedFailure() }
            if let lease { throw HelperFailure(.notAllowed, "busy (lease held by \(lease.session))") }
            let apps = ceiling.apps.filter { HardDeny.staticOwner(bundleID: $0) == nil }
            let id = UUID().uuidString
            lease = Lease(id: id, connection: connection, session: session, apps: Set(apps),
                          watch: FocusWatch(baseline: baseline))
            return ["lease_id": id, "apps": apps]
        }
    }

    // MARK: - disarm and cancel (call with lock held)

    private func disarmedFailure() -> HelperFailure {
        disarmReason ?? HelperFailure(.notAllowed, "not armed; run zeta computer arm")
    }

    /// Disarms, closes the lease, and cancels or releases. Returns releases to post.
    private func disarm(_ event: Arm.Event, _ failure: HelperFailure) -> [(InputEvent, Route)] {
        if let nonce = ceiling?.nonce, Arm.needsSudoRearm(event, rule: rule) {
            platform.writeArmLedger(Arm.Ledger(nonce: nonce, armed: false).encoded())
        }
        ceiling = nil
        disarmReason = failure
        history.lastDisarm = platform.now()
        lease = nil
        return cancelOrDrain(failure)
    }

    private func trip(_ reason: String) -> [(InputEvent, Route)] {
        disarm(.safetyStop(reason), HelperFailure(.focusChanged, "\(reason); stopped and disarmed, run zeta computer arm to resume"))
    }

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

    private func checkFocus(_ sample: FocusSample) {
        let releases: [(InputEvent, Route)] = locked {
            guard let reason = lease?.watch.change(sample) else { return [] }
            return trip(reason)
        }
        postReleases(releases)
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
            guard ceiling != nil else { throw disarmedFailure() }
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
        let releases: [(InputEvent, Route)] = locked {
            inFlight = nil
            guard failure != nil else { return [] }
            return ledger.drain()
        }
        postReleases(releases)
        if var failure {
            if let cancelled = state.token.cancellation, failure.kind != cancelled.kind { failure = cancelled }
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
        case "launch": return try launch(args.string("bundle_id"), state, lease)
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
        if let change = lease.watch.change(platform.focusSample()) {
            postReleases(locked { trip(change) })
            throw HelperFailure(.focusChanged, change)
        }
        let effect: String
        switch op {
        case "pointer": effect = try pointer(args, action, state)
        case "scroll": effect = try scroll(args, action, state)
        case "type": effect = try type(args.string("text"), action, state)
        case "key": effect = try key(args, action, state)
        case "hold_key": effect = try holdKey(args, action, state)
        default: throw HelperFailure(.badRequest, "unknown op: \(op)")
        }
        if let cancelled = state.token.wait(FocusWatch.actionSettle) { throw cancelled }
        let sample = platform.focusSample()
        if let change = lease.watch.change(sample) {
            postReleases(locked { trip(change) })
            throw HelperFailure(.focusChanged, change, completed: true)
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
        let apps = platform.runningApps().filter {
            lease.apps.contains($0.bundleID) && HardDeny.reason(for: $0, table: table) == nil
        }
        let rows: [[String: Any]] = apps.map { app in
            let own = windows.filter { $0.pid == app.pid && $0.layer == 0 }
            return ["bundle_id": app.bundleID, "pid": Int(app.pid), "windows": own.map { window in
                ["id": Int(window.id), "title": platform.title(pid: app.pid, window: window.id) ?? ""] as [String: Any]
            }]
        }
        return ["targets": rows]
    }

    /// Rule 1 and the lease list, from the bundle id string alone: no platform call.
    private func checkBundle(_ bundleID: String, _ lease: Lease) throws {
        guard Arm.isBundleID(bundleID) else { throw HelperFailure(.badRequest, "not a bundle id: \(bundleID)") }
        if let reason = HardDeny.staticOwner(bundleID: bundleID) {
            throw HelperFailure(.hardDenied, "\(bundleID) is never allowed (\(reason))")
        }
        guard lease.apps.contains(bundleID) else {
            throw HelperFailure(.notAllowed, "\(bundleID) is not on this task's app list")
        }
    }

    private func checkTree(_ app: AppInfo) throws {
        if let reason = HardDeny.reason(for: app, table: processTable()) {
            throw HelperFailure(.hardDenied, "\(app.bundleID) is never allowed (\(reason))")
        }
    }

    private func select(_ args: Args, _ state: Op, _ lease: Lease) throws -> [String: Any] {
        let bundleID = try args.string("bundle_id")
        try checkBundle(bundleID, lease)
        guard let app = platform.runningApps().first(where: { $0.bundleID == bundleID }) else {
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

    private func launch(_ bundleID: String, _ state: Op, _ lease: Lease) throws -> [String: Any] {
        try checkBundle(bundleID, lease)
        let app = try platform.launch(bundleID: bundleID)
        state.sent += 1
        if let cancelled = state.token.wait(FocusWatch.launchSettle) { throw cancelled }
        if let change = lease.watch.change(platform.focusSample()) {
            postReleases(locked { trip(change) })
            throw HelperFailure(.focusChanged, change, completed: true)
        }
        try checkTree(app)
        return ["bundle_id": bundleID, "pid": Int(app.pid)]
    }

    // MARK: - gates

    struct Gate {
        let pin: Pin
        let app: AppInfo
        let windows: [WindowInfo]
        let hitSet: [WindowInfo]
        let pinned: WindowInfo
    }

    /// The checks every capture and action passes, in order: pin, lease list, deny, prompt,
    /// lock, secure input, live target.
    private func gate(_ lease: Lease, _ state: Op) throws -> Gate {
        guard let pin = lease.pin else { throw HelperFailure(.notAllowed, "no target selected; use computer_target select") }
        guard lease.apps.contains(pin.app.bundleID) else {
            throw HelperFailure(.notAllowed, "\(pin.app.bundleID) is not on this task's app list")
        }
        try checkTree(pin.app)
        let windows = platform.windows()
        if let prompt = HardDeny.visiblePrompt(in: windows) {
            throw HelperFailure(.promptVisible, "a system prompt is visible (\(prompt.bundleID ?? "pid \(prompt.pid)")); the user must handle it")
        }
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
