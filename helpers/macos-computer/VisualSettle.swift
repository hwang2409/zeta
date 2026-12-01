import AppKit
import ApplicationServices
import ScreenCaptureKit

private let width = 64
private let poll: UInt64 = 80_000_000
private let quiet: UInt64 = 160_000_000
let automaticSettleMS = 750

private func uptime() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

private struct Scope: Equatable {
    let key: WindowIdentity.Key
    let window: AXUIElement?
    let bounds: CGRect

    static func read(_ bundle: String) throws -> Self {
        try checkKilled(currentKill())
        try guardInput()
        guard let app = NSWorkspace.shared.frontmostApplication, app.bundleIdentifier == bundle else {
            throw HelperError.notPermitted("frontmost app changed during visual verification")
        }
        if evalWindow.enabled {
            let (key, frame, _) = try evalWindow.captureScope()
            return Self(key: key, window: nil, bounds: frame)
        }
        guard let (window, bounds) = focusedWindowGeometry(app.processIdentifier),
              let key = WindowIdentity.Key(window), key.pid == app.processIdentifier else {
            throw HelperError.settleUnavailable
        }
        return Self(key: key, window: window, bounds: bounds)
    }
}

private struct Fingerprint {
    let scope: Scope
    let pixels: [UInt8]
}

private struct ProbeExpired: Error {}

// Resolve identity before comparing geometry so a duplicate ID cannot be hidden by a frame mismatch.
private func resolveProbeWindow<T>(
    _ windows: [T], key: WindowIdentity.Key, bounds: CGRect,
    identity: (T) -> WindowIdentity.Key?, frame: (T) -> CGRect
) throws -> T {
    let matches = windows.filter { identity($0) == key }
    guard key.id != 0, matches.count == 1, let window = matches.first, frame(window) == bounds else {
        throw HelperError.settleUnavailable
    }
    return window
}

private struct ProbeSource {
    let scope: Scope
    let filter: SCContentFilter
    let created: UInt64

    func matches(_ scope: Scope) -> Bool {
        self.scope == scope && uptime() - created < 5_000_000_000
    }
}

private var cachedSource: ProbeSource?

private final class Probe {
    private let bundle: String
    let scope: Scope

    init(_ bundle: String) throws {
        self.bundle = bundle
        scope = try Scope.read(bundle)
    }

    func checkScope() throws {
        guard try Scope.read(bundle) == scope else {
            throw HelperError.notPermitted("focused window changed during visual verification")
        }
    }

    func sample(deadline: UInt64) async throws -> Fingerprint {
        if cachedSource?.matches(scope) != true {
            let content = try await shareableContent()
            let window: SCWindow
            if evalWindow.enabled {
                window = try claimedCaptureWindow(content.windows, key: scope.key, frame: scope.bounds)
            } else {
                window = try resolveProbeWindow(content.windows, key: scope.key, bounds: scope.bounds, identity: {
                    guard let pid = $0.owningApplication?.processID else { return nil }
                    return .init(pid: pid, id: $0.windowID)
                }, frame: \.frame)
            }
            cachedSource = ProbeSource(scope: scope, filter: SCContentFilter(desktopIndependentWindow: window), created: uptime())
        }
        guard let source = cachedSource else { throw HelperError.internalError("missing probe source") }
        let config = SCStreamConfiguration()
        config.width = width
        config.height = width
        config.showsCursor = false
        config.ignoreShadowsSingleWindow = true
        let image = try await captureWithSafety(checkScope) {
            guard uptime() < deadline else { throw ProbeExpired() }
            return try await rawCaptureImage(source.filter, config)
        }
        var pixels = [UInt8](repeating: 0, count: width * width)
        try pixels.withUnsafeMutableBytes { bytes in
            guard let context = CGContext(data: bytes.baseAddress, width: width, height: width,
                bitsPerComponent: 8, bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGImageAlphaInfo.none.rawValue) else {
                throw HelperError.internalError("cannot allocate visual fingerprint")
            }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: width))
        }
        return Fingerprint(scope: scope, pixels: pixels)
    }
}

private func differs(_ first: [UInt8], _ second: [UInt8]) -> Bool {
    var changed = 0
    for (a, b) in zip(first, second) where abs(Int(a) - Int(b)) > 12 {
        changed += 1
        if changed > width * width / 200 { return true }
    }
    return false
}

private struct SettleResult {
    var samples = 0
    var changed = false
    var timedOut = true
}

private func pollVisual(
    baseline: [UInt8]?, start: UInt64, deadline: UInt64, now: () -> UInt64,
    pause: (UInt64) async throws -> Void, sample: () async throws -> [UInt8]
) async throws -> SettleResult {
    var baseline = baseline
    let requireChange = baseline == nil
    var result = SettleResult()
    var quietFrame: [UInt8]?
    var quietSince = start
    var next = start
    var changedOnce = false
    while next < deadline {
        let before = now()
        if before < next { try await pause(next - before) }
        let probeStart = now()
        if probeStart >= deadline { break }
        let frame: [UInt8]
        do { frame = try await sample() }
        catch is ProbeExpired { break }
        let at = now()
        if at > deadline { break }
        result.samples += 1
        if baseline == nil { baseline = frame }
        let changed = baseline.map { differs($0, frame) } ?? false
        changedOnce = changedOnce || changed
        result.changed = requireChange ? changedOnce : changed
        if (!requireChange || changedOnce) && (quietFrame == nil || differs(quietFrame ?? frame, frame)) {
            quietFrame = frame
            quietSince = at
        }
        if quietFrame != nil && at - quietSince >= quiet && at - start >= quiet {
            result.timedOut = false
            break
        }
        next = max(at, probeStart + poll)
    }
    let end = now()
    if result.timedOut, end < deadline { try await pause(deadline - end) }
    return result
}

// One opaque, single-use baseline, accessed only by the serialized helper action queue.
private var baseline: (id: Int, frame: Fingerprint)?
private var generation = 0

func visualOperation(_ op: String, _ req: [String: Any]) throws -> [String: Any] {
    guard let bundle = req["frontmost_bundle_id"] as? String, !bundle.isEmpty,
          let absolute = req["deadline_ns"] as? UInt64 else { throw HelperError.badRequest("invalid visual request") }
    try guardSafety()
    guard CGPreflightScreenCaptureAccess() else { throw HelperError.notPermitted("Screen Recording permission is required") }
    let start = uptime()
    if op == "fingerprint" {
        baseline = nil
        guard start < absolute else { throw HelperError.internalError("visual baseline deadline expired") }
        let frame: Fingerprint
        do { frame = try captureSynchronously { try await Probe(bundle).sample(deadline: absolute) } }
        catch is ProbeExpired { throw HelperError.internalError("visual baseline deadline expired") }
        guard uptime() <= absolute else { throw HelperError.internalError("visual baseline deadline expired") }
        generation += 1
        baseline = (generation, frame)
        return ["token": generation]
    }
    let before: Fingerprint?
    if let token = req["token"] as? Int {
        guard let saved = baseline, token == saved.id else { throw HelperError.badRequest("stale visual baseline") }
        before = saved.frame
        baseline = nil
    } else { before = nil }
    let limit = before == nil ? 10_000 : automaticSettleMS
    let deadline = min(absolute, start + UInt64(limit) * 1_000_000)
    let result = try captureSynchronously {
        let probe = try Probe(bundle)
        if let before, before.scope != probe.scope {
            throw HelperError.notPermitted("focused window changed after input")
        }
        let outcome = try await pollVisual(baseline: before?.pixels, start: start, deadline: deadline,
            now: uptime, pause: { try await Task.sleep(nanoseconds: $0) }) {
            try await probe.sample(deadline: deadline).pixels
        }
        try probe.checkScope()
        return outcome
    }
    try checkKilled(currentKill())
    try guardSafety()
    return ["elapsed_ms": Int((min(uptime(), max(start, deadline)) - start) / 1_000_000),
            "samples": result.samples, "changed": result.changed, "timed_out": result.timedOut]
}

func selfTestVisualSettle() throws {
    let key = WindowIdentity.Key(pid: 1, id: 42)
    let unrelated = WindowIdentity.Key(pid: 2, id: 42)
    let bounds = CGRect(x: 100, y: 100, width: 600, height: 400)
    typealias Candidate = (key: WindowIdentity.Key, frame: CGRect)
    let target: Candidate = (key, bounds)
    for candidates: [Candidate] in [[], [(unrelated, bounds)], [(key, .zero)], [target, (key, .zero)]] {
        do {
            _ = try resolveProbeWindow(candidates, key: key, bounds: bounds, identity: { $0.key }, frame: { $0.frame })
            throw HelperError.internalError("unproven probe window must be refused")
        } catch HelperError.settleUnavailable {}
    }
    _ = try resolveProbeWindow([target, (unrelated, bounds)], key: key, bounds: bounds,
        identity: { $0.key }, frame: { $0.frame })
    let dark = [UInt8](repeating: 0, count: width * width)
    let light = [UInt8](repeating: 255, count: width * width)
    var noisy = dark
    for i in 0..<20 { noisy[i] = 255 }
    guard !differs(dark, noisy), differs(dark, light) else { throw HelperError.internalError("fingerprint tolerance") }
    try captureSynchronously {
        for mode in 0..<3 {
            var t: UInt64 = 0
            var n = 0
            let result = try await pollVisual(baseline: mode == 1 ? nil : dark, start: 0,
                deadline: 750_000_000, now: { t }, pause: { t += $0 }) {
                n += 1
                return mode == 1 && n > 2 || mode == 2 && n.isMultiple(of: 2) ? light : dark
            }
            guard result.samples == [3, 5, 10][mode], result.timedOut == (mode == 2),
                  result.changed == (mode != 0) else { throw HelperError.internalError("settle self-test case \(mode)") }
        }
    }
    print("visual settle self-test ok")
}
