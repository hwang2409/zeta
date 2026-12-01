import AppKit
import ApplicationServices
import ScreenCaptureKit

private let width = 64
private let poll: UInt64 = 80_000_000
private let quiet: UInt64 = 160_000_000
let automaticSettleMS = 750

private func uptime() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

private struct Scope: Equatable {
    let pid: pid_t
    let window: AXUIElement?
    let bounds: CGRect?
    let confinedID: CGWindowID?

    static func read(_ bundle: String) throws -> Self {
        try checkKilled(currentKill())
        try guardInput()
        guard let app = NSWorkspace.shared.frontmostApplication, app.bundleIdentifier == bundle else {
            throw HelperError.notPermitted("frontmost app changed during visual verification")
        }
        if evalWindow.enabled {
            let (pid, frame, _) = try evalWindow.captureScope()
            return Self(pid: pid, window: nil, bounds: frame, confinedID: evalWindow.claimedWindowID)
        }
        let (window, bounds) = try focusedWindowGeometry(app.processIdentifier)
        return Self(pid: app.processIdentifier, window: window, bounds: bounds, confinedID: nil)
    }
}

private struct Fingerprint {
    let scope: Scope
    let pixels: [UInt8]
}

private struct ProbeExpired: Error {}

// Reuse the filter only while its app/window geometry and display still match.
private struct ProbeSource {
    let scope: Scope
    let filter: SCContentFilter
    let crop: CGRect?
    let display: (CGDirectDisplayID, CGRect)?
    let created: UInt64

    func matches(_ scope: Scope) -> Bool {
        guard self.scope == scope, uptime() - created < 5_000_000_000 else { return false }
        guard let (id, bounds) = display else { return true }
        return CGDisplayIsActive(id) != 0 && CGDisplayBounds(id) == bounds
    }
}

private var cachedSource: ProbeSource?

private final class Probe {
    private let bundle: String
    private let scope: Scope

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
            if let id = scope.confinedID {
                guard let window = content.windows.first(where: {
                    $0.windowID == id && $0.owningApplication?.processID == scope.pid && $0.frame == scope.bounds
                }) else { throw HelperError.notPermitted("could not identify claimed probe window") }
                cachedSource = ProbeSource(scope: scope, filter: SCContentFilter(desktopIndependentWindow: window),
                    crop: nil, display: nil, created: uptime())
            } else {
                let center = scope.bounds.map { CGPoint(x: $0.midX, y: $0.midY) }
                guard let display = content.displays.first(where: { display in
                    center.map(CGDisplayBounds(display.displayID).contains) ?? false
                }) ?? content.displays.first else { throw HelperError.notPermitted("no visible display") }
                let bounds = CGDisplayBounds(display.displayID)
                let region = scope.bounds?.intersection(bounds)
                let crop = region.flatMap { rect in
                    rect.isEmpty ? nil : rect.offsetBy(dx: -bounds.minX, dy: -bounds.minY)
                }
                cachedSource = ProbeSource(scope: scope, filter: SCContentFilter(display: display, excludingWindows: []),
                    crop: crop, display: (display.displayID, bounds), created: uptime())
            }
        }
        guard let source = cachedSource else { throw HelperError.internalError("missing probe source") }
        let config = SCStreamConfiguration()
        config.width = width
        config.height = width
        config.showsCursor = false
        if let crop = source.crop { config.sourceRect = crop }
        if evalWindow.enabled { config.ignoreShadowsSingleWindow = true }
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
        let outcome = try await pollVisual(baseline: before?.pixels, start: start, deadline: deadline,
            now: uptime, pause: { try await Task.sleep(nanoseconds: $0) }) {
            let frame = try await probe.sample(deadline: deadline)
            if let before, before.scope != frame.scope {
                throw HelperError.notPermitted("focused window changed after input")
            }
            return frame.pixels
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
