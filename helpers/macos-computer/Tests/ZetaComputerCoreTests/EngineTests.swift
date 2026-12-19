import Foundation
import Testing
@testable import ZetaComputerCore

/// slice 1's fit box (`slice1-design.md` §5.4), mirrored here to check the Retina example.
func fit(_ w: Double, _ h: Double) -> (Int, Int) {
    let k = min(1, 1568 / max(w, h), (1_150_000 / (w * h)).squareRoot())
    return (max(1, Int((w * k).rounded(.down))), max(1, Int((h * k).rounded(.down))))
}

func click(_ engine: Engine, _ x: Double, _ y: Double, button: String = "left", clicks: Int = 1, modifiers: [String] = []) -> [String: Any] {
    engine.handle(["id": "p", "op": "pointer", "action": "click", "x": x, "y": y, "button": button,
                   "clicks": clicks, "modifiers": modifiers], connection: 1)
}

func mouseLocation(_ event: InputEvent) -> Point? {
    switch event {
    case let .mouseDown(_, at, _, _), let .mouseUp(_, at, _, _), let .mouseMove(at), let .mouseDrag(_, at, _): return at
    default: return nil
    }
}

// MARK: - geometry

@Suite struct GeometryTests {
    @Test func retinaMappingAndMovedWindow() {
        let fake = FakePlatform()
        fake.scale = 2
        let (engine, _) = capturedEngine(fake)
        let shot = fake.captures.last!
        #expect(shot.rect == Rect(100, 50, 800, 600))
        // slice 1: 1600x1200 px fits to 1238x928; model (620, 465) -> local points
        let (w, h) = fit(800 * 2, 600 * 2)
        #expect(w == 1238 && h == 928)
        let local = Point(620 * 1600 / Double(w) / 2, 465 * 1200 / Double(h) / 2)
        #expect(abs(local.x - 400.6) < 0.05 && abs(local.y - 300.6) < 0.05)
        // the helper adds the live window origin
        #expect(click(engine, local.x, local.y, modifiers: ["shift"]).ok)
        #expect(mouseLocation(fake.posted.last!.0) == Point(100 + local.x, 50 + local.y))
        // a moved window of the same size is fine
        fake.onScreen = [WindowInfo(id: 7, pid: 100, bundleID: "com.apple.TextEdit", layer: 0, bounds: Rect(300, 80, 800, 600))]
        #expect(click(engine, local.x, local.y, modifiers: ["shift"]).ok)
        #expect(mouseLocation(fake.posted.last!.0) == Point(300 + local.x, 80 + local.y))
        #expect(fake.posted.last!.1.windowOrigin == Point(300, 80))
    }

    @Test func scaleOneAndStaleness() {
        let (engine, fake) = capturedEngine()
        #expect(fake.captures.last!.scale == 1)
        #expect(click(engine, 10, 10, modifiers: ["cmd"]).ok)
        #expect(mouseLocation(fake.posted.last!.0) == Point(110, 60))
        let resized = WindowInfo(id: 7, pid: 100, bundleID: "com.apple.TextEdit", layer: 0, bounds: Rect(100, 50, 801, 600))
        fake.onScreen = [resized]
        #expect(click(engine, 10, 10).kind == "stale")
        // a restarted process with the same pid is stale too
        fake.onScreen = [docWindow]
        fake.apps = [AppInfo(pid: 100, bundleID: "com.apple.TextEdit", executableName: "TextEdit", startTime: 99)]
        #expect(click(engine, 10, 10).kind == "stale")
        #expect(click(engine, 10, 10).message.contains("select it again"))
    }

    @Test func pointOutsideTheScreenshotIsABadRequest() {
        let (engine, _) = capturedEngine()
        #expect(click(engine, 800, 10).kind == "bad_request")
    }

    /// Review A2: the pinned window plus same-pid sheets and menus that appeared while the
    /// pin is live; never another pid or a sibling layer-0 window.
    @Test func hitSetAcceptsAttachedWindowsOnly() {
        let fake = FakePlatform()
        let (engine, _) = armedEngine(fake)
        let oldPopup = WindowInfo(id: 11, pid: 100, bundleID: "com.apple.TextEdit", layer: 3, bounds: Rect(700, 600, 50, 50))
        fake.onScreen = [docWindow, oldPopup]
        #expect(engine.handle(["id": 1, "op": "select", "bundle_id": "com.apple.TextEdit"], connection: 1).ok)
        let menu = WindowInfo(id: 8, pid: 100, bundleID: "com.apple.TextEdit", layer: 101, bounds: Rect(850, 100, 200, 300))
        let sheet = WindowInfo(id: 12, pid: 100, bundleID: "com.apple.TextEdit", layer: 0, bounds: Rect(200, 72, 400, 200))
        let sibling = WindowInfo(id: 9, pid: 100, bundleID: "com.apple.TextEdit", layer: 0, bounds: Rect(100, 400, 300, 200))
        let other = WindowInfo(id: 10, pid: 400, bundleID: "com.apple.Notes", layer: 0, bounds: Rect(500, 400, 300, 200))
        fake.onScreen = [menu, sheet, sibling, other, oldPopup, docWindow]
        fake.sheetIDs = [12]
        fake.displayBounds = Rect(0, 0, 1000, 1080)
        #expect(engine.handle(["id": 2, "op": "capture"], connection: 1).ok)
        let shot = fake.captures.last!
        #expect(Set(shot.windows) == [8, 12, 7])
        // union of window and menu, clipped to the display's right edge
        #expect(shot.rect == Rect(100, 50, 900, 600))
        // local = global - (100, 50)
        #expect(click(engine, 800, 100, modifiers: ["shift"]).ok, "menu")
        #expect(click(engine, 150, 50, modifiers: ["shift"]).ok, "sheet")
        #expect(click(engine, 10, 10, modifiers: ["shift"]).ok, "pinned window")
        let siblingHit = click(engine, 50, 400)
        #expect(siblingHit.kind == "hard_denied" && siblingHit.message.contains("another window of the app"))
        let otherHit = click(engine, 450, 400)
        #expect(otherHit.kind == "hard_denied" && otherHit.message.contains("another app"))
        let preexisting = click(engine, 610, 560)
        #expect(preexisting.kind == "hard_denied")
    }
}

// MARK: - focus watch

@Suite struct FocusWatchTests {
    @Test func lateActivationDisarmsAndTheNextCallReportsIt() {
        let (engine, fake) = capturedEngine()
        engine.applicationActivated(pid: 50, name: "Finder") // the baseline frontmost: no change
        #expect(engine.handle(["id": 1, "op": "status"], connection: 1)["armed"] as? Bool == true)
        engine.applicationActivated(pid: 777, name: "Safari")
        let status = engine.handle(["id": 2, "op": "status"], connection: 1)
        #expect(status["armed"] as? Bool == false)
        let next = click(engine, 10, 10)
        #expect(next.kind == "focus_changed")
        #expect(next.message.contains("Safari (pid 777)") && next.message.contains("zeta computer arm"))
        #expect(Arm.Ledger.decode(fake.ledger)?.armed == false)
        // only a fresh token re-arms; a new lease before that is refused the same way
        #expect(engine.handle(["id": 3, "op": "open_lease", "session_id": "s"], connection: 1).kind == "focus_changed")
    }

    @Test func launchSelfActivationIsCaught() {
        let (engine, fake) = armedEngine()
        let notes = AppInfo(pid: 400, bundleID: "com.apple.Notes", executableName: "Notes", startTime: 9)
        fake.launched = notes
        fake.onLaunch = { engine.applicationActivated(pid: 400, name: "Notes") }
        let started = Date()
        let reply = engine.handle(["id": 1, "op": "launch", "bundle_id": "com.apple.Notes"], connection: 1)
        #expect(reply.kind == "focus_changed")
        #expect(reply.completed == true)
        #expect(Date().timeIntervalSince(started) < 1.5) // the trip ends the 2 s settle early
    }

    @Test func keyboardFocusChangeOnTheSamplerDisarms() {
        let (engine, fake) = capturedEngine()
        engine.focusTick()
        #expect(engine.handle(["id": 1, "op": "status"], connection: 1)["armed"] as? Bool == true)
        fake.focus = FocusSample(frontmostPID: 50, focusedPID: 200, cursor: Point(10, 10))
        engine.focusTick()
        #expect(engine.handle(["id": 2, "op": "status"], connection: 1)["armed"] as? Bool == false)
        #expect(click(engine, 10, 10).message.contains("keyboard focus moved to pid 200"))
    }

    @Test func cursorMoveAfterAnActionIsFocusChangedWithCompleted() {
        let (engine, fake) = capturedEngine()
        fake.afterPost = { _ in fake.focus = FocusSample(frontmostPID: 50, focusedPID: 50, cursor: Point(400, 300)) }
        let reply = click(engine, 10, 10, modifiers: ["shift"])
        #expect(reply.kind == "focus_changed")
        #expect(reply.completed == true)
        #expect(reply.message.contains("real cursor"))
    }
}

// MARK: - members and ladder

@Suite struct InputTests {
    @Test func typePlanSplitsControlCharacters() {
        #expect(TypePlan.segments("a\nb\tc") == [.text("a"), .returnKey, .text("b"), .tab, .text("c")])
        #expect(TypePlan.segments("x\r\ny\rz\n") == [.text("x"), .returnKey, .text("y"), .returnKey, .text("z"), .returnKey])
    }

    @Test func typeSendsSegmentsInOrderWithKeyWindowProof() {
        let (engine, fake) = capturedEngine()
        let proofsBefore = fake.calls.filter { $0 == "keyWindowProof" }.count
        let reply = engine.handle(["id": 1, "op": "type", "text": "a\nb\tc"], connection: 1)
        #expect(reply.ok)
        #expect(fake.posted.map(\.0) == [
            .text("a"), .keyDown(36, flags: []), .keyUp(36, flags: []), .text("b"),
            .keyDown(48, flags: []), .keyUp(48, flags: []), .text("c"),
        ])
        #expect(fake.calls.filter { $0 == "keyWindowProof" }.count - proofsBefore == 5)
        #expect(fake.posted.allSatisfy { $0.1.pid == 100 && $0.1.windowID == 7 })
    }

    @Test func typeWithoutKeyWindowProofIsNeedsForegroundWithCompleted() {
        let (engine, fake) = capturedEngine()
        fake.afterPost = { _ in fake.proof = false } // proof holds for "a", then is lost
        let reply = engine.handle(["id": 1, "op": "type", "text": "a\nb"], connection: 1)
        #expect(reply.kind == "needs_foreground")
        #expect(reply.completed == true)
        #expect(reply.message.contains("segment 1"))
        #expect(fake.posted.map(\.0) == [.text("a")])
    }

    @Test func typeUsesAccessibilityFirstAndRefusesSecureFields() {
        let (engine, fake) = capturedEngine()
        fake.axOutcome = { _ in .done(verified: true) }
        #expect(engine.handle(["id": 1, "op": "type", "text": "hello"], connection: 1)["effect"] as? String == "OK")
        #expect(fake.posted.isEmpty)
        fake.axOutcome = { _ in .secureField }
        let secure = engine.handle(["id": 2, "op": "type", "text": "pw"], connection: 1)
        #expect(secure.kind == "hard_denied")
        #expect(fake.posted.isEmpty)
    }

    /// Conditional rungs: R1 is tried only where the design table has an AX route.
    @Test func ladderTriesAccessibilityOnlyWhereItApplies() {
        let (engine, fake) = capturedEngine()
        fake.axOutcome = { _ in .done(verified: false) }
        #expect(click(engine, 10, 10).ok)
        #expect(fake.intents == [.press(at: Point(110, 60))])
        #expect(fake.posted.isEmpty)
        #expect(click(engine, 10, 10, button: "right").ok)
        #expect(fake.intents.last == .showMenu(at: Point(110, 60)))
        #expect(click(engine, 10, 10, clicks: 3).ok)
        #expect(fake.intents.last == .selectLine(at: Point(110, 60)))
        let intents = fake.intents.count
        #expect(click(engine, 10, 10, modifiers: ["shift"]).ok)
        #expect(click(engine, 10, 10, clicks: 2).ok)
        #expect(click(engine, 10, 10, button: "middle").ok)
        #expect(engine.handle(["id": 1, "op": "scroll", "x": 10, "y": 10, "dy": -3], connection: 1).ok)
        #expect(fake.intents.count == intents)
        let clickStates = fake.posted.compactMap { event -> Int? in
            if case let .mouseDown(.left, _, clicks, []) = event.0 { return clicks } else { return nil }
        }
        #expect(clickStates == [1, 2])
        // a falling-through R1 goes on to R2
        fake.axOutcome = { _ in .notApplicable }
        let posted = fake.posted.count
        #expect(click(engine, 10, 10).ok)
        #expect(fake.posted.count == posted + 3)
    }

    @Test func keyRoutes() {
        let (engine, fake) = capturedEngine()
        let cmdTab = engine.handle(["id": 1, "op": "key", "key": "cmd+Tab"], connection: 1)
        #expect(cmdTab.kind == "needs_foreground")
        #expect(engine.handle(["id": 2, "op": "key", "key": "ctrl+Left"], connection: 1).kind == "needs_foreground")
        #expect(fake.posted.isEmpty && fake.intents.isEmpty)
        #expect(engine.handle(["id": 3, "op": "key", "key": "super+s"], connection: 1).ok)
        #expect(fake.intents == [.menuKey(Keys.Combo(code: 1, name: "s", flags: .command))])
        #expect(fake.posted.map(\.0) == [.keyDown(1, flags: .command), .keyUp(1, flags: .command)])
        #expect(engine.handle(["id": 4, "op": "key", "key": "Return"], connection: 1).ok)
        #expect(fake.intents.last == .dialogKey(Keys.Combo(code: 36, name: "return", flags: [])))
        #expect(engine.handle(["id": 5, "op": "key", "key": "BackSpace", "repeat": 3], connection: 1).ok)
        #expect(fake.posted.suffix(6).map(\.0) == Array(repeating: [InputEvent.keyDown(51, flags: []), .keyUp(51, flags: [])], count: 3).flatMap { $0 })
        #expect(engine.handle(["id": 6, "op": "key", "key": "hyper+x"], connection: 1).kind == "bad_request")
        fake.proof = false
        #expect(engine.handle(["id": 7, "op": "key", "key": "a"], connection: 1).kind == "needs_foreground")
    }

    @Test func chromiumClassScrollHasNoEventRoute() {
        let chrome = AppInfo(pid: 100, bundleID: "com.google.Chrome", executableName: "Google Chrome", startTime: 5)
        let fake = FakePlatform()
        let (engine, _) = armedEngine(fake, apps: ["com.google.Chrome"])
        fake.apps = [chrome]
        #expect(engine.handle(["id": 1, "op": "select", "bundle_id": "com.google.Chrome"], connection: 1).ok)
        #expect(engine.handle(["id": 2, "op": "capture"], connection: 1).ok)
        #expect(engine.handle(["id": 3, "op": "scroll", "x": 10, "y": 10, "dy": 3], connection: 1).kind == "unsupported")
        #expect(click(engine, 10, 10, modifiers: ["shift"]).ok)
        #expect(fake.posted.last!.1.transport == .skyLight)
    }
}

// MARK: - cancel, abort, release (review A1, minor 8)

@Suite struct CancelTests {
    @Test func releaseAllStopsTheInFlightOpAtTheNextEvent() {
        let (engine, fake) = capturedEngine()
        var abortReply: [String: Any] = [:]
        fake.afterPost = { count in
            if count == 3 { abortReply = engine.handle(["id": "abort", "op": "release_all"], connection: 2) }
        }
        let reply = engine.handle(["id": "t", "op": "type", "text": "abcdef"], connection: 1)
        #expect(abortReply.ok)
        #expect(reply["id"] as? String == "t")
        #expect(reply.kind == "aborted")
        #expect(reply.completed == true)
        #expect(fake.posted.count == 3)
        // still armed with the lease: the next call gets its own reply
        fake.afterPost = { _ in }
        let next = engine.handle(["id": "c2", "op": "capture"], connection: 1)
        #expect(next.ok && next["id"] as? String == "c2")
    }

    @Test func stopDuringHoldKeyReleasesToTheOriginalRoute() throws {
        let (engine, fake) = capturedEngine()
        let down = DispatchSemaphore(value: 0)
        fake.afterPost = { count in if count == 1 { down.signal() } }
        var reply: [String: Any] = [:]
        let done = DispatchSemaphore(value: 0)
        Thread {
            reply = engine.handle(["id": "h", "op": "hold_key", "key": "shift+a", "seconds": 300], connection: 1)
            done.signal()
        }.start()
        #expect(down.wait(timeout: .now() + 10) == .success)
        #expect(engine.handle(["id": "s", "op": "stop"], connection: 2).ok)
        #expect(done.wait(timeout: .now() + 10) == .success)
        #expect(reply.kind == "killed")
        #expect(reply.completed == true)
        #expect(fake.posted.map(\.0) == [.keyDown(0, flags: .shift), .keyUp(0, flags: .shift)])
        #expect(fake.posted[1].1 == fake.posted[0].1)
        #expect(engine.handle(["id": "x", "op": "capture"], connection: 1).kind == "killed")
    }

    @Test func stopWhileIdleReleasesAHeldButton() {
        let (engine, fake) = capturedEngine()
        #expect(engine.handle(["id": 1, "op": "pointer", "action": "down"], connection: 1).ok)
        #expect(engine.handle(["id": 2, "op": "pointer", "action": "down"], connection: 1).kind == "bad_request")
        let route = fake.posted.last!.1
        #expect(engine.handle(["id": 3, "op": "stop"], connection: 2).ok)
        guard case .mouseUp(.left, _, _, _) = fake.posted.last!.0 else { Issue.record("no release"); return }
        #expect(fake.posted.last!.1 == route)
    }

    @Test func closedSocketAbortsReleasesAndClosesTheLease() {
        let (engine, fake) = capturedEngine()
        #expect(engine.handle(["id": 1, "op": "pointer", "action": "down"], connection: 1).ok)
        engine.connectionClosed(1)
        guard case .mouseUp = fake.posted.last!.0 else { Issue.record("no release"); return }
        #expect(engine.handle(["id": 2, "op": "open_lease", "session_id": "s2"], connection: 2).ok)
    }

    @Test func dragReleasesWhenAborted() {
        let (engine, fake) = capturedEngine()
        fake.afterPost = { count in
            if count == 4 { _ = engine.handle(["id": "abort", "op": "release_all"], connection: 2) }
        }
        let reply = engine.handle(["id": 1, "op": "pointer", "action": "drag", "path": [[10, 10], [200, 200]]], connection: 1)
        #expect(reply.kind == "aborted" && reply.completed == true)
        guard case .mouseUp(.left, _, _, _) = fake.posted.last!.0 else { Issue.record("no release"); return }
        #expect(fake.posted.count == 5)
    }
}
