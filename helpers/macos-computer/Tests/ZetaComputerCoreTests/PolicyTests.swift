import Foundation
import Testing
@testable import ZetaComputerCore

// MARK: - hard deny

@Suite struct HardDenyTests {
    /// Rule 1 ids, including the editors that host agent panels (review minor 10).
    @Test(arguments: [
        "com.apple.Terminal", "com.googlecode.iterm2", "com.mitchellh.ghostty", "com.github.wez.wezterm",
        "org.alacritty", "net.kovidgoyal.kitty", "dev.warp.Warp-Stable", "co.zeit.hyper",
        "com.apple.ScreenSharing", "com.apple.RemoteDesktop", "com.microsoft.rdc.macos", "com.realvnc.vncviewer",
        "com.p5sys.jump.mac.viewer.web", "com.termius-dmg.mac", "com.lemonmojo.RoyalTSX.App", "com.panic.Prompt3",
        "com.anthropic.claudefordesktop", "com.openai.chat", "com.openai.codex", "com.google.antigravity",
        "com.todesktop.230313mzl4w4u92", "com.exafunction.windsurf", "com.microsoft.VSCode", "dev.zed.Zed",
        "com.apple.systempreferences", "com.apple.keychainaccess", "com.apple.Passwords", "com.1password.1password",
        "com.agilebits.onepassword7", "com.bitwarden.desktop", "org.keepassxc.keepassxc", "com.lastpass.LastPass",
        "in.sinew.Enpass-Desktop", "me.proton.pass.electron", "com.apple.SecurityAgent",
        "com.apple.LocalAuthentication.UIAgent", "com.apple.UserNotificationCenter", "com.apple.coreservices.uiagent",
        "com.apple.CoreLocationAgent", "com.apple.accessibility.universalAccessAuthWarn", "dev.zeta.computer-helper",
    ])
    func staticOwnersAreDenied(bundleID: String) {
        #expect(HardDeny.staticOwner(bundleID: bundleID) != nil)
    }

    @Test func executableNameIsTheSecondKey() {
        #expect(HardDeny.staticOwner(bundleID: "com.example.renamed-iterm", executableName: "iTerm2") != nil)
        #expect(HardDeny.staticOwner(bundleID: "com.apple.TextEdit", executableName: "TextEdit") == nil)
    }

    @Test func processTreeDeniesTTYAndAgentsAnywhereBelow() {
        let base = [
            ProcInfo(pid: 10, ppid: 1, hasTTY: false, executablePath: "/Applications/Editor.app/Contents/MacOS/Editor"),
            ProcInfo(pid: 11, ppid: 10, hasTTY: false, executablePath: "/Applications/Editor.app/Contents/MacOS/Helper"),
        ]
        #expect(HardDeny.processTreeReason(root: 10, table: base) == nil)
        let tty = base + [ProcInfo(pid: 12, ppid: 11, hasTTY: true, executablePath: "/bin/zsh")]
        #expect(HardDeny.processTreeReason(root: 10, table: tty)?.contains("terminal") == true)
        for agent in ["/opt/homebrew/bin/claude", "/usr/local/bin/codex", "/Users/u/.local/bin/zeta", "/x/agy", "/x/gemini",
                      "/Users/u/fun/zeta/.venv/bin/python3", "/Users/u/proj/.worktrees/a/.venv/bin/python3.14"] {
            let table = base + [ProcInfo(pid: 13, ppid: 11, hasTTY: false, executablePath: agent)]
            #expect(HardDeny.processTreeReason(root: 10, table: table)?.contains("agent") == true, "\(agent)")
        }
        // a sibling tree with a tty does not deny this app
        let sibling = base + [ProcInfo(pid: 20, ppid: 1, hasTTY: true, executablePath: "/bin/zsh")]
        #expect(HardDeny.processTreeReason(root: 10, table: sibling) == nil)
        // a parent cycle in a racy table ends
        let cycle = [ProcInfo(pid: 10, ppid: 11, hasTTY: false, executablePath: "/a"),
                     ProcInfo(pid: 11, ppid: 10, hasTTY: false, executablePath: "/b")]
        #expect(HardDeny.processTreeReason(root: 10, table: cycle) == nil)
    }

    @Test func visiblePromptIsFound() {
        let prompt = WindowInfo(id: 9, pid: 300, bundleID: "com.apple.SecurityAgent", layer: 1000, bounds: Rect(0, 0, 400, 200))
        #expect(HardDeny.visiblePrompt(in: [docWindow]) == nil)
        #expect(HardDeny.visiblePrompt(in: [docWindow, prompt]) == prompt)
        let unbundled = WindowInfo(id: 10, pid: 301, bundleID: nil, ownerName: "coreautha", layer: 1000, bounds: Rect(0, 0, 10, 10))
        #expect(HardDeny.visiblePrompt(in: [docWindow, unbundled]) == unbundled)
    }
}

// MARK: - arm token and re-arm rules

@Suite struct ArmTests {
    let history = Arm.History(helperStart: 1000, lastDisarm: 1005)

    func refused(_ facts: Arm.TokenFacts?, nonce: String = nonce, history: Arm.History? = nil, now: Double = 1015) -> String? {
        switch Arm.accept(facts, nonce: nonce, history: history ?? self.history, now: now) {
        case .success: return nil
        case .failure(let failure): return failure.message
        }
    }

    @Test func freshRootTokenArms() throws {
        let token = try Arm.accept(tokenFacts(), nonce: nonce, history: history, now: 1015).get()
        #expect(token.apps == ["com.apple.TextEdit", "com.apple.Notes"])
    }

    @Test func tokenIsRefused() {
        #expect(refused(nil)?.contains("no arm token") == true)
        #expect(refused(tokenFacts(file: root(0o644, uid: 501, mtime: 1010)))?.contains("not owned by root") == true)
        #expect(refused(tokenFacts(dir: root(uid: 501)))?.contains("directory is not owned by root") == true)
        #expect(refused(tokenFacts(file: root(0o664, mtime: 1010)))?.contains("writable") == true)
        #expect(refused(tokenFacts(dir: root(0o777)))?.contains("writable") == true)
        #expect(refused(tokenFacts(file: root(0o644, link: true, mtime: 1010)))?.contains("symlink") == true)
        #expect(refused(tokenFacts(dir: root(link: true)))?.contains("symlink") == true)
        #expect(refused(tokenFacts(), now: 1200)?.contains("stale") == true)
        #expect(refused(tokenFacts(mtime: 999), now: 1010)?.contains("helper start") == true)
        #expect(refused(tokenFacts(mtime: 1004), now: 1010)?.contains("last stop") == true)
        #expect(refused(tokenFacts(), nonce: "other-nonce-0123456789")?.contains("does not match") == true)
        var used = history
        used.usedNonces = [nonce]
        #expect(refused(tokenFacts(), history: used)?.contains("already used") == true)
        #expect(refused(tokenFacts(apps: ["not a bundle"]))?.contains("malformed") == true)
        #expect(refused(tokenFacts(nonce: "short"), nonce: "short")?.contains("malformed") == true)
    }

    @Test func rearmRules() {
        let events: [Arm.Event] = [.firstArm, .userStop, .safetyStop("focus_changed"), .helperRestart]
        #expect(events.map { Arm.needsSudoRearm($0, rule: .afterEveryStartOrStop) } == [true, true, true, true])
        #expect(events.map { Arm.needsSudoRearm($0, rule: .afterStopOnly) } == [true, true, true, false])
        #expect(Arm.rule == .afterStopOnly)
    }

    @Test func restoreAtStartFollowsTheRule() {
        let armed = Arm.Ledger(nonce: nonce, armed: true).encoded()
        let stopped = Arm.Ledger(nonce: nonce, armed: false).encoded()
        let old = tokenFacts(mtime: 10) // old is fine: restore needs ownership, not freshness
        #expect(Arm.restoreAtStart(old, ledger: armed, rule: .afterStopOnly)?.nonce == nonce)
        #expect(Arm.restoreAtStart(old, ledger: armed, rule: .afterEveryStartOrStop) == nil)
        #expect(Arm.restoreAtStart(old, ledger: stopped, rule: .afterStopOnly) == nil)
        #expect(Arm.restoreAtStart(old, ledger: nil, rule: .afterStopOnly) == nil)
        #expect(Arm.restoreAtStart(old, ledger: Data("{".utf8), rule: .afterStopOnly) == nil)
        #expect(Arm.restoreAtStart(old, ledger: Arm.Ledger(nonce: "x", armed: true).encoded(), rule: .afterStopOnly) == nil)
        let userOwned = tokenFacts(file: root(0o644, uid: 501, mtime: 10))
        #expect(Arm.restoreAtStart(userOwned, ledger: armed, rule: .afterStopOnly) == nil)
    }

    @Test(arguments: [Arm.Rule.afterStopOnly, .afterEveryStartOrStop])
    func engineArmStopRestart(rule: Arm.Rule) {
        let fake = FakePlatform()
        let engine = Engine(platform: fake, rule: rule)
        #expect(engine.handle(["id": 1, "op": "open_lease", "session_id": "s"], connection: 1).message.contains("not armed"))
        fake.clock = 1015
        fake.token = tokenFacts(mtime: 1010)
        #expect(engine.handle(["id": 2, "op": "arm", "nonce": nonce], connection: 1).ok)
        // the same token cannot arm twice
        #expect(!engine.handle(["id": 3, "op": "arm", "nonce": nonce], connection: 1).ok)
        // plain restart: rule (b) keeps the arm, rule (a) does not
        let restarted = Engine(platform: fake, rule: rule)
        #expect((restarted.handle(["id": 4, "op": "status"], connection: 2)["armed"] as? Bool) == (rule == .afterStopOnly))
        // a user stop survives a restart under both rules
        #expect(restarted.handle(["id": 5, "op": "stop"], connection: 2).ok)
        let afterStop = Engine(platform: fake, rule: rule)
        #expect(afterStop.handle(["id": 6, "op": "status"], connection: 3)["armed"] as? Bool == false)
        // re-arm needs a token newer than the stop
        fake.clock = 1030
        let reopened = afterStop.handle(["id": 7, "op": "arm", "nonce": nonce], connection: 3)
        #expect(!reopened.ok)
        fake.token = tokenFacts(nonce: "nonce-fedcba9876543210", mtime: 1029)
        #expect(afterStop.handle(["id": 8, "op": "arm", "nonce": "nonce-fedcba9876543210"], connection: 3).ok)
    }
}

// MARK: - lease

@Suite struct LeaseTests {
    @Test func leaseListIsCeilingMinusHardDeny() {
        let (engine, fake) = armedEngine(apps: ["com.apple.TextEdit", "com.apple.Terminal", "com.microsoft.VSCode"])
        _ = engine.handle(["id": 1, "op": "close_lease"], connection: 1)
        let reply = engine.handle(["id": 2, "op": "open_lease", "session_id": "s"], connection: 1)
        #expect(reply["apps"] as? [String] == ["com.apple.TextEdit"])
        _ = fake
    }

    @Test func secondLeaseIsBusy() {
        let (engine, _) = armedEngine()
        let reply = engine.handle(["id": 1, "op": "open_lease", "session_id": "s2"], connection: 2)
        #expect(reply.kind == "not_allowed")
        #expect(reply.message.contains("busy (lease held by s1)"))
        #expect(engine.handle(["id": 2, "op": "capture"], connection: 2).message.contains("no lease"))
    }

    /// `select` and `launch` refuse a denied or unlisted bundle before any platform call.
    @Test(arguments: ["select", "launch"])
    func refusalsMakeNoPlatformCall(op: String) {
        let (engine, fake) = armedEngine()
        var replies: [[String: Any]] = []
        let calls = fake.callsDuring {
            replies.append(engine.handle(["id": 1, "op": op, "bundle_id": "com.apple.Terminal"], connection: 1))
            replies.append(engine.handle(["id": 2, "op": op, "bundle_id": "com.apple.systempreferences"], connection: 1))
            replies.append(engine.handle(["id": 3, "op": op, "bundle_id": "com.apple.Safari"], connection: 1))
        }
        #expect(replies.map(\.kind) == ["hard_denied", "hard_denied", "not_allowed"])
        #expect(replies[2].message.contains("not on this task's app list"))
        #expect(calls.isEmpty, "\(calls)")
    }

    @Test func treeDeniedAppIsRefusedOnSelectAndOnLaterActions() {
        let (engine, fake) = capturedEngine()
        fake.procs.append(ProcInfo(pid: 101, ppid: 100, hasTTY: true, executablePath: "/bin/zsh"))
        fake.clock += 2 // past the 1 s process-table cache
        #expect(engine.handle(["id": 1, "op": "capture"], connection: 1).kind == "hard_denied")
        #expect(engine.handle(["id": 2, "op": "select", "bundle_id": "com.apple.TextEdit"], connection: 1).kind == "hard_denied")
    }

    @Test func gatesRefuseCaptureInOrder() {
        let (engine, fake) = capturedEngine()
        fake.onScreen.append(WindowInfo(id: 9, pid: 300, bundleID: "com.apple.SecurityAgent", layer: 1000, bounds: Rect(0, 0, 10, 10)))
        #expect(engine.handle(["id": 1, "op": "capture"], connection: 1).kind == "prompt_visible")
        fake.onScreen.removeLast()
        fake.state = SessionState(locked: true, secureInputPID: 7, accessibilityTrusted: true, screenCapturePermitted: true)
        #expect(engine.handle(["id": 2, "op": "capture"], connection: 1).kind == "locked")
        fake.state = SessionState(locked: false, secureInputPID: 7, accessibilityTrusted: true, screenCapturePermitted: true)
        let secure = engine.handle(["id": 3, "op": "capture"], connection: 1)
        #expect(secure.kind == "secure_input")
        #expect(secure.message.contains("owner pid 7"))
        fake.state = SessionState(locked: false, secureInputPID: nil, accessibilityTrusted: true, screenCapturePermitted: false)
        let before = fake.captures.count
        #expect(engine.handle(["id": 4, "op": "capture"], connection: 1).kind == "not_permitted")
        #expect(fake.captures.count == before)
    }

    @Test func repliesEchoRequestIDs() {
        let (engine, _) = armedEngine()
        #expect(engine.handle(["id": "req-42", "op": "status"], connection: 1)["id"] as? String == "req-42")
        #expect(engine.handle(["id": 43, "op": "nope"], connection: 1)["id"] as? Int == 43)
    }
}
