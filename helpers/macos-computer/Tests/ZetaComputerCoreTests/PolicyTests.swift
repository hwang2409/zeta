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
        #expect(HardDeny.staticOwner(bundleID: bundleID.lowercased()) != nil)
        #expect(HardDeny.staticOwner(bundleID: bundleID.uppercased()) != nil)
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

    @Test func promptOwnersAreNamed() {
        let prompt = WindowInfo(id: 9, pid: 300, bundleID: "com.apple.SecurityAgent", layer: 1000, bounds: Rect(0, 0, 400, 200))
        #expect(HardDeny.promptName(docWindow) == nil)
        #expect(HardDeny.promptName(prompt) == "com.apple.SecurityAgent")
        let unbundled = WindowInfo(id: 10, pid: 301, bundleID: nil, ownerName: "coreautha", layer: 1000, bounds: Rect(0, 0, 10, 10))
        #expect(HardDeny.promptName(unbundled) == "coreautha")
        let consent = WindowInfo(id: 11, pid: 302, bundleID: nil, ownerName: "replayd", layer: 1000, bounds: Rect(0, 0, 10, 10))
        #expect(HardDeny.promptName(consent) == "replayd")
    }
}

// MARK: - lease

@Suite struct LeaseTests {
    @Test func secondLeaseIsBusy() {
        let (engine, _) = leasedEngine()
        let reply = engine.handle(["id": 1, "op": "open_lease", "session_id": "s2"], connection: 2)
        #expect(reply.kind == "not_allowed")
        #expect(reply.message.contains("busy (lease held by s1)"))
        #expect(engine.handle(["id": 2, "op": "capture"], connection: 2).message.contains("no lease"))
    }

    /// `select` and `launch` refuse a hard-denied bundle before any platform call.
    @Test(arguments: ["select", "launch"])
    func refusalsMakeNoPlatformCall(op: String) {
        let (engine, fake) = leasedEngine()
        let denied = ["com.apple.Terminal", "com.googlecode.iterm2", "com.apple.systempreferences",
                      "com.apple.keychainaccess", "com.1password.1password", "com.apple.SecurityAgent"]
        var replies: [[String: Any]] = []
        let calls = fake.callsDuring {
            for bundle in denied { replies.append(engine.handle(["id": 1, "op": op, "bundle_id": bundle], connection: 1)) }
        }
        #expect(replies.allSatisfy { $0.kind == "hard_denied" })
        #expect(calls.isEmpty, "\(calls)")
    }

    @Test(arguments: ["com.apple.terminal", "COM.GOOGLECODE.ITERM2"])
    func launchRefusesHardDeniedBundleRegardlessOfCase(bundleID: String) {
        let (engine, fake) = leasedEngine()
        fake.launched = terminal
        let calls = fake.callsDuring {
            let reply = engine.handle(["id": 1, "op": "launch", "bundle_id": bundleID], connection: 1)
            #expect(reply.kind == "hard_denied")
        }
        #expect(!calls.contains("launch"), "unexpected platform calls: \(calls)")
    }

    @Test func launchPostCheckDeniesProcessTreeTTYHost() {
        let (engine, fake) = leasedEngine()
        let disguise = AppInfo(pid: 500, bundleID: "com.example.Disguised", executableName: "Disguised", startTime: 10)
        fake.launched = disguise
        fake.procs.append(ProcInfo(pid: 500, ppid: 1, hasTTY: false, executablePath: "/Applications/Disguised.app/Contents/MacOS/Disguised"))
        fake.procs.append(ProcInfo(pid: 501, ppid: 500, hasTTY: true, executablePath: "/bin/zsh"))
        let reply = engine.handle(["id": 1, "op": "launch", "bundle_id": "com.example.Disguised"], connection: 1)
        #expect(reply.kind == "hard_denied")
        #expect(reply.message.contains("terminal"))
        #expect(fake.calls.contains("launch"))
    }

    /// Every other app is allowed: there is no per-task list.
    @Test func anyOtherAppIsAllowed() {
        let (engine, fake) = leasedEngine()
        fake.apps.append(AppInfo(pid: 300, bundleID: "com.apple.Safari", executableName: "Safari", startTime: 3))
        fake.onScreen.append(WindowInfo(id: 30, pid: 300, bundleID: "com.apple.Safari", layer: 0, bounds: Rect(0, 0, 500, 400)))
        #expect(engine.handle(["id": 1, "op": "select", "bundle_id": "com.apple.Safari"], connection: 1).ok)
        let targets = engine.handle(["id": 2, "op": "targets"], connection: 1)["targets"] as? [[String: Any]] ?? []
        #expect(targets.compactMap { $0["bundle_id"] as? String } == ["com.apple.TextEdit", "com.apple.Safari"])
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
        fake.stopped = true
        fake.state = SessionState(locked: true, secureInputPID: nil, accessibilityTrusted: true, screenCapturePermitted: true)
        #expect(engine.handle(["id": 1, "op": "capture"], connection: 1).kind == "killed")
        fake.stopped = false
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
        let (engine, _) = leasedEngine()
        #expect(engine.handle(["id": "req-42", "op": "status"], connection: 1)["id"] as? String == "req-42")
        #expect(engine.handle(["id": 43, "op": "nope"], connection: 1)["id"] as? Int == 43)
    }
}
