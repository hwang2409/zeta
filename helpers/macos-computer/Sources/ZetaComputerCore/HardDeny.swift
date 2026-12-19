import Foundation

/// The compiled hard deny (design §7, r3). No setting, flag, environment variable, or file
/// lifts it. Rule 1 is a static owner table; rule 2 walks the process tree.
public enum HardDeny {
    /// Normalizes a bundle id for case-insensitive comparison (LaunchServices ignores case).
    public static func normalizeBundleID(_ bundleID: String) -> String {
        bundleID.lowercased()
    }

    /// Rule 1 owners keyed by normalized (lowercased) bundle id. Ids marked "verified" were
    /// read from the Homebrew cask (`uninstall quit:` or the `Preferences/<id>.plist` zap
    /// path at Homebrew/homebrew-cask main, 2026-12-19); the rest are the vendor's
    /// documented id and are also caught by executable name.
    public static let ownerBundleIDs: [String: String] = Dictionary(
        uniqueKeysWithValues: rawOwnerBundleIDs.map { (normalizeBundleID($0.0), $0.1) }
    )

    private static let rawOwnerBundleIDs: [(String, String)] = [
        // terminals
        ("com.apple.Terminal", "terminal"),
        ("com.googlecode.iterm2", "terminal"),
        ("com.mitchellh.ghostty", "terminal"), // verified
        ("com.github.wez.wezterm", "terminal"), // verified
        ("org.alacritty", "terminal"), // verified
        ("net.kovidgoyal.kitty", "terminal"), // verified
        ("dev.warp.Warp-Stable", "terminal"), // verified
        ("co.zeit.hyper", "terminal"), // verified
        // remote-screen clients: they can show this desktop and its terminals
        ("com.apple.ScreenSharing", "remote screen"),
        ("com.apple.RemoteDesktop", "remote screen"),
        ("com.microsoft.rdc.macos", "remote screen"), // verified (Windows App)
        ("com.p5sys.jump.mac.viewer", "remote screen"),
        ("com.p5sys.jump.mac.viewer.web", "remote screen"), // verified
        ("com.realvnc.vncviewer", "remote screen"), // verified
        ("com.realvnc.rvncconnect", "remote screen"), // verified
        // GUI ssh clients
        ("com.termius-dmg.mac", "ssh client"), // verified
        ("com.termius.mac", "ssh client"),
        ("com.lemonmojo.RoyalTSX.App", "ssh client"), // verified
        ("com.panic.Prompt3", "ssh client"),
        ("com.panic.prompt", "ssh client"),
        // agent desktop apps and editors that host agent panels
        ("com.anthropic.claudefordesktop", "agent app"), // verified
        ("com.openai.chat", "agent app"), // verified
        ("com.openai.codex", "agent app"), // verified
        ("com.openai.sky.CUAService", "agent app"), // verified
        ("com.google.antigravity", "agent app"), // verified
        ("com.todesktop.230313mzl4w4u92", "agent app"), // Cursor
        ("com.exafunction.windsurf", "agent app"), // verified (Windsurf / Devin Desktop)
        ("com.microsoft.VSCode", "agent app"), // verified
        ("com.microsoft.VSCodeInsiders", "agent app"),
        ("dev.zed.Zed", "agent app"), // verified
        ("dev.zed.Zed-Preview", "agent app"),
        // settings and credential stores
        ("com.apple.systempreferences", "system settings"),
        ("com.apple.keychainaccess", "credential store"),
        ("com.apple.Passwords", "credential store"),
        ("com.1password.1password", "credential store"),
        ("com.agilebits.onepassword7", "credential store"),
        ("com.bitwarden.desktop", "credential store"), // verified
        ("org.keepassxc.keepassxc", "credential store"), // verified
        ("com.dashlane.Dashlane", "credential store"),
        ("com.lastpass.LastPass", "credential store"), // verified
        ("in.sinew.Enpass-Desktop", "credential store"), // verified
        ("me.proton.pass.electron", "credential store"), // verified
    ]

    /// Credential, permission (TCC), and capture-consent dialog owners, bundle id and
    /// executable name; either one matches. Input never goes to them: a click on one of
    /// their windows fails with `hard_denied` naming the dialog. Ported from cua `MACOS_PROMPT_OWNERS` (MIT, see
    /// THIRD_PARTY_NOTICES.md), plus credential agents and the helper itself. Unlike cua,
    /// every UserNotificationCenter window counts (no consent-alert filter): fail closed.
    public static let promptOwners: [(bundleID: String, executable: String)] = [
        ("com.apple.UserNotificationCenter", "UserNotificationCenter"),
        ("com.apple.SecurityAgent", "SecurityAgent"),
        ("com.apple.accessibility.universalAccessAuthWarn", "universalAccessAuthWarn"),
        ("com.apple.LocalAuthentication.UIAgent", "coreautha"),
        ("com.apple.coreservices.uiagent", "CoreServicesUIAgent"),
        ("com.apple.CoreLocationAgent", "CoreLocationAgent"),
        ("com.apple.AuthenticationServicesCore.AuthenticationServicesAgent", "AuthenticationServicesAgent"),
        ("com.apple.AuthenticationServicesUI", "AuthenticationServicesUI"),
        ("com.apple.replayd", "replayd"),
        ("com.apple.screencaptureui", "screencaptureui"),
        ("dev.zeta.computer-helper", "ZetaComputer"),
    ]
    static let promptOwnerBundleIDs = Set(promptOwners.map { normalizeBundleID($0.bundleID) })
    static let promptOwnerExecutables = Set(promptOwners.map(\.executable))

    static func isPromptOwner(bundleID: String?, executable: String?) -> Bool {
        if let bundleID, promptOwnerBundleIDs.contains(normalizeBundleID(bundleID)) { return true }
        if let executable, promptOwnerExecutables.contains(executable) { return true }
        return false
    }

    /// Executable names: the second key of rule 1, for builds with other bundle ids.
    public static let ownerExecutableNames: Set<String> = [
        "Terminal", "iTerm2", "ghostty", "wezterm-gui", "alacritty", "kitty", "Warp", "stable", "Hyper",
        "Screen Sharing", "Remote Desktop", "Windows App", "Microsoft Remote Desktop", "Jump Desktop",
        "VNC Viewer", "RealVNC Viewer", "Termius", "Royal TSX", "Secure ShellFish", "Prompt 3", "Prompt",
        "Claude", "ChatGPT", "Codex", "Antigravity", "Cursor", "Windsurf", "Devin", "Electron",
        "Code", "Code - Insiders", "zed", "Zed",
        "System Settings", "System Preferences", "Keychain Access", "Passwords", "1Password",
        "1Password 7", "Bitwarden", "KeePassXC", "Dashlane", "LastPass", "Enpass", "Proton Pass",
    ]

    /// Agent CLIs (rule 2): a descendant running one of these denies the app.
    public static let agentExecutables: Set<String> = ["zeta", "claude", "codex", "agy", "gemini"]

    /// Rule 1. Returns the reason, or nil when the app is not a static owner.
    public static func staticOwner(bundleID: String, executableName: String? = nil) -> String? {
        if let reason = ownerBundleIDs[normalizeBundleID(bundleID)] { return reason }
        if isPromptOwner(bundleID: bundleID, executable: executableName) { return "prompt owner" }
        if let executableName, ownerExecutableNames.contains(executableName) { return "denied executable" }
        return nil
    }

    /// Rule 2. Deny `root` when it or any descendant has a controlling tty or runs an agent.
    public static func processTreeReason(root: Int32, table: [ProcInfo]) -> String? {
        var children: [Int32: [ProcInfo]] = [:]
        var byPID: [Int32: ProcInfo] = [:]
        for proc in table {
            children[proc.ppid, default: []].append(proc)
            byPID[proc.pid] = proc
        }
        var queue: [ProcInfo] = byPID[root].map { [$0] } ?? []
        var seen: Set<Int32> = []
        while let proc = queue.popLast() {
            guard seen.insert(proc.pid).inserted else { continue }
            if proc.hasTTY { return "process \(proc.pid) has a terminal" }
            if isAgent(executablePath: proc.executablePath) { return "process \(proc.pid) runs an agent" }
            queue.append(contentsOf: children[proc.pid] ?? [])
        }
        return nil
    }

    static func isAgent(executablePath path: String) -> Bool {
        let name = (path as NSString).lastPathComponent
        if agentExecutables.contains(name) { return true }
        // a python under a zeta install or worktree
        guard name.hasPrefix("python") else { return false }
        return path.contains("/zeta/") || path.contains("/.worktrees/") || path.contains("/.venv/")
    }

    /// Rules 1 and 2 for a running app.
    public static func reason(for app: AppInfo, table: [ProcInfo]) -> String? {
        staticOwner(bundleID: app.bundleID, executableName: app.executableName)
            ?? processTreeReason(root: app.pid, table: table)
    }

    /// The dialog name when `window` belongs to a prompt owner.
    public static func promptName(_ window: WindowInfo) -> String? {
        guard isPromptOwner(bundleID: window.bundleID, executable: window.ownerName) else { return nil }
        return window.ownerName.isEmpty ? (window.bundleID ?? "pid \(window.pid)") : window.ownerName
    }

    public static func isBundleID(_ value: String) -> Bool {
        let parts = value.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count >= 2, value.count <= 255 else { return false }
        return parts.allSatisfy { part in
            !part.isEmpty && part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }
        }
    }
}
