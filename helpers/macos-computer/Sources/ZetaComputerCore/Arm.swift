import Foundation

/// Arm, kill, and re-arm (design §9). The armed state and the app ceiling live in helper
/// memory; the only way to arm is a root-owned token that the user writes with sudo.
/// This file is the whole arm channel, so a different channel replaces only this file.
public enum Arm {
    /// What makes the helper lose its arm.
    public enum Event: Equatable {
        /// No arm has been accepted yet (fresh install or no ledger).
        case firstArm
        /// `zeta computer stop`.
        case userStop
        /// A safety rule stopped work: `focus_changed`, a hard-deny trip, or `killed`.
        case safetyStop(String)
        /// The helper process exited and started again with no stop in between.
        case helperRestart
    }

    /// The two candidate re-arm rules. The user picks one; the switch is `rule` below.
    public enum Rule {
        /// (a) sudo re-arm after every helper start, stop, or focus change.
        case afterEveryStartOrStop
        /// (b) sudo only for the first arm and after a user or safety stop; a plain helper
        /// restart keeps the arm (restored from the root-owned token plus the arm ledger).
        case afterStopOnly
    }

    /// The active rule. Changing it is the whole switch.
    public static let rule: Rule = .afterStopOnly

    public static func needsSudoRearm(_ event: Event, rule: Rule = Arm.rule) -> Bool {
        switch (rule, event) {
        case (.afterStopOnly, .helperRestart): return false
        default: return true
        }
    }

    /// A fresh token must have been written within this many seconds.
    public static let tokenMaxAge: Double = 120

    /// `lstat` facts about the token directory and file, read by the platform.
    public struct FileFacts: Equatable {
        public let ownerUID: UInt32
        public let mode: UInt16
        public let isSymlink: Bool
        public let mtime: Double
        public init(ownerUID: UInt32, mode: UInt16, isSymlink: Bool, mtime: Double) {
            self.ownerUID = ownerUID; self.mode = mode; self.isSymlink = isSymlink; self.mtime = mtime
        }
    }

    public struct TokenFacts: Equatable {
        public let directory: FileFacts
        public let file: FileFacts
        public let contents: Data
        public init(directory: FileFacts, file: FileFacts, contents: Data) {
            self.directory = directory; self.file = file; self.contents = contents
        }
    }

    public struct Token: Equatable {
        public let nonce: String
        public let apps: [String]
        public let mtime: Double
    }

    /// What the helper remembers to judge a token's freshness.
    public struct History: Equatable {
        public var helperStart: Double
        public var lastDisarm: Double?
        public var usedNonces: Set<String> = []
        public init(helperStart: Double, lastDisarm: Double? = nil) {
            self.helperStart = helperStart; self.lastDisarm = lastDisarm
        }
    }

    /// Checks the token for a user `arm {nonce}`.
    public static func accept(_ facts: TokenFacts?, nonce: String, history: History, now: Double) -> Result<Token, HelperFailure> {
        let token: Token
        switch owned(facts) {
        case .failure(let failure): return .failure(failure)
        case .success(let parsed): token = parsed
        }
        func refuse(_ why: String) -> Result<Token, HelperFailure> {
            .failure(HelperFailure(.notAllowed, "arm refused: \(why); run zeta computer arm again"))
        }
        guard token.nonce == nonce else { return refuse("the token nonce does not match") }
        guard !history.usedNonces.contains(nonce) else { return refuse("the token was already used") }
        guard now - token.mtime <= tokenMaxAge, token.mtime <= now + 1 else { return refuse("the token is stale") }
        guard token.mtime > history.helperStart else { return refuse("the token is older than the helper start") }
        if let lastDisarm = history.lastDisarm, token.mtime <= lastDisarm {
            return refuse("the token is older than the last stop")
        }
        return .success(token)
    }

    /// Ownership and content checks shared by `accept` and restore at start.
    static func owned(_ facts: TokenFacts?) -> Result<Token, HelperFailure> {
        func refuse(_ why: String) -> Result<Token, HelperFailure> {
            .failure(HelperFailure(.notAllowed, "arm refused: \(why); run zeta computer arm again"))
        }
        guard let facts else { return refuse("no arm token") }
        for (name, entry) in [("directory", facts.directory), ("token", facts.file)] {
            if entry.isSymlink { return refuse("the \(name) is a symlink") }
            if entry.ownerUID != 0 { return refuse("the \(name) is not owned by root") }
            if entry.mode & 0o022 != 0 { return refuse("the \(name) is group- or other-writable") }
        }
        guard let object = try? JSONSerialization.jsonObject(with: facts.contents) as? [String: Any],
              let nonce = object["nonce"] as? String, nonce.count >= 16,
              let apps = object["apps"] as? [String], apps.allSatisfy(isBundleID)
        else { return refuse("the token is malformed") }
        return .success(Token(nonce: nonce, apps: apps, mtime: facts.file.mtime))
    }

    public static func isBundleID(_ value: String) -> Bool {
        let parts = value.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count >= 2, value.count <= 255 else { return false }
        return parts.allSatisfy { part in
            !part.isEmpty && part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }
        }
    }

    /// The helper's own record of the last arm, kept in `~/.zeta/computer/arm-ledger.json`.
    /// Rule (b) restores an arm at start only when this record names the token's nonce as
    /// armed. A missing or unreadable ledger means disarmed. It is user-writable: a same-uid
    /// agent that rewrites it on purpose can undo a stop under rule (b) (residual risk).
    public struct Ledger: Equatable {
        public let nonce: String
        public let armed: Bool
        public init(nonce: String, armed: Bool) { self.nonce = nonce; self.armed = armed }

        public func encoded() -> Data {
            let object: [String: Any] = ["nonce": nonce, "state": armed ? "armed" : "stopped"]
            return (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])) ?? Data()
        }

        public static func decode(_ data: Data?) -> Ledger? {
            guard let data, let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let nonce = object["nonce"] as? String, let state = object["state"] as? String,
                  state == "armed" || state == "stopped" else { return nil }
            return Ledger(nonce: nonce, armed: state == "armed")
        }
    }

    /// The arm to restore when the helper starts, or nil (disarmed).
    public static func restoreAtStart(_ facts: TokenFacts?, ledger: Data?, rule: Rule = Arm.rule) -> Token? {
        guard !needsSudoRearm(.helperRestart, rule: rule),
              case .success(let token) = owned(facts),
              let record = Ledger.decode(ledger), record.armed, record.nonce == token.nonce
        else { return nil }
        return token
    }
}
