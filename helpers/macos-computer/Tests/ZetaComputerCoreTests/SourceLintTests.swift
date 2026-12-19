import Foundation
import Testing

/// Source lint (design §12): the helper never moves the real cursor, takes system key
/// focus, activates or raises an app, or reads the environment. Scans every Swift source
/// file of the package, comments included.
enum SourceLint {
    static let banned = [
        "cghidEventTap", ".post(tap:", "CGWarpMouseCursorPosition", "CGDisplayMoveCursorToPoint",
        "activate(", "activates = true", "kAXRaiseAction", "SLPSSetFrontProcess", "AXFrontmost", "getenv",
        "processInfo.environment",
    ]

    static func violations(in text: String) -> [String] {
        banned.filter { text.contains($0) }
    }

    static var sourcesDirectory: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Sources")
    }

    static func swiftFiles() throws -> [URL] {
        let enumerator = FileManager.default.enumerator(at: sourcesDirectory, includingPropertiesForKeys: nil)
        return (enumerator?.allObjects as? [URL] ?? []).filter { $0.pathExtension == "swift" }
    }
}

@Suite struct SourceLintTests {
    @Test func lintCatchesEachBannedCall() {
        #expect(SourceLint.violations(in: "event.post(tap: .cghidEventTap)") == ["cghidEventTap", ".post(tap:"])
        #expect(SourceLint.violations(in: "app.activate(options: [])") == ["activate("])
        #expect(SourceLint.violations(in: "config.activates = true") == ["activates = true"])
        #expect(SourceLint.violations(in: "let v = getenv(\"X\")") == ["getenv"])
        #expect(SourceLint.violations(in: "event.postToPid(pid)").isEmpty)
    }

    @Test func helperSourcesHaveNoBannedCall() throws {
        let files = try SourceLint.swiftFiles()
        #expect(files.count >= 7, "found \(files.count) files under \(SourceLint.sourcesDirectory.path)")
        for file in files {
            let found = SourceLint.violations(in: try String(contentsOf: file, encoding: .utf8))
            #expect(found.isEmpty, "\(file.lastPathComponent): \(found)")
        }
    }
}
