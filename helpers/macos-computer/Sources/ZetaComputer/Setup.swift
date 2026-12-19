import ApplicationServices
import CoreGraphics
import Foundation
import ScreenCaptureKit

/// One-shot permission and capture-consent setup entry point (`ZetaComputer setup [--result <path>]`).
///
/// The CLI launches this through LaunchServices so TCC attributes the Accessibility, Screen
/// Recording, and ScreenCaptureKit prompts to `ZetaComputer.app` rather than the caller's terminal:
///
///     open -n -g -a ~/Applications/ZetaComputer.app --args setup --result <path>
///
/// Setup never posts input events, brings any app forward, or moves the cursor.
enum Setup {
    static func run(arguments: [String]) -> Int32 {
        var resultPath: String?
        var index = 0
        while index < arguments.count {
            if arguments[index] == "--result", index + 1 < arguments.count {
                resultPath = arguments[index + 1]
                index += 2
            } else {
                FileHandle.standardError.write(Data("usage: ZetaComputer setup [--result <path>]\n".utf8))
                return 2
            }
        }

        let promptKey = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        let accessibility = AXIsProcessTrustedWithOptions([promptKey: true] as CFDictionary)

        _ = CGRequestScreenCaptureAccess()
        let screenRecording = CGPreflightScreenCaptureAccess()

        let captureConsent: String
        if screenRecording {
            captureConsent = captureOneFrame()
        } else {
            captureConsent = "not_attempted"
        }

        let payload: [String: Any] = [
            "accessibility": accessibility,
            "screen_recording": screenRecording,
            "capture_consent": captureConsent,
        ]
        guard var data = try? JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]) else {
            FileHandle.standardError.write(Data("ZetaComputer setup: failed to encode result\n".utf8))
            return 1
        }
        data.append(0x0A)

        if let resultPath {
            let url = URL(fileURLWithPath: resultPath)
            do {
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try data.write(to: url, options: .atomic)
            } catch {
                FileHandle.standardError.write(Data("ZetaComputer setup: failed to write \(resultPath): \(error)\n".utf8))
                return 1
            }
        }

        FileHandle.standardOutput.write(data)
        return 0
    }

    /// Captures and discards a single frame of the main display via ScreenCaptureKit so the
    /// system capture-consent prompt appears during interactive setup rather than unattended use.
    private static func captureOneFrame() -> String {
        let done = DispatchSemaphore(value: 0)
        var outcome = "failed: screen capture timed out"
        Task.detached {
            do {
                let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
                let mainID = CGMainDisplayID()
                guard let display = content.displays.first(where: { $0.displayID == mainID }) ?? content.displays.first else {
                    outcome = "failed: no display available"
                    done.signal()
                    return
                }
                let filter = SCContentFilter(display: display, excludingWindows: [])
                let config = SCStreamConfiguration()
                config.width = max(1, display.width)
                config.height = max(1, display.height)
                config.showsCursor = false
                _ = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
                outcome = "recorded"
            } catch {
                outcome = "failed: \(error.localizedDescription)"
            }
            done.signal()
        }
        _ = done.wait(timeout: .now() + 60)
        return outcome
    }
}
