import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers
import ZetaComputerCore

/// ScreenCaptureKit capture of the hit-set windows only, without a raise. Every call is
/// made only after `CGPreflightScreenCaptureAccess()` (it never prompts).
enum Capture {
    static func capture(windows ids: [UInt32], rect: Rect, scale: Double) throws -> CapturedImage {
        guard CGPreflightScreenCaptureAccess() else {
            throw HelperFailure(.notPermitted, "Screen Recording is not granted; run zeta computer setup")
        }
        let image = try blocking {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            let target = CGRect(x: rect.x, y: rect.y, width: rect.width, height: rect.height)
            guard let display = content.displays.first(where: { CGDisplayBounds($0.displayID).intersects(target) }) else {
                throw HelperFailure(.unsupported, "the target window is not on a display")
            }
            let windows = content.windows.filter { ids.contains($0.windowID) }
            guard !windows.isEmpty else {
                throw HelperFailure(.stale, "the target window is gone; select it again")
            }
            let filter = SCContentFilter(display: display, including: windows)
            let bounds = CGDisplayBounds(display.displayID)
            let config = SCStreamConfiguration()
            config.sourceRect = CGRect(x: target.minX - bounds.minX, y: target.minY - bounds.minY,
                                       width: target.width, height: target.height)
            config.width = Int((target.width * scale).rounded())
            config.height = Int((target.height * scale).rounded())
            config.showsCursor = false
            return try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
        }
        return CapturedImage(pngBase64: try png(image).base64EncodedString(), width: image.width, height: image.height)
    }

    static func png(_ image: CGImage) throws -> Data {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            throw HelperFailure(.internal, "png encoder unavailable")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw HelperFailure(.internal, "png encode failed") }
        return data as Data
    }

    /// Runs async ScreenCaptureKit work from the serial action queue.
    static func blocking<T>(_ work: @escaping () async throws -> T) throws -> T {
        let done = DispatchSemaphore(value: 0)
        var result: Result<T, Error>?
        Task.detached {
            do { result = .success(try await work()) } catch { result = .failure(error) }
            done.signal()
        }
        guard done.wait(timeout: .now() + 10) == .success, let result else {
            throw HelperFailure(.internal, "screen capture timed out")
        }
        return try result.get()
    }
}
