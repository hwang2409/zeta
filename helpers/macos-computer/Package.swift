// swift-tools-version:6.0
// ZetaComputer: the macOS computer-use helper (ZETA-553).
// ZetaComputerCore holds all policy and is pure Foundation, so `swift test` runs without
// a GUI session, Accessibility, or Screen Recording. ZetaComputer is the app: the macOS
// adapters behind the core's `Platform` protocol and the socket server.
import PackageDescription

let package = Package(
    name: "ZetaComputer",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "ZetaComputerCore"),
        .executableTarget(
            name: "ZetaComputer",
            dependencies: ["ZetaComputerCore"],
            linkerSettings: [
                .linkedFramework("AppKit"), .linkedFramework("ApplicationServices"),
                .linkedFramework("ScreenCaptureKit"), .linkedFramework("ImageIO"),
            ]
        ),
        .testTarget(name: "ZetaComputerCoreTests", dependencies: ["ZetaComputerCore"]),
    ],
    swiftLanguageModes: [.v5]
)
