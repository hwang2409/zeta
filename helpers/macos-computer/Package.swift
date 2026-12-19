// swift-tools-version:6.0
// ZetaComputer: the macOS computer-use helper (ZETA-553).
// ZetaComputerCore holds all policy and is pure Foundation, so `swift test` runs without
// a GUI session, Accessibility, or Screen Recording. ZetaComputer is the app: the macOS
// adapters behind the core's `Platform` protocol and the socket server.
// Under Command Line Tools (where swift-testing is outside the default search paths), pass:
//   CLT=/Library/Developer/CommandLineTools/Library/Developer
//   swift test -Xswiftc -F$CLT/Frameworks -Xlinker -F$CLT/Frameworks -Xlinker -rpath -Xlinker $CLT/Frameworks -Xlinker -rpath -Xlinker $CLT/usr/lib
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
