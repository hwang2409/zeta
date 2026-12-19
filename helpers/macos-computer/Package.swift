// swift-tools-version:6.0
// ZetaComputer: the macOS computer-use helper (ZETA-553).
// ZetaComputerCore holds all policy and is pure Foundation, so `swift test` runs without
// a GUI session, Accessibility, or Screen Recording.
import PackageDescription

let package = Package(
    name: "ZetaComputer",
    platforms: [.macOS(.v14)],
    targets: [
        .target(name: "ZetaComputerCore"),
        .testTarget(name: "ZetaComputerCoreTests", dependencies: ["ZetaComputerCore"]),
    ],
    swiftLanguageModes: [.v5]
)
