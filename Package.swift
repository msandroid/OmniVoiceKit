// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "OmniVoiceKit",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(name: "OmniVoiceKit", targets: ["OmniVoiceKit"]),
    ],
    targets: [
        .target(
            name: "OmniVoiceKit",
            dependencies: [],
            path: "Sources/OmniVoiceKit",
            resources: [
                .process("Resources"),
            ]
        ),
        .testTarget(
            name: "OmniVoiceKitTests",
            dependencies: ["OmniVoiceKit"],
            path: "Tests/OmniVoiceKitTests",
            resources: [
                .copy("Fixtures"),
            ]
        ),
    ]
)
