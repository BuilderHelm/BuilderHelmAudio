// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "BuilderHelmAudio",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [
        .library(name: "BuilderHelmAudio", targets: ["BuilderHelmAudio"]),
        .executable(name: "bhaudio", targets: ["bhaudio"]),
    ],
    targets: [
        // CoreML + Accelerate Parakeet runtime, shared with the BuilderHelm model repositories.
        .target(name: "ParakeetRuntime", swiftSettings: [.swiftLanguageMode(.v5)]),
        .target(name: "BuilderHelmFastCluster", publicHeadersPath: "include"),
        .target(name: "BuilderHelmAudio", dependencies: ["ParakeetRuntime", "BuilderHelmFastCluster"],
                resources: [.copy("PrivacyInfo.xcprivacy"), .copy("FluidAudio-LICENSE.txt"),
                            .copy("fastcluster-LICENSE.txt"), .copy("vbx-LICENSE.txt")]),
        .executableTarget(name: "bhaudio", dependencies: ["BuilderHelmAudio"]),
        .testTarget(name: "BuilderHelmAudioTests", dependencies: ["BuilderHelmAudio", "ParakeetRuntime"], resources: [.copy("Fixtures")]),
    ],
    cxxLanguageStandard: .cxx17
)
