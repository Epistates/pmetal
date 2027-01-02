// swift-tools-version: 5.10
import Foundation
import PackageDescription

let packageDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let xcframeworkPath = packageDir.appendingPathComponent("build/PMetal.xcframework").path
let hasXCFramework = FileManager.default.fileExists(atPath: xcframeworkPath)

var packageTargets: [Target] = [
    .target(
        name: "PMetalKit",
        dependencies: [hasXCFramework ? "PMetalFFI" : "CPMetal"],
        path: "swift/Sources/PMetalKit",
        linkerSettings: [
            .linkedFramework("Metal"),
            .linkedFramework("Foundation"),
            .linkedFramework("Accelerate"),
            .linkedLibrary("c++"),
        ]
    ),
    .testTarget(
        name: "PMetalKitTests",
        dependencies: ["PMetalKit"],
        path: "swift/Tests/PMetalKitTests"
    ),
]

if hasXCFramework {
    packageTargets.insert(
        .binaryTarget(
            name: "PMetalFFI",
            path: "build/PMetal.xcframework"
        ),
        at: 0
    )
} else {
    packageTargets.insert(
        .systemLibrary(
            name: "CPMetal",
            path: "include"
        ),
        at: 0
    )
}

let package = Package(
    name: "PMetalKit",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
        .macCatalyst(.v17),
    ],
    products: [
        .library(
            name: "PMetalKit",
            targets: ["PMetalKit"]
        ),
    ],
    targets: packageTargets
)
