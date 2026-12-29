// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "PMetalKit",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "PMetalKit",
            targets: ["PMetalKit"]
        ),
    ],
    targets: [
        .systemLibrary(
            name: "CPMetal",
            path: "include"
        ),
        .target(
            name: "PMetalKit",
            dependencies: ["CPMetal"],
            path: "swift/Sources/PMetalKit",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("Foundation"),
                .linkedFramework("Accelerate"),
                .linkedLibrary("c++"),
            ]
        ),
    ]
)
