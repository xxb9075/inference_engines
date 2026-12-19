// swift-tools-version: 6.4

import PackageDescription

let package = Package(
  name: "gelu_stages",
  // Metal 4 types (e.g. MTLGPUFamily.metal4) need macOS 26.
  platforms: [.macOS(.v26)],
  targets: [
    // SwiftPM compiles Kernels/*.metal into default.metallib of the resource bundle (Bundle.module).
    .executableTarget(
      name: "gelu_stages",
      resources: [.process("Kernels")],
      swiftSettings: [
        .enableUpcomingFeature("ApproachableConcurrency")
      ],
    )
  ]
)
