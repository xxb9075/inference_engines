import Foundation
import Metal
import QuartzCore

/// The way the program gets the compiled kernel.
enum LibrarySource: String, Codable {
  /// Compile the MSL text of `Kernels/linear_gelu.metal` at run time (`makeLibrary(source:options:)`).
  case source
  /// Load `default.metallib`, which SwiftPM compiled at build time (`makeDefaultLibrary(bundle:)`).
  case metallib
}

/// The host time of each setup stage, in milliseconds.
struct SetupTimes: Codable {
  var deviceMs = 0.0
  var queueMs = 0.0
  var libraryMs = 0.0
  var functionMs = 0.0
  var pipelineMs = 0.0
  var buffersMs = 0.0
}

/// The objects that one dispatch needs, made once per process.
struct Setup {
  let device: MTLDevice
  let queue: MTLCommandQueue
  let pipeline: MTLComputePipelineState
  var times = SetupTimes()
}

/// The MSL file next to this source file. The run-time compile path reads it.
let kernelSourceURL = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
  .appendingPathComponent("Kernels/linear_gelu.metal")

/// Runs `body` and returns its result with the host time that it took, in milliseconds.
func timed<T>(_ body: () throws -> T) rethrows -> (T, Double) {
  let start = CACurrentMediaTime()
  let value = try body()
  return (value, (CACurrentMediaTime() - start) * 1e3)
}

/// Makes the device, the command queue, the library, the function, and the pipeline state, and times each stage.
func makeSetup(library source: LibrarySource) throws -> Setup {
  var times = SetupTimes()
  let (maybeDevice, deviceMs) = timed { MTLCreateSystemDefaultDevice() }
  guard let device = maybeDevice else { throw HarnessError.noDevice }
  times.deviceMs = deviceMs
  let (maybeQueue, queueMs) = timed { device.makeCommandQueue() }
  guard let queue = maybeQueue else { throw HarnessError.noResource("command queue") }
  times.queueMs = queueMs

  let library: MTLLibrary
  switch source {
  case .source:
    let text = try String(contentsOf: kernelSourceURL, encoding: .utf8)
    (library, times.libraryMs) = try timed { try device.makeLibrary(source: text, options: nil) }
  case .metallib:
    (library, times.libraryMs) = try timed { try device.makeDefaultLibrary(bundle: Bundle.module) }
  }
  let (maybeFunction, functionMs) = timed { library.makeFunction(name: "linear_gelu") }
  guard let function = maybeFunction else { throw HarnessError.noResource("function linear_gelu") }
  times.functionMs = functionMs
  let (pipeline, pipelineMs) = try timed { try device.makeComputePipelineState(function: function) }
  times.pipelineMs = pipelineMs
  return Setup(device: device, queue: queue, pipeline: pipeline, times: times)
}

enum HarnessError: Error {
  case noDevice
  case noResource(String)
  case badArgument(String)
}
