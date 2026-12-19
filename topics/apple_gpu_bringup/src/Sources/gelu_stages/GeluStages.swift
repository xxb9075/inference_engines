import Foundation
import Metal

/// Runs Y = gelu(A X + B) on the GPU once per dispatch and reports the time of each stage as JSON.
///
/// Build and run from the repository root:
///
///     swift build -c release --package-path topics/apple_gpu_bringup/src
///     $(swift build -c release --package-path topics/apple_gpu_bringup/src --show-bin-path)/gelu_stages \
///         run --library source --m 1024 --k 1024 --n 1024 --warmup 5 --repeats 20
///
/// `check --dir <dir>` reads `a.f32`, `x.f32`, `b.f32` from the directory, runs one dispatch, and writes `y.f32`.
@main
struct GeluStages {
  static func main() throws {
    var options = try Options(CommandLine.arguments.dropFirst())
    switch options.mode {
    case "run": try run(&options)
    case "check": try check(options)
    default: throw HarnessError.badArgument("mode must be run or check, not \(options.mode)")
    }
  }

  /// Times the setup stages one time and the dispatch stages for each warm-up and repeat, then prints one JSON object.
  static func run(_ options: inout Options) throws {
    let shape = options.shape
    var setup = try makeSetup(library: options.library)
    let inputs = Inputs(shape: shape, seed: 1)
    let (buffers, buffersMs) = try timed {
      try Buffers(device: setup.device, shape: shape, a: inputs.a, x: inputs.x, b: inputs.b)
    }
    setup.times.buffersMs = buffersMs
    var dispatches: [DispatchTimes] = []
    for _ in 0..<(options.warmup + options.repeats) {
      dispatches.append(try dispatch(setup, buffers, shape: shape, threadgroup: options.threadgroup))
    }
    let report = RunReport(
      device: DeviceInfo(setup),
      library: options.library,
      shape: shape,
      threadgroup: [options.threadgroup.width, options.threadgroup.height],
      warmup: options.warmup,
      setup: setup.times,
      dispatches: dispatches,
      maxAbsError: inputs.maxAbsError(buffers.output(shape), samples: 512))
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    print(String(decoding: try encoder.encode(report), as: UTF8.self))
  }

  /// Runs one dispatch on the inputs of a directory and writes Y next to them.
  static func check(_ options: Options) throws {
    guard let dir = options.dir else { throw HarnessError.badArgument("check needs --dir") }
    let shape = options.shape
    func read(_ name: String, _ count: Int) throws -> [Float] {
      let data = try Data(contentsOf: dir.appendingPathComponent(name))
      guard data.count == count * MemoryLayout<Float>.stride else {
        throw HarnessError.badArgument("\(name) has \(data.count) bytes, not \(count * 4)")
      }
      return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    let (m, k, n) = (Int(shape.m), Int(shape.k), Int(shape.n))
    let setup = try makeSetup(library: options.library)
    let buffers = try Buffers(
      device: setup.device, shape: shape, a: try read("a.f32", m * k), x: try read("x.f32", k * n),
      b: try read("b.f32", m))
    _ = try dispatch(setup, buffers, shape: shape, threadgroup: options.threadgroup)
    let y = buffers.output(shape)
    try y.withUnsafeBytes { try Data($0).write(to: dir.appendingPathComponent("y.f32")) }
  }
}

/// The command line: `<mode> [--library source|metallib] [--m M] [--k K] [--n N] [--tg WxH] [--warmup W]
/// [--repeats R] [--dir DIR]`.
struct Options {
  var mode = "run"
  var library = LibrarySource.source
  var shape = Shape(m: 1024, k: 1024, n: 1024)
  var threadgroup = MTLSize(width: 32, height: 8, depth: 1)
  var warmup = 5
  var repeats = 20
  var dir: URL?

  init<S: Collection<String>>(_ arguments: S) throws {
    var rest = Array(arguments)
    if let first = rest.first, !first.hasPrefix("--") { mode = rest.removeFirst() }
    while !rest.isEmpty {
      let flag = rest.removeFirst()
      guard let value = rest.first else { throw HarnessError.badArgument("\(flag) needs a value") }
      rest.removeFirst()
      switch flag {
      case "--library":
        guard let source = LibrarySource(rawValue: value) else { throw HarnessError.badArgument(value) }
        library = source
      case "--m": shape.m = try Self.number(value)
      case "--k": shape.k = try Self.number(value)
      case "--n": shape.n = try Self.number(value)
      case "--tg":
        let parts = value.split(separator: "x").compactMap { Int($0) }
        guard parts.count == 2 else { throw HarnessError.badArgument("--tg \(value)") }
        threadgroup = MTLSize(width: parts[0], height: parts[1], depth: 1)
      case "--warmup": warmup = Int(try Self.number(value))
      case "--repeats": repeats = Int(try Self.number(value))
      case "--dir": dir = URL(fileURLWithPath: value)
      default: throw HarnessError.badArgument("unknown flag \(flag)")
      }
    }
  }

  static func number(_ text: String) throws -> UInt32 {
    guard let value = UInt32(text) else { throw HarnessError.badArgument(text) }
    return value
  }
}
