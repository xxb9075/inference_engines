import Metal

/// The facts of the GPU that a record needs.
struct DeviceInfo: Codable {
  let name: String
  let hasUnifiedMemory: Bool
  let threadExecutionWidth: Int
  let maxTotalThreadsPerThreadgroup: Int
  let supportsMetal4: Bool

  init(_ setup: Setup) {
    name = setup.device.name
    hasUnifiedMemory = setup.device.hasUnifiedMemory
    threadExecutionWidth = setup.pipeline.threadExecutionWidth
    maxTotalThreadsPerThreadgroup = setup.pipeline.maxTotalThreadsPerThreadgroup
    supportsMetal4 = setup.device.supportsFamily(.metal4)
  }
}

/// The JSON that one `run` prints.
struct RunReport: Codable {
  let device: DeviceInfo
  let library: LibrarySource
  let shape: Shape
  let threadgroup: [Int]
  /// The first `warmup` entries of `dispatches` are the warm-up.
  let warmup: Int
  let setup: SetupTimes
  let dispatches: [DispatchTimes]
  /// The largest |Y_gpu − Y_cpu| over the sampled elements. The CPU computes in Double.
  let maxAbsError: Double
}

/// Fixed inputs from a linear congruential generator, so that every run uses the same values.
///
/// A has the scale sqrt(3 / K), so A X + B has a standard deviation of about 0.6 and GELU works in its curved part.
struct Inputs {
  let shape: Shape
  let a: [Float]
  let x: [Float]
  let b: [Float]

  init(shape: Shape, seed: UInt64) {
    var state = seed
    func next() -> Float {
      state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
      return Float(state >> 40) / Float(1 << 24) * 2 - 1
    }
    let (m, k, n) = (Int(shape.m), Int(shape.k), Int(shape.n))
    let scale = (3 / Float(k)).squareRoot()
    self.shape = shape
    a = (0..<(m * k)).map { _ in next() * scale }
    x = (0..<(k * n)).map { _ in next() }
    b = (0..<m).map { _ in next() * 0.5 }
  }

  /// Compares `y` with a Double computation on the CPU at `samples` evenly spaced elements.
  func maxAbsError(_ y: [Float], samples: Int) -> Double {
    let (m, k, n) = (Int(shape.m), Int(shape.k), Int(shape.n))
    let step = max(1, (m * n) / samples)
    var worst = 0.0
    for index in stride(from: 0, to: m * n, by: step) {
      let (row, col) = (index / n, index % n)
      var v = Double(b[row])
      for i in 0..<k { v += Double(a[row * k + i]) * Double(x[i * n + col]) }
      let reference = 0.5 * v * (1 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
      worst = max(worst, abs(reference - Double(y[index])))
    }
    return worst
  }
}
