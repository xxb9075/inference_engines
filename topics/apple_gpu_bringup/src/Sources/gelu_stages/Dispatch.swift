import Metal
import QuartzCore

/// The shapes of one call. The layout matches `struct Shape` of `linear_gelu.metal`.
struct Shape: Codable {
  var m: UInt32
  var k: UInt32
  var n: UInt32
}

/// The four buffers of one call: A [M, K], X [K, N], B [M], Y [M, N], float32, in memory that the CPU and the GPU share.
struct Buffers {
  let a: MTLBuffer
  let x: MTLBuffer
  let b: MTLBuffer
  let y: MTLBuffer

  init(device: MTLDevice, shape: Shape, a: [Float], x: [Float], b: [Float]) throws {
    func buffer(_ values: [Float]) throws -> MTLBuffer {
      guard
        let buffer = device.makeBuffer(
          bytes: values, length: values.count * MemoryLayout<Float>.stride, options: .storageModeShared)
      else { throw HarnessError.noResource("buffer") }
      return buffer
    }
    self.a = try buffer(a)
    self.x = try buffer(x)
    self.b = try buffer(b)
    let count = Int(shape.m) * Int(shape.n)
    guard let y = device.makeBuffer(length: count * MemoryLayout<Float>.stride, options: .storageModeShared) else {
      throw HarnessError.noResource("buffer")
    }
    self.y = y
  }

  /// A copy of Y, read through the shared memory.
  func output(_ shape: Shape) -> [Float] {
    let count = Int(shape.m) * Int(shape.n)
    return Array(UnsafeBufferPointer(start: y.contents().bindMemory(to: Float.self, capacity: count), count: count))
  }
}

/// The times of one dispatch. Host stamps come from `CACurrentMediaTime()`. The GPU stamps of the command buffer
/// are host times in seconds too (`MTLCommandBuffer.h`, `GPUStartTime`), so the differences below share one clock.
struct DispatchTimes: Codable {
  /// From the first call of the encode to `endEncoding()`, on the CPU.
  var encodeMs: Double
  /// From `commit()` to `GPUStartTime`.
  var submitMs: Double
  /// From `GPUStartTime` to `GPUEndTime`.
  var gpuMs: Double
  /// From `GPUEndTime` to the return of `waitUntilCompleted()`.
  var completeMs: Double
  /// From the first call of the encode to the return of `waitUntilCompleted()`.
  var totalMs: Double
}

/// Encodes one call of `linear_gelu`, commits it, waits for it, and times each stage.
func dispatch(_ setup: Setup, _ buffers: Buffers, shape: Shape, threadgroup: MTLSize) throws -> DispatchTimes {
  let start = CACurrentMediaTime()
  guard let commands = setup.queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() else {
    throw HarnessError.noResource("command buffer")
  }
  var shapeValue = shape
  encoder.setComputePipelineState(setup.pipeline)
  encoder.setBuffer(buffers.a, offset: 0, index: 0)
  encoder.setBuffer(buffers.x, offset: 0, index: 1)
  encoder.setBuffer(buffers.b, offset: 0, index: 2)
  encoder.setBuffer(buffers.y, offset: 0, index: 3)
  encoder.setBytes(&shapeValue, length: MemoryLayout<Shape>.stride, index: 4)
  // One thread per element of Y: the grid is N wide (columns) and M high (rows).
  encoder.dispatchThreads(
    MTLSize(width: Int(shape.n), height: Int(shape.m), depth: 1), threadsPerThreadgroup: threadgroup)
  encoder.endEncoding()
  let encoded = CACurrentMediaTime()
  commands.commit()
  commands.waitUntilCompleted()
  let done = CACurrentMediaTime()
  if let error = commands.error { throw error }
  return DispatchTimes(
    encodeMs: (encoded - start) * 1e3,
    submitMs: (commands.gpuStartTime - encoded) * 1e3,
    gpuMs: (commands.gpuEndTime - commands.gpuStartTime) * 1e3,
    completeMs: (done - commands.gpuEndTime) * 1e3,
    totalMs: (done - start) * 1e3)
}
