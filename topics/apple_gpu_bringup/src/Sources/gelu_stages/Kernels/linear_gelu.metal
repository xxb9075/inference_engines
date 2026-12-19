#include <metal_stdlib>
using namespace metal;

/// The shapes of one call: A is [M, K], X is [K, N], B is [M], Y is [M, N], all row-major float32.
struct Shape {
  uint m;
  uint k;
  uint n;
};

/// Y = gelu(A X + B), with the tanh form of GELU. One thread computes one element Y[row, col].
///
/// The grid is (N, M): `gid.x` is the column along N and `gid.y` is the row along M. The threads of one
/// SIMD group have neighbouring columns, so they read neighbouring X[i, col] and write neighbouring Y[row, col].
kernel void linear_gelu(device const float *a [[buffer(0)]], device const float *x [[buffer(1)]],
                        device const float *b [[buffer(2)]], device float *y [[buffer(3)]],
                        constant Shape &shape [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x;
  const uint row = gid.y;
  if (row >= shape.m || col >= shape.n) {
    return;
  }
  float v = b[row];
  for (uint i = 0; i < shape.k; ++i) {
    v += a[row * shape.k + i] * x[i * shape.n + col];
  }
  // gelu(v) = 0.5 v (1 + tanh(sqrt(2 / pi) (v + 0.044715 v^3)))
  const float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
  y[row * shape.n + col] = 0.5f * v * (1.0f + precise::tanh(inner));
}
