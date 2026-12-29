"""Causal Kimi Delta Attention. One SIMD group updates one value channel."""
import mlx.core as mx

_scan = mx.fast.metal_kernel(
    name="llada_delta_scan",
    input_names=["q", "k", "v", "decay", "beta", "initial"],
    output_names=["out", "state"],
    source="""
        uint lane = thread_position_in_grid.x;
        uint col = thread_position_in_grid.y;
        uint head = thread_position_in_grid.z;
        uint j = (head * 128 + col) * 128 + lane * 4;
        float4 s = float4(initial[j], initial[j+1], initial[j+2], initial[j+3]);
        for (uint t = 0; t < uint(q_shape[0]); ++t) {
            uint h = t * 16 + head;
            uint a = h * 128 + lane * 4;
            float4 key = float4(k[a], k[a+1], k[a+2], k[a+3]);
            float4 query = float4(q[a], q[a+1], q[a+2], q[a+3]);
            s *= float4(decay[a], decay[a+1], decay[a+2], decay[a+3]);
            float error = v[h * 128 + col] - simd_sum(dot(key, s));
            s += key * (beta[h] * error);
            float result = simd_sum(dot(query, s));
            if (lane == 0) out[h * 128 + col] = result;
        }
        state[j] = s.x;
        state[j+1] = s.y;
        state[j+2] = s.z;
        state[j+3] = s.w;
    """,
)


def scan(q, k, v, decay, beta, state):
    arrays = (q, k, v, decay, beta, state)
    if (q.shape[1:] != (16, 128) or state.shape != (16, 128, 128)
            or any(x.shape != q.shape for x in (k, v, decay)) or beta.shape != q.shape[:2]
            or any(x.dtype != mx.float32 for x in arrays)):
        raise ValueError("Expected 16 KDA heads with 128 channels")
    return _scan(inputs=[q, k, v, decay, beta, state], grid=(32, 128, 16),
                 threadgroup=(32, 4, 1), output_shapes=[q.shape, state.shape],
                 output_dtypes=[mx.float32, mx.float32])
