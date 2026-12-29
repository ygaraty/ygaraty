kernel void causal_conv(device float *qkv, device const float *weights,
                        device float *history, uint ch [[thread_position_in_grid]]) {
    constexpr uint channels = 6144;
    float now = qkv[ch];
    float value = now*weights[ch*4+3];
    for (uint i=0; i<3; ++i) value += history[i*channels+ch]*weights[ch*4+i];
    history[ch] = history[channels+ch];
    history[channels+ch] = history[2*channels+ch];
    history[2*channels+ch] = now;
    qkv[ch] = value/(1+exp(-value));
}

// One thread owns one value column of one head's 128 x 128 state matrix.
kernel void gated_recurrence(device const float *qkv, device const float *z,
    device const float *alpha, device const float *beta, device const float *decay_weight,
    device const float *dt_bias, device const float *scale, device float *state,
    device float *mixed, uint head [[threadgroup_position_in_grid]],
    uint col [[thread_index_in_threadgroup]]) {
    threadgroup float q[128], k[128], partial[4];
    uint idx = head*128+col;
    q[col] = qkv[idx];
    k[col] = qkv[2048+idx];
    float qnorm = rsqrt(group_total(q[col]*q[col],partial,col,128)+1e-6f)*rsqrt(128.0f);
    float knorm = rsqrt(group_total(k[col]*k[col],partial,col,128)+1e-6f);
    float dt = alpha[head]+dt_bias[head];
    // The bundle stores -exp(A_log) directly.
    float decay = exp(decay_weight[head]*(dt>20 ? dt : log(1+exp(dt))));
    device float *column = state + head*128*128+col;
    float prediction = 0;
    for (uint i=0; i<128; ++i) prediction += column[i*128]*decay*k[i]*knorm;
    float correction = (1.0f/(1+exp(-beta[head])))*(qkv[4096+idx]-prediction);
    float readout = 0;
    for (uint i=0; i<128; ++i) {
        float v = column[i*128]*decay+k[i]*knorm*correction;
        column[i*128] = v;
        readout += v*q[i]*qnorm;
    }
    float rms = rsqrt(group_total(readout*readout,partial,col,128)/128+1e-6f);
    mixed[idx] = readout*rms*scale[col]*(z[idx]/(1+exp(-z[idx])));
}
