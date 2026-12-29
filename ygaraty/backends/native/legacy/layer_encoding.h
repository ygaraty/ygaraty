#pragma once
#import <Metal/Metal.h>

// Append a block's dispatches to a serial encoder. Residual rows are updated
// in place. Only the owner of the completed submission advances the KV cursor.
void delta_encode(void *layer, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> residual, unsigned rows);
void attention_encode(void *layer, id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> residual, unsigned rows);
unsigned attention_remaining(void *layer);
void attention_advance(void *layer, unsigned rows);
