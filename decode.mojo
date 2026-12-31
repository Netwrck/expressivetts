"""Single-token grouped-query attention, BF16, head dimension 128."""
from max.gpu import block_idx, thread_idx
from max.gpu.primitives import warp
from max.gpu.host import DeviceContext
from std.math import exp
from std.memory import Pointer

comptime BF = Pointer[BFloat16, AnyOrigin[mut=True]]
comptime FP = Pointer[Float32, AnyOrigin[mut=True]]
comptime Mask = Pointer[UInt8, AnyOrigin[mut=True]]
comptime Vec = SIMD[DType.float32, 4]


def voice_tile(q: BF, k: BF, v: BF, mask: Mask, scratch: FP, dst: BF, size: Int64):
    var h = Int(block_idx.y)
    var lane = Int(thread_idx.x)
    var n = Int(size)
    var tile = Int(block_idx.x)
    var start = tile * 16
    var col = lane * 4
    var query = q.unsafe_load[width=4](128*h+col).cast[DType.float32]()
    var scores = SIMD[DType.float32,16](0)
    var peak = Float32(-3.4e38)
    var base = (h // 4 * n + start) * 128 + col
    comptime for j in range(16):
        if start+j < n and mask.unsafe_load(start+j) != 0:
            var key = k.unsafe_load[width=4](base+j*128).cast[DType.float32]()
            var dot = warp.sum((query*key).reduce_add()) * Float32(0.08838834764831845)
            scores[j] = dot
            peak = max(peak,dot)
    var total = Float32(0)
    var value = Vec(0)
    comptime for j in range(16):
        if start+j < n and mask.unsafe_load(start+j) != 0:
            var weight = exp(scores[j]-peak)
            total += weight
            value += Vec(weight)*v.unsafe_load[width=4](base+j*128).cast[DType.float32]()
    if n <= 16:
        dst.unsafe_store(h*128+col,(value / Vec(max(total,Float32(1)))).cast[DType.bfloat16]())
    else:
        var off = (h*((n+15)//16)+tile)*132
        scratch.unsafe_store(off+col,value)
        if lane == 0:
            scratch.unsafe_store(off+128,peak)
            scratch.unsafe_store(off+129,total)


def voice_merge(scratch: FP, dst: BF, count: Int64):
    var h = Int(block_idx.x)
    var col = Int(thread_idx.x)
    var base = h * Int(count) * 132
    var peak = Float32(-3.4e38)
    for j in range(Int(count)):
        peak = max(peak,scratch.unsafe_load(base+j*132+128))
    var total = Float32(0)
    var value = Float32(0)
    for j in range(Int(count)):
        var off = base+j*132
        var w = exp(scratch.unsafe_load(off+128)-peak)
        total += w*scratch.unsafe_load(off+129)
        value += w*scratch.unsafe_load(off+col)
    dst.unsafe_store(h*128+col,BFloat16(value/max(total,Float32(1))))


def main() raises:
    var ctx = DeviceContext()
    var x = ctx.enqueue_create_buffer[DType.bfloat16](4096)
    var mask = ctx.enqueue_create_buffer[DType.uint8](32)
    var scratch = ctx.enqueue_create_buffer[DType.float32](32*2*132)
    ctx.enqueue_function[voice_tile](x,x,x,mask,scratch,x,Int64(32),grid_dim=(2,32),block_dim=32)
    ctx.enqueue_function[voice_merge](scratch,x,Int64(2),grid_dim=32,block_dim=128)
