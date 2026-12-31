"""Single-stream inference kernels, built with contraction disabled."""
from max.gpu import block_idx, thread_idx
from max.gpu.primitives import warp
from max.gpu.host import DeviceContext
from std.math import sin
from std.memory import Pointer

comptime BF = Pointer[BFloat16, AnyOrigin[mut=True]]
comptime FP = Pointer[Float32, AnyOrigin[mut=True]]
comptime I32 = Pointer[Int32, AnyOrigin[mut=True]]
comptime I64 = Pointer[Int64, AnyOrigin[mut=True]]


def voice_append(k: BF, v: BF, keys: BF, values: BF, pos: I32, capacity: Int64, wide: Int64):
    var p = Int(pos.unsafe_load(0))
    if wide != 0:
        p = Int(pos.unsafe_bitcast[Int64]().unsafe_load(0))
    if p < 0 or p >= Int(capacity):
        return
    var h = Int(block_idx.x)
    var col = Int(thread_idx.x)*4
    var slot = (h*Int(capacity)+p)*128+col
    keys.unsafe_store[alignment=8](slot,k.unsafe_load[width=4,alignment=8](h*128+col))
    values.unsafe_store[alignment=8](slot,v.unsafe_load[width=4,alignment=8](h*128+col))


def voice_gate(gate: BF, up: BF, lut: BF, dst: BF):
    var col = (Int(block_idx.x)*128 + Int(thread_idx.x))*4
    var bits = gate.unsafe_bitcast[UInt16]().unsafe_load[width=4,alignment=8](col)
    var act = SIMD[DType.bfloat16,4](0)
    comptime for j in range(4):
        act[j] = lut.unsafe_load(Int(bits[j]))
    dst.unsafe_store[alignment=8](col,act*up.unsafe_load[width=4,alignment=8](col))


def voice_draw(prob: BF, index: I64, noise: BF, log_lut: BF, dst: I32, count: Int64):
    var i = Int(thread_idx.x)
    var score = Float32(-1)
    if i < Int(count):
        var bits = noise.unsafe_bitcast[UInt16]().unsafe_load(i)
        var divisor = log_lut.unsafe_load(Int(bits))
        score = Float32(BFloat16(Float32(prob.unsafe_load(i))/Float32(divisor)))
    var peak = warp.max(score)
    var first = warp.min(Int32(i if score == peak else 32))
    if i == 0:
        dst.unsafe_store(0,Int32(index.unsafe_load(Int(first) if Int64(first) < count else 0)))


def voice_snake(src: FP, alpha: FP, inv: FP, dst: FP, samples: Int64):
    var ch = Int(block_idx.y)
    var j = Int(block_idx.x)*256+Int(thread_idx.x)
    if j < Int(samples):
        var i = ch*Int(samples)+j
        var x = src.unsafe_load(i)
        var y = sin(x*alpha.unsafe_load(ch))
        dst.unsafe_store(i,x+inv.unsafe_load(ch)*(y*y))


def main() raises:
    var ctx = DeviceContext()
    var x = ctx.enqueue_create_buffer[DType.bfloat16](65536)
    var z = ctx.enqueue_create_buffer[DType.float32](256)
    var pos = ctx.enqueue_create_buffer[DType.int32](1)
    var ids = ctx.enqueue_create_buffer[DType.int64](32)
    pos.enqueue_fill(0)
    x.enqueue_fill(0)
    ctx.enqueue_function[voice_append](x,x,x,x,pos,Int64(10),Int64(0),grid_dim=8,block_dim=32)
    ctx.enqueue_function[voice_gate](x,x,x,x,grid_dim=19,block_dim=128)
    ctx.enqueue_function[voice_draw](x,ids,x,x,pos,Int64(30),grid_dim=1,block_dim=32)
    ctx.enqueue_function[voice_snake](z,z,z,z,Int64(256),grid_dim=(1,1),block_dim=256)
