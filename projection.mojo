"""One-token W8A16 projections and joint Q/K rotation for 128-wide heads."""
from max.gpu import block_idx, thread_idx
from max.gpu.primitives import warp, block
from max.gpu.host import DeviceContext
from std.math import sqrt
from std.memory import Pointer

comptime BF = Pointer[BFloat16, AnyOrigin[mut=True]]
comptime FP = Pointer[Float32, AnyOrigin[mut=True]]
comptime W8 = Pointer[Int8, AnyOrigin[mut=True]]


@always_inline
def project[width: Int](w: W8, scale: FP, x: BF, dst: BF, cols: Int64):
    var tid = Int(thread_idx.x)
    var row = Int(block_idx.x)*4 + tid//32
    var lane = tid%32
    var acc = SIMD[DType.float32,width](0)
    comptime unroll = 512 // (32*width)
    for start in range(0, Int(cols), 512):
        comptime for j in range(unroll):
            var i = start + (lane + 32*j)*width
            var a = w.unsafe_load[width=width,alignment=width](row*Int(cols)+i)
            var b = x.unsafe_load[width=width,alignment=2*width](i)
            acc += a.cast[DType.float32]()*b.cast[DType.float32]()
    var dot = Float32(0)
    comptime for j in range(width//4):
        dot += (acc[4*j]+acc[4*j+1])+(acc[4*j+2]+acc[4*j+3])
    dot = warp.sum(dot)
    if lane == 0:
        dst.unsafe_store(row,BFloat16(dot*scale.unsafe_load(row)))


def voice_w4(w: W8, scale: FP, x: BF, dst: BF, cols: Int64):
    project[4](w,scale,x,dst,cols)


def voice_w8(w: W8, scale: FP, x: BF, dst: BF, cols: Int64):
    project[8](w,scale,x,dst,cols)


def voice_rotate(src: BF, freqs: BF, qw: BF, kw: BF, dst: BF, norm: Int64):
    var head = Int(block_idx.x)
    var col = Int(thread_idx.x)*4
    var offset = head*128+col
    var x = src.unsafe_load[width=4,alignment=8](offset).cast[DType.float32]()
    if norm != 0:
        var scale = Float32(1)/sqrt(warp.sum((x*x).reduce_add())*Float32(0.0078125)+Float32(1e-6))
        var weight = qw if head < 32 else kw
        var g = weight.unsafe_load[width=4,alignment=8](col).cast[DType.float32]()
        x = (x*scale*g).cast[DType.bfloat16]().cast[DType.float32]()
    var f = freqs.unsafe_load[width=4,alignment=8](col).cast[DType.float32]()
    var y = SIMD[DType.bfloat16,4](0)
    comptime for j in range(2):
        comptime i = j*2
        y[i] = BFloat16(x[i]*f[i]-x[i+1]*f[i+1])
        y[i+1] = BFloat16(x[i+1]*f[i]+x[i]*f[i+1])
    dst.unsafe_store[alignment=8](offset,y)


def voice_rms(src: BF, g: BF, dst: BF):
    var col = Int(thread_idx.x)*4
    var ss = Float32(0)
    comptime for i in range(5):
        var x = src.unsafe_load[width=4,alignment=8](col+i*512).cast[DType.float32]()
        ss += (x*x).reduce_add()
    var scale = Float32(1)/sqrt(block.sum[block_size=128](ss)/Float32(2560)+Float32(1e-6))
    comptime for i in range(5):
        var j = col+i*512
        var x = src.unsafe_load[width=4,alignment=8](j).cast[DType.float32]()
        var w = g.unsafe_load[width=4,alignment=8](j)
        dst.unsafe_store[alignment=8](j,(x*scale).cast[DType.bfloat16]()*w)


def main() raises:
    var ctx = DeviceContext()
    var x = ctx.enqueue_create_buffer[DType.bfloat16](6144)
    var y = ctx.enqueue_create_buffer[DType.bfloat16](6144)
    var w = ctx.enqueue_create_buffer[DType.int8](2048)
    var s = ctx.enqueue_create_buffer[DType.float32](4)
    ctx.enqueue_function[voice_w4](w,s,x,y,Int64(512),grid_dim=1,block_dim=128)
    ctx.enqueue_function[voice_w8](w,s,x,y,Int64(512),grid_dim=1,block_dim=128)
    ctx.enqueue_function[voice_rotate](x,x,x,x,y,Int64(1),grid_dim=40,block_dim=32)
    ctx.enqueue_function[voice_rms](x,x,y,grid_dim=1,block_dim=128)
