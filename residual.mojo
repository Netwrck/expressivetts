"""One-token, rank-16 expressive speech head. FP32 C ABI, CPU only."""
from std.math import exp, log, sqrt
from std.memory import Pointer

comptime P = Pointer[Float32, AnyOrigin[mut=True]]
comptime Vec = SIMD[DType.float32, 16]


@export("expressive16")
def expressive16(
    x_ptr: Int, down_ptr: Int, gates_ptr: Int, up_ptr: Int,
    logits_ptr: Int, out_ptr: Int, width: Int, vocab: Int, gain: Float32
) abi("C") -> Int32:
    if x_ptr == 0 or down_ptr == 0 or gates_ptr == 0 or up_ptr == 0 or out_ptr == 0:
        return -1
    if width <= 0 or width % 4 != 0 or vocab <= 0 or vocab % 16 != 0:
        return -2
    if not (gain >= 0.0 and gain <= 1.0):
        return -3
    var x = P(unsafe_from_address=x_ptr)
    var down = P(unsafe_from_address=down_ptr)
    var gates = P(unsafe_from_address=gates_ptr)
    var up = P(unsafe_from_address=up_ptr)
    var dst = P(unsafe_from_address=out_ptr)
    var a = Vec(0)
    var b = Vec(0)
    var c = Vec(0)
    var d = Vec(0)
    var mag = SIMD[DType.float32, 4](0)
    # Down is stored [width, 16]. Fold normalization into the latent vector.
    for i in range(0, width, 4):
        var h = x.unsafe_load[width=4](i)
        mag += h*h
        a += down.unsafe_load[width=16](16*i) * Vec(h[0])
        b += down.unsafe_load[width=16](16*i+16) * Vec(h[1])
        c += down.unsafe_load[width=16](16*i+32) * Vec(h[2])
        d += down.unsafe_load[width=16](16*i+48) * Vec(h[3])
    var scale = sqrt(Float32(width)) / max(sqrt(mag.reduce_add()), Float32(1e-12))
    var z = ((a+b)+(c+d)) * Vec(scale) * gates.unsafe_load[width=16](0)
    # Up is packed [vocab//16, 16, 16] for contiguous SIMD output tiles.
    for row in range(0, vocab, 16):
        var even = Vec(0)
        var odd = Vec(0)
        comptime for j in range(8):
            even += up.unsafe_load[width=16](row*16+j*32) * Vec(z[j*2])
            odd += up.unsafe_load[width=16](row*16+j*32+16) * Vec(z[j*2+1])
        var y = min(Vec(1), max(Vec(-1), even+odd)) * Vec(gain)
        if logits_ptr != 0:
            y += P(unsafe_from_address=logits_ptr).unsafe_load[width=16](row)
        dst.unsafe_store(row,y)
    return 0


@export("expressive_loss")
def expressive_loss(
    base_ptr: Int, delta_ptr: Int, targets_ptr: Int, grad_ptr: Int,
    loss_ptr: Int, batch: Int, vocab: Int
) abi("C") -> Int32:
    if base_ptr == 0 or delta_ptr == 0 or targets_ptr == 0 or grad_ptr == 0 or loss_ptr == 0:
        return -1
    if batch < 1 or vocab < 16 or vocab % 16 != 0:
        return -2
    var base = P(unsafe_from_address=base_ptr)
    var delta = P(unsafe_from_address=delta_ptr)
    var targets = Pointer[Int64, AnyOrigin[mut=True]](unsafe_from_address=targets_ptr)
    var grad = P(unsafe_from_address=grad_ptr)
    var total = Float32(0)
    var inv = Float32(1) / Float32(batch)
    var reg = Float32(0.08) / Float32(vocab)
    for row in range(batch):
        var target = Int(targets.unsafe_load(row))
        if target < 0 or target >= vocab:
            return -3
        var start = row * vocab
        var mx = Vec(-3.4e38)
        var penalty = Vec(0)
        for j in range(start, start+vocab, 16):
            var d = delta.unsafe_load[width=16](j)
            mx = max(mx, base.unsafe_load[width=16](j)+d)
            penalty += d*d
        var peak = mx.reduce_max()
        var accum = Vec(0)
        for j in range(start, start+vocab, 16):
            var z = base.unsafe_load[width=16](j) + delta.unsafe_load[width=16](j)
            var e = exp(z-Vec(peak))
            grad.unsafe_store(j,e)
            accum += e
        var denom = accum.reduce_add()
        var at = start+target
        total += (peak - (base.unsafe_load(at)+delta.unsafe_load(at))) + log(denom) + penalty.reduce_add()*reg
        var scale = Vec(inv/denom)
        for j in range(start, start+vocab, 16):
            var g = grad.unsafe_load[width=16](j)*scale
            grad.unsafe_store(j, g + delta.unsafe_load[width=16](j)*Vec(2*reg*inv))
        grad.unsafe_store(at,grad.unsafe_load(at)-inv)
    P(unsafe_from_address=loss_ptr).unsafe_store(0,total*inv)
    return 0
