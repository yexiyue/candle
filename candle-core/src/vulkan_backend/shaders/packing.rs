//! GLSL packHalf2x16 can truncate even when ordinary FP16 operations round
//! to nearest. Qualify the actual instruction, not a vendor or subgroup.
use super::*;

const CHECK: &str = r#"#version 450
layout(local_size_x=1) in;
layout(set=0,binding=0) buffer Out { uint bits[]; };
layout(push_constant,std430) uniform Params { vec2 a; vec2 b; vec2 c; } pc;
void main() {
    bits[0] = packHalf2x16(pc.a);
    bits[1] = packHalf2x16(pc.b);
    bits[2] = packHalf2x16(pc.c);
}"#;

pub(super) const RNE: &str = r#"
uint candle_half(float v) {
    uint b=floatBitsToUint(v);
    uint sign=(b>>16u)&0x8000u;
    uint a=b&0x7fffffffu;
    if (a>=0x477ff000u) return sign|(a>0x7f800000u?0x7e00u:0x7c00u);
    if (a>=0x38800000u) return sign|((a+0xfffu+((a>>13u)&1u)-0x38000000u)>>13u);
    if (a<=0x33000000u) return sign;
    uint shift=126u-(a>>23u);
    uint mantissa=(a&0x7fffffu)|0x800000u;
    uint bias=(1u<<(shift-1u))-1u+((mantissa>>shift)&1u);
    return sign|((mantissa+bias)>>shift);
}
uint candle_pack(vec2 v) { return candle_half(v.x)|(candle_half(v.y)<<16u); }
#define packHalf2x16 candle_pack
"#;

pub(super) fn portable(src: String) -> String {
    if src
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|s| s == "packHalf2x16")
    {
        src.replacen("#version 450", &format!("#version 450\n{RNE}"), 1)
    } else {
        src
    }
}

pub(crate) fn qualify(dev: &VulkanDevice) -> Result<()> {
    let result = &dev.ctx().native_pack;
    if result.get().is_some() {
        return Ok(());
    }
    // Push dynamic operands so constant folding cannot hide the driver's
    // conversion mode. Both midpoint parities and subnormals are covered.
    let k = cached_kernel(dev, "probe_pack_f16", 1, 24, || glsl_to_spirv(CHECK))?;
    let out = dev.alloc_kernel_output(3, DType::U32)?;
    let push = Push::new()
        .f(1.0008)
        .f(-1.0008)
        .f(1. + 1. / 2048.)
        .f(1. + 3. / 2048.)
        .f(f32::from_bits(0x33000001))
        .f(-0.);
    run(dev, &k, &[&out], &push.0, [1, 1, 1])?;
    let bits = out.host_snapshot()?;
    let native = bits.as_slice::<u32>()? == [0xbc01_3c01, 0x3c02_3c00, 0x8000_0001];
    if debug_enabled() {
        eprintln!("vulkan: native packHalf2x16 round-to-nearest-even={native}");
    }
    let _ = result.set(native);
    Ok(())
}

#[test]
fn portable_pack_compiles() {
    glsl_to_spirv(&portable(CHECK.to_owned())).unwrap();
}
