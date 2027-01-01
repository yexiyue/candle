//! Legal alternatives for an already validated, contiguous X * W^T projection.
//! The original shape and the device limits are checked again on every call.
use super::VulkanDevice;
use crate::DType;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum Variant {
    Default,
    WideVector,
    Shuffle,
    Tile32,
    Short,
    SerialK,
}

impl Variant {
    pub(super) fn tag(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Shuffle => "bf16-shuffle",
            Self::WideVector => "gemv-64",
            Self::Tile32 => "tile32",
            Self::Short => "short",
            Self::SerialK => "short-serial",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct Projection {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) dtype: DType,
}

impl Projection {
    // N/K are fixed model dimensions. Only bucket the variable sequence axis.
    // Keep few-row dispatch boundaries and divisibility of partial tiles.
    pub(super) fn key(self) -> String {
        let Self { m, n, k, dtype } = self;
        let rows = if m <= 32 { m } else { m.next_power_of_two() };
        format!("nt-{dtype:?}-{rows}-{}-{n}-{k}", m.trailing_zeros().min(5))
    }

    pub(super) fn alternatives(
        self,
        wide: bool,
        tiled: bool,
        short: bool,
    ) -> impl Iterator<Item = Variant> {
        use Variant::*;
        let vector = self.m <= 4;
        [
            (vector && wide && self.n.is_multiple_of(16)).then_some(WideVector),
            (!vector && tiled).then_some(Tile32),
            (!vector && short && self.m <= 256).then_some(Short),
            (!vector && short && self.m <= 32 && self.n < 4096 && self.k >= 512).then_some(SerialK),
        ]
        .into_iter()
        .flatten()
    }

    pub(super) fn select(self, dev: &VulkanDevice, tiled: bool, short: bool) -> Variant {
        let plan = &dev.plan;
        if plan.is_default() {
            return Variant::Default;
        }
        let wide = dev.limits().max_invocations >= 64 && dev.limits().max_shared_memory >= 512;
        let shuffle = (self.m <= 4
            && self.dtype == DType::BF16
            && self.k >= 512
            && dev.capabilities().bf16_shuffle
            && dev.host_shared_memory())
        .then_some(Variant::Shuffle);
        plan.choose(self, self.alternatives(wide, tiled, short).chain(shuffle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reuse_never_weakens_eligibility() {
        let p = Projection {
            m: 1,
            n: 1024,
            k: 1024,
            dtype: DType::F16,
        };
        let key = |m| Projection { m, ..p }.key();
        assert_ne!(key(1), key(2));
        assert_ne!(key(32), key(33));
        assert_eq!(key(122), key(126));
        assert_ne!(key(124), key(126));
        assert_ne!(
            key(126),
            Projection {
                m: 126,
                dtype: DType::BF16,
                ..p
            }
            .key()
        );
        assert_eq!(p.alternatives(false, false, false).count(), 0);
        assert_eq!(
            Projection { n: 24, ..p }
                .alternatives(true, false, false)
                .count(),
            0
        );
        assert_eq!(
            Projection { m: 126, ..p }
                .alternatives(true, false, true)
                .collect::<Vec<_>>(),
            vec![Variant::Short]
        );
    }
}
