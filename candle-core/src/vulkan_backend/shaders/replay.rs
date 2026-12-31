//! Replay only the quantized GEMV between the input and output transfers.
//! One immutable pipeline per device, four raw buffers and nine push words.
use super::*;
use std::collections::HashMap;

const LIMIT: u32 = 768;

#[derive(Eq, PartialEq, Hash)]
struct Key {
    buffers: [(vk::Buffer, u64, u64); 4],
    args: [u8; 36],
    groups: [u32; 3],
}

#[derive(Default)]
pub(super) struct Cache {
    descriptors: Option<vk::DescriptorPool>,
    commands: HashMap<Key, vk::CommandBuffer>,
    epoch: usize,
    hits: usize,
    disabled: bool,
}

impl Cache {
    pub(super) fn destroy(&mut self, d: &ash::Device) {
        if let Some(pool) = self.descriptors.take() {
            unsafe { d.destroy_descriptor_pool(pool, None) };
        }
    }

    // Called with the exec lock after the previous primary fence. Handle
    // identity is insufficient across destruction and reallocation.
    pub(super) fn refresh(&mut self, dev: &VulkanDevice, pool: vk::CommandPool) {
        let epoch = dev.ctx().gpu.raw_epoch.load(Ordering::Acquire);
        if epoch != self.epoch {
            if !self.commands.is_empty() {
                let cmds = self.commands.drain().map(|(_, c)| c).collect::<Vec<_>>();
                unsafe { dev.device().free_command_buffers(pool, &cmds) };
                self.destroy(dev.device());
            }
            self.epoch = epoch;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute(
        &mut self,
        dev: &VulkanDevice,
        pool: vk::CommandPool,
        primary: vk::CommandBuffer,
        binds: &[Bind],
        push: &[u8],
        groups: [u32; 3],
        record: impl FnOnce(vk::CommandBuffer, vk::DescriptorPool) -> Result<()>,
    ) -> Result<bool> {
        let d = dev.device();
        if self.disabled || self.epoch != dev.ctx().gpu.raw_epoch.load(Ordering::Acquire) {
            return Ok(false);
        }
        let key = Key {
            buffers: std::array::from_fn(|i| (binds[i].buffer, binds[i].offset, binds[i].range)),
            args: push
                .try_into()
                .map_err(|_| Error::Msg("invalid Q8 constants".into()))?,
            groups,
        };
        if let Some(command) = self.commands.get(&key) {
            unsafe { d.cmd_execute_commands(primary, std::slice::from_ref(command)) };
            self.hits += 1;
            if self.hits.is_power_of_two()
                && std::env::var_os("CANDLE_VULKAN_REPLAY_TRACE").is_some()
            {
                eprintln!("Vulkan Q8 replay hits={}", self.hits);
            }
            return Ok(true);
        }
        if self.commands.len() >= LIMIT as usize {
            return Ok(false);
        }
        let descriptors = match self.descriptors {
            Some(p) => p,
            None => {
                let sizes = [vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 4 * LIMIT,
                }];
                let info = vk::DescriptorPoolCreateInfo::default()
                    .max_sets(LIMIT)
                    .pool_sizes(&sizes);
                let p = match unsafe { d.create_descriptor_pool(&info, None) } {
                    Ok(p) => p,
                    Err(
                        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                        | vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                    ) => {
                        self.disabled = true;
                        return Ok(false);
                    }
                    Err(e) => return Err(vk_err(dev, "create replay descriptor pool", e)),
                };
                self.descriptors = Some(p);
                p
            }
        };
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::SECONDARY)
            .command_buffer_count(1);
        // The scratch lock orders transfers. Simultaneous use lets the same
        // secondary appear more than once inside one primary submission.
        let inheritance = vk::CommandBufferInheritanceInfo::default();
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
            .inheritance_info(&inheritance);
        unsafe {
            let cmd = d
                .allocate_command_buffers(&info)
                .map_err(|e| vk_err(dev, "allocate replay", e))?[0];
            d.begin_command_buffer(cmd, &begin)
                .map_err(|e| vk_err(dev, "begin replay", e))?;
            record(cmd, descriptors)?;
            d.end_command_buffer(cmd)
                .map_err(|e| vk_err(dev, "end replay", e))?;
            self.commands.insert(key, cmd);
            d.cmd_execute_commands(primary, &[cmd]);
        }
        Ok(true)
    }
}
