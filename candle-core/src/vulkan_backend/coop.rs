//! Optional subgroup FP16 x FP16 -> FP32 matrix multiply on compatible discrete GPUs.
use super::*;

pub(super) fn supported(shared: &VulkanInstance, physical: vk::PhysicalDevice) -> bool {
    let instance = &shared.instance;
    let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut half = vk::PhysicalDeviceVulkan11Features::default();
    let mut core = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut coop)
        .push_next(&mut half)
        .push_next(&mut core);
    let mut stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut stages)
        .push_next(&mut subgroup);
    unsafe {
        instance.get_physical_device_features2(physical, &mut features);
        instance.get_physical_device_properties2(physical, &mut props);
    }
    if coop.cooperative_matrix == 0
        || half.storage_buffer16_bit_access == 0
        || core.shader_float16 == 0
        || core.vulkan_memory_model == 0
        || subgroup.subgroup_size != 32
        || !stages
            .cooperative_matrix_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
    {
        return false;
    }
    let api = ash::khr::cooperative_matrix::Instance::new(&shared.entry, instance);
    let query = api
        .fp()
        .get_physical_device_cooperative_matrix_properties_khr;
    let mut count = 0;
    if unsafe { query(physical, &mut count, std::ptr::null_mut()) } != vk::Result::SUCCESS
        || count == 0
    {
        return false;
    }
    let mut shapes = vec![vk::CooperativeMatrixPropertiesKHR::default(); count as usize];
    if unsafe { query(physical, &mut count, shapes.as_mut_ptr()) } != vk::Result::SUCCESS {
        return false;
    }
    use vk::ComponentTypeKHR as T;
    shapes.iter().take(count as usize).any(|s| {
        (s.m_size, s.n_size, s.k_size) == (16, 16, 16)
            && s.scope == vk::ScopeKHR::SUBGROUP
            && (s.a_type, s.b_type, s.c_type, s.result_type)
                == (T::FLOAT16, T::FLOAT16, T::FLOAT32, T::FLOAT32)
            && s.saturating_accumulation == 0
    })
}
