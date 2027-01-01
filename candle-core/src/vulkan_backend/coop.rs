//! Eligibility for coop.comp, subgroup FP16 x FP16 with FP32 accumulation.
use super::*;

fn compatible_shape(s: &vk::CooperativeMatrixPropertiesKHR<'_>) -> bool {
    use vk::ComponentTypeKHR as T;
    (s.m_size, s.n_size, s.k_size) == (16, 16, 16)
        && s.scope == vk::ScopeKHR::SUBGROUP
        && (s.a_type, s.b_type, s.c_type, s.result_type)
            == (T::FLOAT16, T::FLOAT16, T::FLOAT32, T::FLOAT32)
        && s.saturating_accumulation == 0
}

pub(super) fn check(
    shared: &VulkanInstance,
    physical: vk::PhysicalDevice,
    caps: &VulkanCapabilities,
) -> std::result::Result<(), &'static str> {
    if !caps.cooperative_matrix_reported || caps.api_version < vk::API_VERSION_1_2 {
        return Err("requires Vulkan 1.2 and VK_KHR_cooperative_matrix");
    }
    if caps.subgroup_size != 32
        || !caps.compute_subgroups
        || caps.subgroup_operations & vk::SubgroupFeatureFlags::BASIC.as_raw() == 0
    {
        return Err("requires a 32-lane compute subgroup");
    }
    if caps.max_storage_bindings < 3
        || caps.max_invocations < 32
        || caps.max_shared_memory < 1024
        || caps.max_push_constants_size < 16
    {
        return Err("insufficient compute resources for cooperative tile");
    }
    let instance = &shared.instance;
    let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut half = vk::PhysicalDeviceVulkan11Features::default();
    let mut core = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut coop)
        .push_next(&mut half)
        .push_next(&mut core);
    let mut stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut stages);
    unsafe {
        instance.get_physical_device_features2(physical, &mut features);
        instance.get_physical_device_properties2(physical, &mut props);
    }
    if coop.cooperative_matrix == 0
        || !stages
            .cooperative_matrix_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
    {
        return Err("cooperative matrix unavailable in compute stage");
    }
    if half.storage_buffer16_bit_access == 0
        || core.shader_float16 == 0
        || core.vulkan_memory_model == 0
    {
        return Err("requires FP16 storage, arithmetic and Vulkan memory model");
    }
    let api = ash::khr::cooperative_matrix::Instance::new(&shared.entry, instance);
    let query = api
        .fp()
        .get_physical_device_cooperative_matrix_properties_khr;
    let mut count = 0;
    if unsafe { query(physical, &mut count, std::ptr::null_mut()) } != vk::Result::SUCCESS
        || count == 0
    {
        return Err("no cooperative matrix shapes reported");
    }
    let mut shapes = vec![vk::CooperativeMatrixPropertiesKHR::default(); count as usize];
    if unsafe { query(physical, &mut count, shapes.as_mut_ptr()) } != vk::Result::SUCCESS {
        return Err("incomplete cooperative matrix shape query");
    }
    if !shapes.iter().take(count as usize).any(compatible_shape) {
        return Err("missing non-saturating subgroup 16x16x16 FP16/FP32 tile");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_matrix_support_does_not_enable_tile() {
        use vk::ComponentTypeKHR as T;
        let mut tile = vk::CooperativeMatrixPropertiesKHR {
            m_size: 16,
            n_size: 16,
            k_size: 16,
            scope: vk::ScopeKHR::SUBGROUP,
            a_type: T::FLOAT16,
            b_type: T::FLOAT16,
            c_type: T::FLOAT32,
            result_type: T::FLOAT32,
            ..Default::default()
        };
        assert!(compatible_shape(&tile));
        tile.c_type = T::FLOAT16;
        assert!(!compatible_shape(&tile));
        tile.c_type = T::FLOAT32;
        tile.k_size = 8;
        assert!(!compatible_shape(&tile));
        tile.k_size = 16;
        tile.saturating_accumulation = 1;
        assert!(!compatible_shape(&tile));
    }
}
