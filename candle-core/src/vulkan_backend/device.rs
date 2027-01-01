// Adapted for TaleChime Candle 0.11.1 from Qntology/candle-rocm-vulkan (Apache-2.0). See NOTICE.
//! Discovery, immutable hardware facts and logical device negotiation.
use super::*;

fn load_entry() -> Result<ash::Entry> {
    match unsafe { ash::Entry::load() } {
        Ok(e) => Ok(e),
        Err(e) => {
            // macOS: `libvulkan.dylib` is not on dyld's default search path when it comes from Homebrew
            // (`brew install vulkan-loader molten-vk`, /opt/homebrew/lib) or the LunarG SDK
            // ($VULKAN_SDK/lib), and DYLD_* variables are stripped by SIP-protected launchers.
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            {
                let mut candidates: Vec<std::path::PathBuf> = Vec::new();
                if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
                    candidates.push(std::path::Path::new(&sdk).join("lib/libvulkan.dylib"));
                }
                for dir in ["/opt/homebrew/lib", "/usr/local/lib"] {
                    candidates.push(std::path::Path::new(dir).join("libvulkan.dylib"));
                }
                for c in candidates.iter().filter(|c| c.exists()) {
                    if let Ok(entry) = unsafe { ash::Entry::load_from(c) } {
                        return Ok(entry);
                    }
                }
            }
            Err(loader_error(e))
        }
    }
}

fn loader_error(error: impl std::fmt::Display) -> Error {
    Error::Msg(format!(
        "vulkan: failed to load the Vulkan loader ({error}); is a Vulkan driver installed?"
    ))
}

/// Whether to ask the loader for portability (non-conformant, e.g. MoltenVK) drivers.
/// Loaders since 1.3.216 hide them unless the instance enables `VK_KHR_portability_enumeration`
/// with `ENUMERATE_PORTABILITY_KHR`. On by default on Apple platforms (MoltenVK is the only
/// driver there); elsewhere `CANDLE_VULKAN_PORTABILITY=1` opts in, so existing Windows / Linux
/// device selection is unchanged.
fn want_portability_enumeration() -> bool {
    match std::env::var("CANDLE_VULKAN_PORTABILITY") {
        Ok(v) => !matches!(v.trim(), "0" | "false" | "off"),
        Err(_) => cfg!(any(target_os = "macos", target_os = "ios")),
    }
}

fn create_instance(entry: &ash::Entry) -> Result<ash::Instance> {
    let app_name = c"candle-vulkan";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(app_name)
        .api_version(vk::API_VERSION_1_2);
    let portability = want_portability_enumeration()
        && unsafe { entry.enumerate_instance_extension_properties(None) }
            .map(|exts| {
                exts.iter().any(|e| {
                    e.extension_name_as_c_str()
                        .map(|n| n == ash::khr::portability_enumeration::NAME)
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);
    let ext_names = [ash::khr::portability_enumeration::NAME.as_ptr()];
    let mut create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    if portability {
        create_info = create_info
            .enabled_extension_names(&ext_names)
            .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
    }
    unsafe { entry.create_instance(&create_info, None) }
        .map_err(|e| Error::Msg(format!("vulkan: create_instance failed: {e:?}")))
}

fn shared_instance() -> Result<Arc<VulkanInstance>> {
    static FAST: OnceLock<Arc<VulkanInstance>> = OnceLock::new();
    static INIT_LOCK: Mutex<Option<Arc<VulkanInstance>>> = Mutex::new(None);
    if let Some(inst) = FAST.get() {
        return Ok(inst.clone());
    }
    let mut guard = INIT_LOCK
        .lock()
        .map_err(|_| Error::Msg("vulkan: instance lock poisoned".into()))?;
    if let Some(inst) = guard.as_ref() {
        return Ok(inst.clone());
    }
    // Do not alter the host application's process-wide Vulkan loader configuration.
    let entry = load_entry()?;
    let instance = create_instance(&entry)?;
    let shared = Arc::new(VulkanInstance {
        entry,
        instance,
        lost: Mutex::default(),
    });
    *guard = Some(shared.clone());
    let _ = FAST.set(shared.clone());
    Ok(shared)
}

fn device_type_rank(t: vk::PhysicalDeviceType) -> u32 {
    match t {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::OTHER => 3,
        vk::PhysicalDeviceType::CPU => 4,
        _ => 5,
    }
}

struct Adapter {
    physical: vk::PhysicalDevice,
    name: String,
    uuid: Option<String>,
    driver_uuid: u128,
    rank: (u32, std::cmp::Reverse<u64>),
}

fn uuid_string(uuid: &[u8; 16]) -> Option<String> {
    (*uuid != [0; 16]).then(|| format!("{:032x}", u128::from_be_bytes(*uuid)))
}

fn hardware(kind: vk::PhysicalDeviceType, name: &str) -> bool {
    use vk::PhysicalDeviceType as D;
    matches!(kind, D::DISCRETE_GPU | D::INTEGRATED_GPU | D::VIRTUAL_GPU)
        && ![
            "llvmpipe",
            "lavapipe",
            "swiftshader",
            "software rasterizer",
            "basic render driver",
        ]
        .iter()
        .any(|s| name.contains(s))
}

fn adapters(instance: &ash::Instance) -> Result<Vec<Adapter>> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| Error::Msg(format!("vulkan: enumerate_physical_devices failed: {e:?}")))?;
    let mut adapters = Vec::new();
    for physical in devices {
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let name = props
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if props.api_version < vk::API_VERSION_1_1 || !hardware(props.device_type, &name) {
            continue;
        }
        let queues = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        if !queues
            .iter()
            .any(|q| q.queue_count != 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        {
            continue;
        }
        let mem = unsafe { instance.get_physical_device_memory_properties(physical) };
        let vram = mem.memory_heaps[..mem.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        let mut ids = vk::PhysicalDeviceIDProperties::default();
        let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
        unsafe { instance.get_physical_device_properties2(physical, &mut query) };
        adapters.push(Adapter {
            physical,
            name,
            uuid: uuid_string(&ids.device_uuid),
            driver_uuid: u128::from_be_bytes(ids.driver_uuid),
            rank: (device_type_rank(props.device_type), std::cmp::Reverse(vram)),
        });
    }
    adapters.sort_by(|a, b| a.rank.cmp(&b.rank).then(a.uuid.cmp(&b.uuid)));
    Ok(adapters)
}

fn select(mut list: Vec<Adapter>, selector: Option<&str>) -> Result<Vec<Adapter>> {
    // Duplicate UUIDs cannot safely identify either card outside this instance.
    let mut counts = HashMap::new();
    for id in list.iter().filter_map(|a| a.uuid.clone()) {
        *counts.entry(id).or_insert(0usize) += 1;
    }
    for a in &mut list {
        if a.uuid.as_ref().is_some_and(|id| counts[id] != 1) {
            a.uuid = None;
        }
    }
    if let Some(selector) = selector {
        let selector = selector.trim().to_lowercase();
        if selector.is_empty() {
            crate::bail!("vulkan: empty device selector")
        }
        let id = selector
            .strip_prefix("uuid:")
            .unwrap_or(&selector)
            .replace('-', "");
        let by_id = selector.starts_with("uuid:")
            || (id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()));
        list.retain(|a| {
            if by_id {
                a.uuid.as_ref() == Some(&id)
            } else {
                a.name.contains(&selector)
            }
        });
        match list.len() {
            1 => (),
            0 => crate::bail!("vulkan: no matching hardware device for {selector:?}"),
            n => crate::bail!("vulkan: ambiguous device selector {selector:?} matches {n} devices"),
        }
    }
    Ok(list)
}

fn configured_devices(instance: &ash::Instance) -> Result<Vec<Adapter>> {
    let selector = std::env::var_os("CANDLE_VULKAN_DEVICE")
        .map(|v| {
            v.into_string()
                .map_err(|_| Error::Msg("vulkan: invalid device selector".into()))
        })
        .transpose()?;
    // Some portability drivers initialize their queue-family table on first
    // query. Serialize discovery on the shared instance, including the Vulkan
    // count/data query pair. Do not cache the list or lock actual execution.
    static DISCOVERY: Mutex<()> = Mutex::new(());
    let _discovery = DISCOVERY
        .lock()
        .map_err(|_| Error::Msg("vulkan: device discovery poisoned".into()))?;
    select(adapters(instance)?, selector.as_deref())
}

/// Number of hardware compute devices matching the configured selector.
pub fn device_count() -> Result<usize> {
    configured_devices(&shared_instance()?.instance).map(|v| v.len())
}

/// Reported and enabled capabilities. Eligibility is not a numerical acceptance result.
#[derive(Clone, Debug)]
pub struct VulkanCapabilities {
    pub driver_version: u32,
    pub api_version: u32,
    pub subgroup_size: u32,
    pub compute_subgroups: bool,
    pub subgroup_operations: u32,
    pub cooperative_matrix_reported: bool,
    pub cooperative_matrix_unavailable: Option<&'static str>,
    pub memory_budget_reported: bool,
    pub memory_budget_enabled: bool,
    pub bf16_shuffle: bool,
    pub q8_shuffle: bool,
    pub max_storage_buffer_range: u64,
    pub max_workgroup_count: [u32; 3],
    pub max_push_constants_size: u32,
    pub max_storage_bindings: u32,
    pub max_shared_memory: u32,
    pub max_invocations: u32,
}

impl VulkanCapabilities {
    fn feature_key(&self) -> String {
        format!(
            "{:x}-{:x}-{}-{:x}-{}{}{}{}{}-{:x}-{:x}-{:x}-{:x}-{:x}-{:x}-{:x}-{:x}",
            self.driver_version,
            self.api_version,
            self.subgroup_size,
            self.subgroup_operations,
            self.compute_subgroups as u8,
            self.cooperative_matrix_unavailable.is_none() as u8,
            self.q8_shuffle as u8,
            self.bf16_shuffle as u8,
            self.memory_budget_enabled as u8,
            self.max_storage_bindings,
            self.max_shared_memory,
            self.max_storage_buffer_range,
            self.max_invocations,
            self.max_push_constants_size,
            self.max_workgroup_count[0],
            self.max_workgroup_count[1],
            self.max_workgroup_count[2]
        )
    }
}

fn shuffle_supported(caps: &VulkanCapabilities, threads: u32, bindings: u32) -> bool {
    let ops = vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::SHUFFLE;
    caps.api_version >= vk::API_VERSION_1_2
        && caps.subgroup_size == 32
        && caps.compute_subgroups
        && caps.subgroup_operations & ops.as_raw() == ops.as_raw()
        && caps.max_invocations >= threads
        && caps.max_storage_bindings >= bindings
}

fn negotiate<T>(
    coop: bool,
    budget: bool,
    create: impl Fn(bool, bool) -> std::result::Result<T, vk::Result>,
) -> std::result::Result<(T, bool, bool), vk::Result> {
    let mut enabled = (coop, budget);
    loop {
        match create(enabled.0, enabled.1) {
            Ok(device) => return Ok((device, enabled.0, enabled.1)),
            Err(vk::Result::ERROR_DEVICE_LOST) => return Err(vk::Result::ERROR_DEVICE_LOST),
            Err(_) if enabled.0 => enabled.0 = false,
            Err(_) if enabled.1 => enabled.1 = false,
            Err(e) => return Err(e),
        }
    }
}

fn init_vulkan(
    shared: Arc<VulkanInstance>,
    adapter: Adapter,
    gpu_id: usize,
) -> Result<VulkanContext> {
    let instance = &shared.instance;
    let physical = adapter.physical;
    let props = unsafe { instance.get_physical_device_properties(physical) };
    let name = props
        .device_name_as_c_str()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|_| "unknown".to_string());

    let queues = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let compute_only = queues.iter().position(|q| {
        q.queue_flags.contains(vk::QueueFlags::COMPUTE)
            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
    });
    let any_compute = queues
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE));
    let graphics = queues.iter().position(|q| {
        q.queue_flags
            .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
    });
    let want_graphics = std::env::var("CANDLE_VULKAN_QUEUE")
        .map(|v| {
            let v = v.trim().to_ascii_lowercase();
            v == "graphics"
        })
        .unwrap_or(false);
    let picked = if want_graphics {
        graphics.or(compute_only).or(any_compute)
    } else {
        compute_only.or(any_compute)
    };
    let queue_family = match picked {
        Some(i) => i as u32,
        None => {
            return Err(Error::Msg(format!(
                "vulkan: device {name} has no compute queue"
            )));
        }
    };

    let device_exts = unsafe { instance.enumerate_device_extension_properties(physical) }
        .map_err(|e| Error::Msg(format!("vulkan: device extension query failed: {e:?}")))?;
    let has_device_ext = |name: &std::ffi::CStr| {
        device_exts.iter().any(|e| {
            e.extension_name_as_c_str()
                .map(|n| n == name)
                .unwrap_or(false)
        })
    };
    let memory_budget_ext = has_device_ext(ash::ext::memory_budget::NAME);
    // A portability driver (MoltenVK) that advertises VK_KHR_portability_subset must have it enabled.
    let portability_subset_ext = has_device_ext(ash::khr::portability_subset::NAME);

    let queue_priorities = [1.0f32];
    let queue_create_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(&queue_priorities)];
    let mut ext_names = Vec::new();

    if portability_subset_ext {
        ext_names.push(ash::khr::portability_subset::NAME.as_ptr());
    }
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
    unsafe {
        instance.get_physical_device_properties2(physical, &mut props2);
    }
    let subgroup_size = subgroup_props.subgroup_size;
    let max_storage_bindings = props
        .limits
        .max_per_stage_descriptor_storage_buffers
        .min(props.limits.max_descriptor_set_storage_buffers)
        .min(props.limits.max_per_stage_resources)
        .min(shaders::MAX_BINDINGS);
    let limits = Limits {
        max_storage_buffer_range: props.limits.max_storage_buffer_range as u64,
        max_workgroup_count: props.limits.max_compute_work_group_count,
        max_push_constants_size: props.limits.max_push_constants_size,
        max_shared_memory: props.limits.max_compute_shared_memory_size,
        max_invocations: props
            .limits
            .max_compute_work_group_invocations
            .min(props.limits.max_compute_work_group_size[0]),
        max_storage_bindings,
        subgroup_size,
    };

    let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
    let prefer_device =
        std::env::var("CANDLE_VULKAN_MEMORY").is_ok_and(|v| v.eq_ignore_ascii_case("device"));
    let topology = memory::Topology::new(&memory_properties, props.device_type, prefer_device)?;
    let separate_memory = topology.separate;
    let default_native = topology.shared;
    let mapped_local_types = topology.mapped_local;
    let memory_types = topology.upload;
    let mut caps = VulkanCapabilities {
        driver_version: props.driver_version,
        api_version: props.api_version,
        subgroup_size,
        compute_subgroups: subgroup_props
            .supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE),
        subgroup_operations: subgroup_props.supported_operations.as_raw(),
        cooperative_matrix_reported: has_device_ext(ash::khr::cooperative_matrix::NAME),
        cooperative_matrix_unavailable: None,
        memory_budget_reported: memory_budget_ext,
        memory_budget_enabled: false,
        bf16_shuffle: false,
        q8_shuffle: false,
        max_storage_buffer_range: limits.max_storage_buffer_range,
        max_workgroup_count: limits.max_workgroup_count,
        max_push_constants_size: limits.max_push_constants_size,
        max_storage_bindings,
        max_shared_memory: limits.max_shared_memory,
        max_invocations: limits.max_invocations,
    };
    caps.bf16_shuffle = shuffle_supported(&caps, 32, 3) && limits.max_push_constants_size >= 16;
    caps.q8_shuffle = shuffle_supported(&caps, 256, 4) && limits.max_push_constants_size >= 36;
    caps.cooperative_matrix_unavailable = coop::check(&shared, physical, &caps).err();
    let request_coop = caps.cooperative_matrix_unavailable.is_none();
    let create = |enable: bool, budget: bool| {
        let mut names = ext_names.clone();
        if budget {
            names.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        let mut matrix =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut half =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut core = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(true)
            .vulkan_memory_model(true);
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_create_infos);
        if enable {
            names.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            info = info
                .push_next(&mut matrix)
                .push_next(&mut half)
                .push_next(&mut core);
        }
        unsafe { instance.create_device(physical, &info.enabled_extension_names(&names), None) }
    };

    let (device, cooperative, memory_budget_ext) =
        negotiate(request_coop, memory_budget_ext, create)
            .map_err(|e| Error::Msg(format!("vulkan: create_device on {name} failed: {e:?}")))?;
    if request_coop && !cooperative {
        caps.cooperative_matrix_unavailable =
            Some("logical device rejected cooperative matrix features");
    }
    caps.memory_budget_enabled = memory_budget_ext;
    let queue = unsafe { device.get_device_queue(queue_family, 0) };
    let exec = match shaders::ExecState::new(&device, queue_family, max_storage_bindings) {
        Ok(e) => e,
        Err(e) => {
            unsafe {
                device.destroy_device(None);
            }
            return Err(e);
        }
    };

    let (pipeline_cache, pipeline_cache_path) = shaders::load_pipeline_cache(
        &device,
        props.vendor_id,
        props.device_id,
        &props.pipeline_cache_uuid,
    );

    let heap = memory_properties.memory_types[memory_types[0] as usize].heap_index as usize;
    let heap_size = memory_properties.memory_heaps[heap].size as usize;
    let pool_limit = std::env::var("CANDLE_VULKAN_POOL_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .and_then(|mb| mb.checked_mul(1 << 20))
        .unwrap_or_else(|| (heap_size / 8).min(1 << 30));
    let slab_mode = match std::env::var("CANDLE_VULKAN_SLAB") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => 1,
            "0" | "false" | "off" | "no" => 2,
            _ => 0,
        },
        Err(_) => 0,
    };
    let max_allocations = props.limits.max_memory_allocation_count as usize;

    use rand::SeedableRng;
    if std::env::var_os("CANDLE_VULKAN_PLACEMENT_TRACE").is_some() {
        eprintln!(
            "Vulkan ordinal={gpu_id} name={name} type={} heap={heap} separate={separate_memory} local_mask={mapped_local_types:#x} default_native={default_native} cooperative={cooperative} capabilities={caps:?}",
            memory_types[0]
        );
    }
    static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
    Ok(VulkanContext {
        id: DeviceId(NEXT_ID.fetch_add(1, Ordering::Relaxed)),
        diagnostics: Default::default(),
        cooperative,
        fast_local: separate_memory && mapped_local_types != 0,
        q8_shuffle: caps.q8_shuffle && !topology.shared,
        bf16_shuffle: caps.bf16_shuffle,
        physical_id: adapter.uuid,
        driver_uuid: adapter.driver_uuid,
        caps,
        readback_types: topology.readback,
        mapped_bytes: Default::default(),
        allocation_lock: Mutex::new(()),
        vram_reserve: std::env::var("CANDLE_VULKAN_VRAM_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(512)
            .saturating_mul(1 << 20),
        shared,
        physical,
        device,
        queue,
        queue_family,
        exec: Mutex::new(exec),
        has_pending_gpu_work: AtomicBool::new(false),
        batch_epoch: AtomicU64::new(0),
        completed_epoch: AtomicU64::new(0),
        batch_error: OnceLock::new(),
        native_pack: OnceLock::new(),
        deferred_returns: Mutex::new(Vec::new()),
        kernels: Mutex::new(HashMap::new()),
        pipeline_cache,
        pipeline_cache_path,
        memory_properties,
        mapped_local_types,
        memory_types,
        memory_budget_ext,
        allocated_bytes: AtomicUsize::new(0),
        live_allocations: AtomicUsize::new(0),
        pool: Mutex::new(Pool::default()),
        pool_limit,
        slabs: Mutex::new(HashMap::new()),
        max_allocations,
        slab_mode,
        limits,
        name,
        separate_memory,
        device_type: props.device_type,
        rng: Mutex::new((
            DEFAULT_SEED,
            rand::rngs::StdRng::seed_from_u64(DEFAULT_SEED),
        )),
        native_ok: AtomicBool::new(true),
        default_native,
        gpu: Default::default(),
    })
}

impl VulkanDevice {
    /// Resolve the current enumeration before consulting the instance-local handle cache.
    /// CANDLE_VULKAN_DEVICE selects a single UUID or a unique name substring.
    /// An explicit selection exposes only ordinal zero and cannot fall through to another card.
    pub fn new(gpu_id: usize) -> Result<Self> {
        let shared = shared_instance()?;
        let list = configured_devices(&shared.instance)?;
        Self::open(shared, list, gpu_id)
    }

    /// Reopen a hardware UUID from [Self::physical_id], rejecting missing or ambiguous devices.
    pub fn new_by_physical_id(id: &str) -> Result<Self> {
        let shared = shared_instance()?;
        let list = configured_devices(&shared.instance)?;
        let index = list
            .iter()
            .position(|a| {
                a.uuid
                    .as_deref()
                    .is_some_and(|uuid| uuid.eq_ignore_ascii_case(id))
            })
            .ok_or_else(|| {
                Error::Msg("vulkan: physical device UUID missing or ambiguous".into())
            })?;
        Self::open(shared, list, index)
    }

    fn open(shared: Arc<VulkanInstance>, mut list: Vec<Adapter>, gpu_id: usize) -> Result<Self> {
        if gpu_id >= list.len() {
            crate::bail!(
                "vulkan: gpu_id {gpu_id} out of range ({} usable hardware device(s))",
                list.len()
            )
        }
        let adapter = list.swap_remove(gpu_id);
        type Registry = HashMap<vk::PhysicalDevice, Weak<VulkanContext>>;
        static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
        let mut reg = REGISTRY
            .get_or_init(Default::default)
            .lock()
            .map_err(|_| Error::Msg("vulkan: device registry poisoned".into()))?;
        let handle = adapter.physical;
        if shared
            .lost
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&handle)
        {
            crate::bail!("vulkan: device lost, restart the process to probe it again")
        }
        let inner = match reg.get(&handle).and_then(Weak::upgrade) {
            Some(ctx) if ctx.physical_id == adapter.uuid => {
                ctx.check_batch_error()?;
                ctx
            }
            _ => {
                let ctx = Arc::new(init_vulkan(shared, adapter, gpu_id)?);
                reg.insert(handle, Arc::downgrade(&ctx));
                ctx
            }
        };
        drop(reg);
        let device = Self {
            gpu_id,
            inner,
            plan: tuning::current_plan(),
        };
        shaders::packing::qualify(&device)?;
        device.plan.validate_device(&device)?;
        Ok(device)
    }

    /// Stable hardware UUID as 32 lowercase hex digits, or None for session-only identity.
    pub fn physical_id(&self) -> Option<String> {
        self.inner.physical_id.clone()
    }

    pub fn capabilities(&self) -> &VulkanCapabilities {
        &self.inner.caps
    }

    /// Conservative default for a new session, independent of upload preferences.
    pub fn prefers_device_decode(&self) -> bool {
        let ctx = self.ctx();
        (ctx.default_native || ctx.separate_memory)
            && self.native_kernels_enabled()
            && ctx.limits.max_invocations >= 128
            && ctx.limits.max_storage_bindings >= 4
    }

    /// No persistent tuning or acceptance key for devices without a unique UUID.
    pub fn profile_key(&self) -> Option<String> {
        let ctx = self.ctx();
        let id = ctx.physical_id.as_deref()?;
        // Benchmark overrides bypass part of the normal selection policy.
        // Keep them out of both persistent tuning and model acceptance.
        const OVERRIDES: &[&str] = &[
            "ACT_MATMUL",
            "ACT_MIN_MFLOP",
            "BATCH_FLOPS",
            "DENSE_MIRROR",
            "GPU_WEIGHTS",
            "HOST_SMALL_M",
            "MIRROR_AFTER",
            "NATIVE_MIN_ELEMS",
            "NATIVE_MIN_FLOPS",
            "SCRATCH_MB",
            "SPIN_US",
            "SYNC_SUBMIT",
            "TEST_FORCE_FUSED",
            "TRACE_WAITS",
        ];
        static EXPERIMENTAL: OnceLock<bool> = OnceLock::new();
        if *EXPERIMENTAL.get_or_init(|| {
            OVERRIDES
                .iter()
                .any(|name| std::env::var_os(format!("CANDLE_VULKAN_{name}")).is_some())
        }) {
            return None;
        }
        let caps = &ctx.caps;
        // The auto policy may temporarily enable generic kernels while quantized
        // weights are live. Such allocations must not change a persistent key.
        let native = if shaders::prefer_host_conv(self) {
            "auto"
        } else if shaders::native_enabled(self) {
            "on"
        } else {
            "off"
        };
        let fused = self.native_kernels_enabled();
        let driver = ctx.driver_uuid;
        let pack = ctx.native_pack.get().copied()?;
        let features = caps.feature_key();
        let mut order = String::with_capacity(2 * ctx.memory_types.len());
        for mt in &ctx.memory_types {
            use std::fmt::Write;
            write!(&mut order, "{mt:02x}").ok()?;
        }
        Some(format!("vk2-{id}-{driver:032x}-{features}-pack{pack}-native{native}-{fused}-local{}-{}-{:x}-{order}-{:x}-{:x}-{}-{}",
            ctx.fast_local, ctx.device_type.as_raw(), ctx.mapped_local_types,
            ctx.pool_limit, ctx.vram_reserve, ctx.slab_mode, ctx.queue_family))
    }

    pub fn new_with_stream(gpu_id: usize) -> Result<Self> {
        Self::new(gpu_id)
    }

    pub fn id(&self) -> DeviceId {
        self.inner.id
    }

    pub fn ordinal(&self) -> usize {
        self.gpu_id
    }

    /// The physical device name reported by the driver.
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// `"discrete"`, `"integrated"`, `"virtual"`, `"cpu"` or `"other"`.
    pub fn device_type(&self) -> &'static str {
        match self.inner.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
            vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
            vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
            vk::PhysicalDeviceType::CPU => "cpu",
            _ => "other",
        }
    }

    /// Returns `true` for CPU-backed Vulkan implementations (e.g. lavapipe / SwiftShader).
    pub fn is_cpu_device(&self) -> bool {
        self.inner.device_type == vk::PhysicalDeviceType::CPU
    }

    /// Whether native fused operations (including SDPA) are enabled. Ordinary
    /// elementwise operations use the separate [`shaders::native_enabled`] policy.
    pub fn native_kernels_enabled(&self) -> bool {
        shaders::native_policy(self, true)
    }

    pub(crate) fn device(&self) -> &ash::Device {
        &self.inner.device
    }

    pub(crate) fn ctx(&self) -> &VulkanContext {
        &self.inner
    }

    /// Whether the physical device uses shared memory, independent of upload placement.
    pub fn host_shared_memory(&self) -> bool {
        memory::unified(self.ctx())
    }

    pub(crate) fn limits(&self) -> Limits {
        self.inner.limits
    }

    /// Maximum number of storage buffers in one compute dispatch, capped
    /// by the descriptor pool budget of this backend.
    pub fn max_storage_bindings(&self) -> u32 {
        self.inner.limits.max_storage_bindings
    }

    /// Hardware subgroup / wave width reported by `VkPhysicalDeviceSubgroupProperties`.
    pub fn subgroup_size(&self) -> u32 {
        self.inner.limits.subgroup_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(name: &str, id: u8) -> Adapter {
        Adapter {
            physical: vk::PhysicalDevice::null(),
            name: name.into(),
            uuid: uuid_string(&[id; 16]),
            driver_uuid: 0,
            rank: (0, std::cmp::Reverse(0)),
        }
    }

    #[test]
    fn selection_is_strict_and_uuid_survives_reordering() -> Result<()> {
        let cards = || vec![adapter("gpu a", 1), adapter("gpu b", 2)];
        let id = uuid_string(&[2; 16]).unwrap();
        let mut reversed = cards();
        reversed.reverse();
        for list in [cards(), reversed] {
            assert_eq!(select(list, Some(&id))?[0].name, "gpu b");
        }
        assert_eq!(select(cards(), Some("GPU A"))?.len(), 1);
        for selector in ["", "gpu", "missing", "uuid:bad"] {
            assert!(select(cards(), Some(selector)).is_err());
        }
        let duplicate = || vec![adapter("a", 2), adapter("b", 2)];
        assert!(select(duplicate(), Some(&id)).is_err());
        assert!(select(duplicate(), None)?.iter().all(|a| a.uuid.is_none()));
        assert!(uuid_string(&[0; 16]).is_none());
        Ok(())
    }

    #[test]
    fn missing_loader_reports_unavailable_without_initializing_a_device() {
        // A missing library under a non-directory path cannot resolve a system driver.
        let error = match unsafe {
            ash::Entry::load_from(std::path::Path::new(file!()).join("missing-vulkan-loader"))
        } {
            Err(e) => loader_error(e),
            Ok(_) => panic!("unexpected loader"),
        };
        assert!(error.to_string().contains("Vulkan loader"));
    }

    #[test]
    fn no_hardware_or_software_only_never_satisfies_binding() {
        use vk::PhysicalDeviceType as D;
        assert!(!hardware(D::CPU, "cpu"));
        assert!(!hardware(D::VIRTUAL_GPU, "swiftshader"));
        assert!(!hardware(D::DISCRETE_GPU, "llvmpipe"));
        assert!(hardware(D::DISCRETE_GPU, "unknown"));
        assert!(select(Vec::new(), Some("gpu")).is_err());
    }

    #[test]
    fn optional_feature_failure_rebuilds_base_device() {
        let result = negotiate(true, true, |coop, budget| {
            if coop || budget {
                Err(vk::Result::ERROR_FEATURE_NOT_PRESENT)
            } else {
                Ok(7)
            }
        })
        .unwrap();
        assert_eq!(result, (7, false, false));
        let result = negotiate(true, true, |coop, budget| {
            if coop {
                Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT)
            } else {
                Ok(budget)
            }
        })
        .unwrap();
        assert_eq!(result, (true, false, true));
        assert_eq!(
            negotiate::<()>(true, true, |_, _| Err(vk::Result::ERROR_DEVICE_LOST)).unwrap_err(),
            vk::Result::ERROR_DEVICE_LOST
        );
    }

    #[test]
    fn subgroup_stage_operation_width_and_limits_are_independent() {
        let mut caps = VulkanCapabilities {
            driver_version: 1,
            api_version: vk::API_VERSION_1_2,
            subgroup_size: 32,
            compute_subgroups: true,
            subgroup_operations: (vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::SHUFFLE)
                .as_raw(),
            cooperative_matrix_reported: true,
            cooperative_matrix_unavailable: None,
            memory_budget_reported: false,
            memory_budget_enabled: false,
            bf16_shuffle: false,
            q8_shuffle: false,
            max_storage_buffer_range: 1 << 27,
            max_workgroup_count: [65535; 3],
            max_push_constants_size: 128,
            max_storage_bindings: 4,
            max_shared_memory: 32768,
            max_invocations: 256,
        };
        let key = caps.feature_key();
        caps.driver_version += 1;
        assert_ne!(key, caps.feature_key());
        caps.driver_version -= 1;
        caps.cooperative_matrix_unavailable = Some("unsupported tile");
        assert_ne!(key, caps.feature_key());
        assert!(shuffle_supported(&caps, 256, 4));
        caps.max_invocations = 128;
        assert!(!shuffle_supported(&caps, 256, 4));
        assert!(shuffle_supported(&caps, 32, 3));
        for width in [0, 8, 16, 64] {
            caps.subgroup_size = width;
            assert!(!shuffle_supported(&caps, 32, 3));
        }
        caps.subgroup_size = 32;
        caps.compute_subgroups = false;
        assert!(!shuffle_supported(&caps, 32, 3));
        caps.compute_subgroups = true;
        caps.subgroup_operations = vk::SubgroupFeatureFlags::BASIC.as_raw();
        assert!(!shuffle_supported(&caps, 32, 3));
    }
}
