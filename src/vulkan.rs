//! Optional Vulkan GPU backend (additive, gated behind `--features vulkan`).
//!
//! Mirrors `src/cuda.rs`'s shape and design guarantees: hardware profiles,
//! runtime switches, and context acquisition.

use std::sync::Arc;
use vulkano::device::physical::{PhysicalDevice, PhysicalDeviceType};
use vulkano::device::{Device, DeviceCreateInfo, DeviceExtensions, Queue, QueueCreateInfo, QueueFlags};
use vulkano::instance::{Instance, InstanceCreateFlags, InstanceCreateInfo};
use vulkano::{VulkanLibrary, VulkanError};

/// Result of probing for a usable Vulkan device at startup.
#[derive(Debug, Clone, Default)]
pub struct VulkanDeviceInfo {
    pub available: bool,
    pub device_name: Option<String>,
    pub reason: Option<String>,
}

/// Lightweight device capability snapshot for VRAM-driven tunables.
#[derive(Debug, Clone, Default)]
pub struct VulkanCapability {
    pub device_count: usize,
    pub device_name: String,
    pub api_version: (u32, u32, u32),
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
}

pub struct VulkanContext {
    pub instance: Arc<Instance>,
    pub physical_device: Arc<PhysicalDevice>,
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
}

impl VulkanContext {
    pub fn new() -> Result<Self, VulkanError> {
        // 1. Load the Vulkan library safely
        let library = unsafe { VulkanLibrary::new().map_err(|_| VulkanError::LoadingFailed)? };

        // 2. Create the Vulkan Instance
        let instance = Instance::new(
            library,
            InstanceCreateInfo {
                flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
                ..Default::default()
            },
        )?;

        // 3. Enumerate and pick a physical device (prefer discrete GPU)
        let physical_device = instance
        .enumerate_physical_devices()?
        .min_by_key(|p| {
            match p.properties().device_type {
                PhysicalDeviceType::DiscreteGpu => 0,
                PhysicalDeviceType::IntegratedGpu => 1,
                _ => 2,
            }
        })
        .ok_or(VulkanError::DeviceLost)?;

        // 4. Find a compute queue family
        let queue_family_index = physical_device
        .queue_family_properties()
        .iter()
        .enumerate()
        .position(|(_, qf)| qf.queue_flags.contains(QueueFlags::COMPUTE))
        .expect("No compute queue family found") as u32;

        // 5. Create logical device and queue
        let (device, mut queues) = Device::new(
            physical_device.clone(),
                                               DeviceCreateInfo {
                                                   enabled_extensions: DeviceExtensions {
                                                       khr_storage_buffer_storage_class: true,
                                                       ..DeviceExtensions::empty()
                                                   },
                                                   queue_create_infos: vec![QueueCreateInfo {
                                                       queue_family_index,
                                                       ..Default::default()
                                                   }],
                                                   ..Default::default()
                                               },
        )?;

        let queue = queues.next().unwrap();

        Ok(Self {
            instance,
            physical_device,
            device,
            queue,
        })
    }

    /// Extracts hardware capability info similar to CudaCapability
    pub fn probe_capability(&self) -> VulkanCapability {
        let props = self.physical_device.properties();
        let api_version = props.api_version;

        // Query memory heaps for total VRAM
        let memory_budget = self.physical_device.memory_budget();
        let total_vram = memory_budget
        .as_ref()
        .map(|budgets| budgets.heap_budgets.iter().map(|h| h.size).sum())
        .unwrap_or(0);
        let free_vram = memory_budget
        .as_ref()
        .map(|budgets| budgets.heap_budgets.iter().map(|h| h.budget).sum())
        .unwrap_or(0);

        VulkanCapability {
            device_count: 1,
            device_name: props.device_name.clone(),
            api_version: (
                vulkano::api_version_major(api_version),
                          vulkano::api_version_minor(api_version),
                          vulkano::api_version_patch(api_version),
            ),
            vram_total_bytes: total_vram,
            vram_free_bytes: free_vram,
        }
    }
}
