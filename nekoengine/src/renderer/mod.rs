// Copyright 2026 Nekohazard
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::sync::Arc;

use anyhow::{Ok, Result};
use bevy_ecs::{
    component::Component,
    query::Has,
    resource::Resource,
    system::{Query, Res, ResMut, Single},
};
use glam::Mat4;
use parking_lot::Mutex;
use winit::window::Window;

use crate::{
    Assets, RendererState, Time, WindowSize, add_pass,
    gpu::{
        context::{AllocatedBuffer, AllocatedImage, RenderingContext},
        descriptor::{
            DescriptorAllocator, DescriptorLayoutBuilder, DescriptorWriter, PoolSizeRatio,
        },
        profiler::GpuProfiler,
        sync::FRAME_OVERLAP,
    },
    renderer::{
        animation_data::{MAX_JOINTS, SkinDescriptors},
        camera::{Camera, RenderCamera},
        character_renderer::CharacterRenderer,
        extension::RenderExtension,
        lighting::{
            CLUSTER_COUNT, CLUSTER_GRID, ClusterCuller, DirectionalLight, GpuDirectional, GpuLight,
            LightingParamsUniformBufferObject, MAX_LIGHTS, MAX_LIGHTS_PER_CLUSTER, PointLight,
            SpotLight,
        },
        post_processing::{PostProcessParams, PostProcessing},
        render_graph::{GraphResources, ImageAccess, ImportState, RenderGraph},
        shadow_renderer::{
            CASCADE_COUNT, CASCADE_RES, GpuShadowView, MAX_SHADOW_VIEWS, MAX_SPOT_SHADOWS,
            SPOT_RES, Shadow, ShadowRenderer, ShadowSettings, ShadowView, spot_fov,
        },
        swapchain::Swapchain,
    },
    resources::{Resources, animation::Animator, pool::Handle, types::Model},
};
use ash::vk::{self, CommandBufferUsageFlags};

pub mod animation_data;
pub mod camera;
pub mod character_renderer;
pub mod extension;
pub mod lighting;
pub mod post_processing;
pub mod render_graph;
pub mod shadow_renderer;
pub mod swapchain;

#[derive(Component, Clone, Copy)]
pub struct Transform {
    pub translation: glam::Vec3,
    pub rotation: glam::Quat,
    pub scale: glam::Vec3,
}

#[derive(Component, Clone, Copy)]
pub struct GlobalTransform(pub glam::Mat4);

#[derive(Component)]
pub struct ModelInstance(pub Handle<Model>);
#[derive(Component)]
pub struct Visibility(pub bool);

#[derive(Resource, Default)]
pub struct ExtractedFrame(pub RenderFrame);

#[derive(Default)]
pub struct RenderFrame {
    pub camera: RenderCamera,
    pub post_process_ubo: PostProcessParams,
    pub toon_ubo: ToonParams,
    pub instances: Vec<RenderInstance>,
    pub joint_matrices: Vec<Mat4>,
    pub dir_light: Option<GpuDirectional>,
    pub cascades: Vec<ShadowView>,
    pub spot_shadows: Vec<ShadowView>,
    pub lights: Vec<GpuLight>,
}

pub struct RenderInstance {
    pub model: Handle<Model>,
    pub transform: Mat4,
    pub skin_offsets: Vec<u32>,
}

pub struct Frame {
    lighting_set: vk::DescriptorSet,
    frame_set: vk::DescriptorSet,
    post_process_uniform_buffer: AllocatedBuffer,
    cluster_indices_buffer: AllocatedBuffer,
    cluster_counts_buffer: AllocatedBuffer,
    cluster_aabbs_buffer: AllocatedBuffer,
    lighting_params_uniform_buffer: AllocatedBuffer,
    lights_buffer: AllocatedBuffer,
    shadow_view_buffer: AllocatedBuffer,
    joint_buffer: AllocatedBuffer,
    toon_params_uniform_buffer: AllocatedBuffer,
    global_uniform_buffer: AllocatedBuffer,
    in_flight_fence: vk::Fence,
    image_available_semaphore: vk::Semaphore,
    command_buffer: vk::CommandBuffer,
    command_pool: vk::CommandPool,
}

#[repr(C)]
struct GlobalUniformBufferObject {
    view: glam::Mat4,
    proj: glam::Mat4,
    cam_pos: glam::Vec4,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ToonParams {
    pub shadow_tint: glam::Vec4, // rgb - shadow tint, a - ambient light intensity
    pub step_threshold: f32,
    pub step_softness: f32,
    pub rim_power: f32,
    pub rim_strength: f32,
    pub rim_edge_0: f32,
    pub rim_edge_1: f32,
    pub spec_threshold: f32,
    pub shininess: f32,
    pub spec_strength: f32,
    pub _pad: f32,
}

impl Default for ToonParams {
    fn default() -> Self {
        Self {
            shadow_tint: glam::Vec4::from_array([0.6, 0.55, 0.8, 0.1]),
            step_threshold: 0.5,
            step_softness: 0.03,
            rim_power: 4.0,
            rim_strength: 0.4,
            rim_edge_0: 0.6,
            rim_edge_1: 0.8,
            spec_threshold: 0.5,
            shininess: 32.0,
            spec_strength: 0.3,
            _pad: 0.0,
        }
    }
}

struct SpotCand {
    score: f32,
    light_idx: usize,
    pos: glam::Vec3,
    dir: glam::Vec3,
    outer: f32,
    range: f32,
}

pub struct SceneTargets {
    pub msaa_color: AllocatedImage,
    pub depth: AllocatedImage,
    pub resolve: AllocatedImage,
    pub extent: vk::Extent2D,
    pub generation: u32,
}

impl SceneTargets {
    pub fn new(context: Arc<RenderingContext>, extent: vk::Extent2D) -> Result<Self> {
        let extent_3d = vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        };
        let msaa_color = Self::create_msaa_color(context.clone(), extent_3d)?;

        let depth = Self::create_depth(context.clone(), extent_3d)?;

        let resolve = Self::create_resolve(context, extent_3d)?;

        Ok(Self {
            msaa_color,
            depth,
            resolve,
            extent,
            generation: 0,
        })
    }

    pub fn resize(&mut self, context: Arc<RenderingContext>, extent: vk::Extent2D) -> Result<()> {
        unsafe {
            context.device.device_wait_idle()?;
        }

        let extent_3d = vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        };

        let allocator = &context.allocator;
        context.destroy_image(&mut allocator.lock(), &mut self.msaa_color);
        context.destroy_image(&mut allocator.lock(), &mut self.depth);
        context.destroy_image(&mut allocator.lock(), &mut self.resolve);

        self.msaa_color = Self::create_msaa_color(context.clone(), extent_3d)?;
        self.depth = Self::create_depth(context.clone(), extent_3d)?;
        self.resolve = Self::create_resolve(context.clone(), extent_3d)?;
        self.generation += 1;
        self.extent = extent;
        Ok(())
    }

    pub fn destroy(&mut self, context: Arc<RenderingContext>) {
        let allocator = &context.allocator;
        context.destroy_image(&mut allocator.lock(), &mut self.msaa_color);
        context.destroy_image(&mut allocator.lock(), &mut self.depth);
        context.destroy_image(&mut allocator.lock(), &mut self.resolve);
    }

    fn create_msaa_color(
        context: Arc<RenderingContext>,
        extent: vk::Extent3D,
    ) -> Result<AllocatedImage> {
        let allocator = &context.allocator;

        context.create_image(
            &mut allocator.lock(),
            extent,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::ImageAspectFlags::COLOR,
            context.msaa_samples.0,
            1,
        )
    }

    fn create_depth(
        context: Arc<RenderingContext>,
        extent: vk::Extent3D,
    ) -> Result<AllocatedImage> {
        let allocator = &context.allocator;
        context.create_image(
            &mut allocator.lock(),
            extent,
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
            context.msaa_samples.0,
            1,
        )
    }

    fn create_resolve(
        context: Arc<RenderingContext>,
        extent: vk::Extent3D,
    ) -> Result<AllocatedImage> {
        let allocator = &context.allocator;
        context.create_image(
            &mut allocator.lock(),
            extent,
            vk::Format::R16G16B16A16_UNORM,
            vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::ImageAspectFlags::COLOR,
            vk::SampleCountFlags::TYPE_1,
            1,
        )
    }
}

pub struct Renderer {
    post_process: PostProcessing,
    cluster_culler: ClusterCuller,
    shadow_renderer: ShadowRenderer,
    character_renderer: CharacterRenderer,
    shadow_sampler: vk::Sampler,
    gpu_profiler: GpuProfiler,
    lighting_set_layout: vk::DescriptorSetLayout,
    frame_set_layout: vk::DescriptorSetLayout,
    texture_descriptors: vk::DescriptorSet,
    texture_descriptor_set_layout: vk::DescriptorSetLayout,
    skin_descriptors: SkinDescriptors,
    global_descriptor_allocator: DescriptorAllocator,
    render_finished_semaphores: Vec<vk::Semaphore>,
    frame_number: usize,
    frames: Vec<Frame>,
    requested_extent: vk::Extent2D,
    pub targets: SceneTargets,
    pub swapchain: Swapchain,
    resources: Arc<Mutex<Resources>>,
    context: Arc<RenderingContext>,
}

impl Renderer {
    pub fn new(
        context: Arc<RenderingContext>,
        window: Arc<Window>,
        resources: Arc<Mutex<Resources>>,
    ) -> Result<Self> {
        let mut swapchain = Swapchain::new(context.clone(), window.clone())?;
        swapchain.resize()?;

        let allocator = &context.clone().allocator;

        let ratios = Vec::from([
            PoolSizeRatio {
                ty: vk::DescriptorType::UNIFORM_BUFFER,
                per_set: 3.0,
            },
            PoolSizeRatio {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                per_set: 5.0,
            },
            PoolSizeRatio {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                per_set: 2.0,
            },
        ]);
        let mut global_descriptor_allocator = DescriptorAllocator::new(
            ratios,
            FRAME_OVERLAP as u32,
            vk::DescriptorPoolCreateFlags::empty(),
        );

        let frame_set_layout_builder = DescriptorLayoutBuilder::new()
            .binding(
                0,
                vk::DescriptorType::UNIFORM_BUFFER,
                1,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                vk::DescriptorBindingFlags::empty(),
            )
            .binding(
                1,
                vk::DescriptorType::UNIFORM_BUFFER,
                1,
                vk::ShaderStageFlags::FRAGMENT,
                vk::DescriptorBindingFlags::empty(),
            )
            .binding(
                2,
                vk::DescriptorType::STORAGE_BUFFER,
                1,
                vk::ShaderStageFlags::VERTEX,
                vk::DescriptorBindingFlags::empty(),
            )
            .binding(
                3,
                vk::DescriptorType::STORAGE_BUFFER,
                1,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                vk::DescriptorBindingFlags::empty(),
            );
        let frame_set_layout = frame_set_layout_builder.build(&context.device, false)?;

        let lighting_set_layout_builder = DescriptorLayoutBuilder::new()
            .binding(
                0,
                vk::DescriptorType::STORAGE_BUFFER,
                1,
                vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                vk::DescriptorBindingFlags::empty(),
            )
            .binding(
                1,
                vk::DescriptorType::UNIFORM_BUFFER,
                1,
                vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE,
                vk::DescriptorBindingFlags::empty(),
            )
            .binding(
                2,
                vk::DescriptorType::STORAGE_BUFFER,
                1,
                vk::ShaderStageFlags::COMPUTE,
                vk::DescriptorBindingFlags::empty(),
            )
            .binding(
                3,
                vk::DescriptorType::STORAGE_BUFFER,
                1,
                vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT,
                vk::DescriptorBindingFlags::empty(),
            )
            .binding(
                4,
                vk::DescriptorType::STORAGE_BUFFER,
                1,
                vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT,
                vk::DescriptorBindingFlags::empty(),
            )
            .binding(
                5,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                1,
                vk::ShaderStageFlags::FRAGMENT,
                vk::DescriptorBindingFlags::empty(),
            )
            .binding(
                6,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                1,
                vk::ShaderStageFlags::FRAGMENT,
                vk::DescriptorBindingFlags::empty(),
            );
        let lighting_set_layout = lighting_set_layout_builder.build(&context.device, false)?;

        let skin_descriptors = SkinDescriptors::new(context.clone(), resources.clone())?;

        unsafe {
            let mut render_finished_semaphores: Vec<vk::Semaphore> =
                Vec::with_capacity(swapchain.images.len() as usize);
            for _ in 0..swapchain.images.len() {
                let render_finished_semaphore = context
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                render_finished_semaphores.push(render_finished_semaphore);
            }

            let mut frames: Vec<Frame> = Vec::with_capacity(FRAME_OVERLAP);

            for _ in 0..FRAME_OVERLAP {
                let image_available_semaphore = context
                    .device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                let in_flight_fence = context.device.create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )?;
                let command_pool = context.device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(context.queue_families.graphics)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )?;

                let &command_buffer = context
                    .device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(command_pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )?
                    .iter()
                    .next()
                    .unwrap();

                let global_uniform_buffer = context.create_buffer(
                    "Global Uniform Buffer",
                    &mut allocator.lock(),
                    std::mem::size_of::<GlobalUniformBufferObject>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )?;

                let toon_params_uniform_buffer = context.create_buffer(
                    "Toon Params Uniform Buffer",
                    &mut allocator.lock(),
                    std::mem::size_of::<ToonParams>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )?;

                let joint_buffer_size =
                    MAX_JOINTS as u64 * std::mem::size_of::<glam::Mat4>() as u64;
                let joint_buffer = context.create_buffer(
                    "Joint Buffer",
                    &mut allocator.lock(),
                    joint_buffer_size,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )?;
                let shadow_view_buffer_size =
                    MAX_SHADOW_VIEWS as u64 * std::mem::size_of::<GpuShadowView>() as u64;
                let shadow_view_buffer = context.create_buffer(
                    "Shadow View Buffer",
                    &mut allocator.lock(),
                    shadow_view_buffer_size,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )?;

                let lights_buffer_size = MAX_LIGHTS as u64 * std::mem::size_of::<GpuLight>() as u64;
                let lights_buffer = context.create_buffer(
                    "Lights Buffer",
                    &mut allocator.lock(),
                    lights_buffer_size,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )?;

                let lighting_params_uniform_buffer = context.create_buffer(
                    "Lighting Params Uniform Buffer",
                    &mut allocator.lock(),
                    std::mem::size_of::<LightingParamsUniformBufferObject>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )?;

                let cluster_aabbs_buffer = context.create_buffer(
                    "Cluster AABBs",
                    &mut allocator.lock(),
                    (CLUSTER_COUNT * 32) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    gpu_allocator::MemoryLocation::GpuOnly,
                )?;

                let cluster_counts_buffer = context.create_buffer(
                    "Cluster Counts",
                    &mut allocator.lock(),
                    (CLUSTER_COUNT * 4) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    gpu_allocator::MemoryLocation::GpuOnly,
                )?;

                let cluster_indices_buffer = context.create_buffer(
                    "Cluster Indices",
                    &mut allocator.lock(),
                    (CLUSTER_COUNT * MAX_LIGHTS_PER_CLUSTER * 4) as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    gpu_allocator::MemoryLocation::GpuOnly,
                )?;

                let post_process_uniform_buffer = context.create_buffer(
                    "Post Process Uniform Buffer",
                    &mut allocator.lock(),
                    std::mem::size_of::<PostProcessParams>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    gpu_allocator::MemoryLocation::CpuToGpu,
                )?;

                let frame_set = global_descriptor_allocator.allocate(
                    &context.device,
                    frame_set_layout,
                    None,
                )?;
                let lighting_set = global_descriptor_allocator.allocate(
                    &context.device,
                    lighting_set_layout,
                    None,
                )?;
                DescriptorWriter::new()
                    .buffer(
                        0,
                        vk::DescriptorType::UNIFORM_BUFFER,
                        global_uniform_buffer.buffer,
                        0,
                        std::mem::size_of::<GlobalUniformBufferObject>() as u64,
                    )
                    .buffer(
                        1,
                        vk::DescriptorType::UNIFORM_BUFFER,
                        toon_params_uniform_buffer.buffer,
                        0,
                        std::mem::size_of::<ToonParams>() as u64,
                    )
                    .buffer(
                        2,
                        vk::DescriptorType::STORAGE_BUFFER,
                        joint_buffer.buffer,
                        0,
                        vk::WHOLE_SIZE,
                    )
                    .buffer(
                        3,
                        vk::DescriptorType::STORAGE_BUFFER,
                        shadow_view_buffer.buffer,
                        0,
                        vk::WHOLE_SIZE,
                    )
                    .update(&context.device, frame_set);

                DescriptorWriter::new()
                    .buffer(
                        0,
                        vk::DescriptorType::STORAGE_BUFFER,
                        lights_buffer.buffer,
                        0,
                        vk::WHOLE_SIZE,
                    )
                    .buffer(
                        1,
                        vk::DescriptorType::UNIFORM_BUFFER,
                        lighting_params_uniform_buffer.buffer,
                        0,
                        std::mem::size_of::<LightingParamsUniformBufferObject>() as u64,
                    )
                    .buffer(
                        2,
                        vk::DescriptorType::STORAGE_BUFFER,
                        cluster_aabbs_buffer.buffer,
                        0,
                        vk::WHOLE_SIZE,
                    )
                    .buffer(
                        3,
                        vk::DescriptorType::STORAGE_BUFFER,
                        cluster_counts_buffer.buffer,
                        0,
                        vk::WHOLE_SIZE,
                    )
                    .buffer(
                        4,
                        vk::DescriptorType::STORAGE_BUFFER,
                        cluster_indices_buffer.buffer,
                        0,
                        vk::WHOLE_SIZE,
                    )
                    .update(&context.device, lighting_set);
                frames.push(Frame {
                    lighting_set,
                    frame_set,
                    post_process_uniform_buffer,
                    cluster_indices_buffer,
                    cluster_counts_buffer,
                    cluster_aabbs_buffer,
                    lighting_params_uniform_buffer,
                    lights_buffer,
                    shadow_view_buffer,
                    joint_buffer,
                    toon_params_uniform_buffer,
                    global_uniform_buffer,
                    image_available_semaphore,
                    in_flight_fence,
                    command_buffer,
                    command_pool,
                });
            }

            let targets = SceneTargets::new(context.clone(), swapchain.extent)?;

            let (texture_set, texture_set_layout) = {
                let res = resources.lock();
                (res.bindless.set, res.bindless.layout)
            };

            let shadow_renderer = ShadowRenderer::new(
                context.clone(),
                resources.clone(),
                frame_set_layout,
                skin_descriptors.skin_set_layout,
                skin_descriptors.skin_set,
            )?;
            let shadow_sampler = context.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                    .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE) // outside the map = lit
                    .compare_enable(true)
                    .compare_op(vk::CompareOp::LESS_OR_EQUAL),
                None,
            )?;

            for f in &frames {
                DescriptorWriter::new()
                    .image(
                        5,
                        0,
                        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        shadow_renderer.dir_shadow_map.image_view,
                        shadow_sampler,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )
                    .image(
                        6,
                        0,
                        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                        shadow_renderer.spot_shadow_map.image_view,
                        shadow_sampler,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    )
                    .update(&context.device, f.lighting_set);
            }

            let cluster_culler = ClusterCuller::new(context.clone(), lighting_set_layout)?;
            let post_process = PostProcessing::new(context.clone(), &targets)?;

            Ok(Self {
                post_process,
                cluster_culler,
                shadow_renderer,
                character_renderer: CharacterRenderer::new(
                    context.clone(),
                    resources.clone(),
                    &targets.msaa_color,
                    &targets.depth,
                    frame_set_layout,
                    lighting_set_layout,
                    skin_descriptors.skin_set_layout,
                    skin_descriptors.skin_set,
                )?,
                shadow_sampler,
                gpu_profiler: GpuProfiler::new(&context, FRAME_OVERLAP)?,
                lighting_set_layout,
                frame_set_layout,
                texture_descriptors: texture_set,
                texture_descriptor_set_layout: texture_set_layout,
                skin_descriptors,
                global_descriptor_allocator,
                render_finished_semaphores,
                frame_number: 0,
                frames,
                requested_extent: swapchain.extent,
                targets,
                swapchain,
                resources,
                context,
            })
        }
    }

    pub fn resize(&mut self) -> Result<()> {
        self.swapchain.resize()?;
        Ok(())
    }

    pub fn set_scene_extent(&mut self, extent: vk::Extent2D) {
        self.requested_extent = extent;
    }

    pub fn scene_generation(&self) -> u32 {
        self.targets.generation
    }

    pub fn extract_instances(
        q: Query<(
            &GlobalTransform,
            &ModelInstance,
            &Visibility,
            Option<&Animator>,
        )>,
        assets: Res<Assets>,
        mut out: ResMut<ExtractedFrame>,
    ) {
        let _s = tracy_client::span!("extract_instances");
        let res = assets.assets.lock();
        let frame = &mut out.0;
        frame.instances.clear();
        frame.joint_matrices.clear();

        for (gt, model_instance, vis, anim) in &q {
            if !vis.0 {
                continue;
            }
            let Some(model) = res.models.get(model_instance.0) else {
                continue;
            };

            let mut offsets = vec![u32::MAX; model.skins.len()];
            if let Some(anim) = anim {
                for (s, skin) in model.skins.iter().enumerate() {
                    let n = skin.joints.len();
                    let start = frame.joint_matrices.len();
                    if start + n > MAX_JOINTS as usize {
                        continue; // buffer full: this skin draws in bind pose
                    }
                    frame.joint_matrices.resize(start + n, Mat4::IDENTITY);
                    anim.write_skin(skin, &mut frame.joint_matrices[start..]);
                    offsets[s] = start as u32;
                }
            }
            frame.instances.push(RenderInstance {
                model: model_instance.0,
                transform: gt.0,
                skin_offsets: offsets,
            });
        }
    }

    pub fn extract_camera(
        q: Query<(&Camera, &Transform)>,
        renderer_state: Res<RendererState>,
        mut out: ResMut<ExtractedFrame>,
    ) {
        let _s = tracy_client::span!("extract_camera");
        for (cam, transform) in &q {
            let camera = &mut out.0.camera;
            let (yaw, pitch, roll) = transform.rotation.to_euler(glam::EulerRot::YXZ);
            camera.yaw = yaw.to_degrees();
            camera.pitch = pitch.to_degrees();
            camera.roll = roll.to_degrees();
            camera.position = transform.translation;
            camera.fov_y = cam.fov_y;
            camera.near = cam.near;
            camera.far = cam.far;
            {
                let r_ = &mut renderer_state.renderer.lock();
                camera.aspect = r_.targets.extent.width as f32 / r_.targets.extent.height as f32;
            }
            camera.update_camera_vectors();
        }
    }

    pub fn extract_lights(
        points: Query<(&GlobalTransform, &PointLight)>,
        spots: Query<(&GlobalTransform, &SpotLight, Has<Shadow>)>,
        dir: Option<Single<(&GlobalTransform, &DirectionalLight)>>,
        settings: Res<ShadowSettings>,
        mut out: ResMut<ExtractedFrame>,
    ) {
        let frame = &mut out.0;
        frame.dir_light = dir.map(|query| {
            let forward = query.0.0.transform_vector3(glam::Vec3::NEG_Z).normalize();
            GpuDirectional {
                color_intensity: query.1.color.extend(query.1.intensity),
                direction: (-forward).extend(1.0),
            }
        });
        let lights = &mut frame.lights;
        lights.clear();
        for (gt, l) in &points {
            if lights.len() >= lighting::MAX_LIGHTS {
                break;
            }
            lights.push(GpuLight {
                position_range: gt.0.w_axis.truncate().extend(l.range),
                color_intensity: l.color.extend(l.intensity),
                direction_type: glam::Vec4::ZERO,
                spot_params: glam::Vec4::new(0.0, 0.0, -1.0, 0.0),
            });
        }
        let cam_pos = frame.camera.position;
        let mut cands: Vec<SpotCand> = Vec::new();
        for (gt, l, s) in &spots {
            if lights.len() >= lighting::MAX_LIGHTS {
                break;
            }
            let dir = gt.0.transform_vector3(glam::Vec3::NEG_Z).normalize();
            let pos = gt.0.w_axis.truncate();
            if s {
                cands.push(SpotCand {
                    score: l.intensity * l.range / (1.0 + pos.distance_squared(cam_pos)),
                    light_idx: lights.len(),
                    pos,
                    dir,
                    outer: l.outer_angle,
                    range: l.range,
                });
            }
            lights.push(GpuLight {
                position_range: pos.extend(l.range),
                color_intensity: l.color.extend(l.intensity),
                direction_type: dir.extend(1.0),
                spot_params: glam::Vec4::new(l.inner_angle.cos(), l.outer_angle.cos(), -1.0, 0.0),
            });
        }
        cands.sort_by(|a, b| b.score.total_cmp(&a.score));
        frame.spot_shadows.clear();
        for (layer, c) in cands.iter().take(MAX_SPOT_SHADOWS).enumerate() {
            lights[c.light_idx].spot_params.z = layer as f32;
            let fov = spot_fov(c.outer);
            frame.spot_shadows.push(ShadowView {
                view_proj: shadow_renderer::spot_view_proj(c.pos, c.dir, c.outer, c.range),
                layer: layer as u32,
                params: glam::Vec4::new(
                    settings.spot_depth_bias,
                    settings.spot_normal_bias,
                    c.range,
                    2.0 * (fov * 0.5).tan() / SPOT_RES as f32,
                ),
            });
        }
    }

    pub fn extract_dir_shadows(
        dir: Option<Single<(&GlobalTransform, &DirectionalLight)>>,
        settings: Res<ShadowSettings>,
        mut out: ResMut<ExtractedFrame>,
    ) {
        let frame = &mut out.0;
        frame.cascades.clear();
        let Some(dir) = dir else { return };

        // direction the light TRAVELS (extract_lights stores the negation for the GPU)
        let light_dir = dir.0.0.transform_vector3(glam::Vec3::NEG_Z).normalize();

        let (view, fov_y, near, far, aspect) = {
            let c = &frame.camera;
            (
                c.get_view_matrix(),
                c.fov_y.to_radians(),
                c.near,
                settings.shadow_far.min(c.far),
                c.aspect,
            )
        };

        let splits = shadow_renderer::cascade_splits(near, far, 0.75);
        let mut prev = near;
        for (i, &split) in splits.iter().enumerate() {
            let c = shadow_renderer::dir_cascade(
                view,
                fov_y,
                aspect,
                prev,
                split,
                light_dir,
                CASCADE_RES,
                settings.caster_range,
            );

            let texel_world = 2.0 * c.radius / CASCADE_RES as f32;
            // ortho depth is linear: depth_range is the world distance covered by 0..1
            let depth_bias = texel_world * settings.cascade_depth_bias / c.depth_range;

            frame.cascades.push(ShadowView {
                view_proj: c.view_proj,
                layer: i as u32,
                params: glam::Vec4::new(
                    depth_bias,
                    settings.cascade_normal_bias,
                    split,
                    texel_world,
                ),
            });
            prev = split;
        }
    }

    pub fn advance_animators(
        mut q: Query<(&ModelInstance, &mut Animator)>,
        assets: Res<Assets>,
        time: Res<Time>,
    ) {
        let _s = tracy_client::span!("advance_animators");
        let res = assets.assets.lock();
        for (mi, mut anim) in &mut q {
            let Some(model) = res.models.get(mi.0) else {
                continue;
            };
            let a = &mut *anim;
            a.update(time.dt, &model.skeleton, model.clips.get(a.clip));
        }
    }

    fn upload_uniform_buffers(
        render_frame: &RenderFrame,
        scene_targets: &SceneTargets,
        frame: &Frame,
    ) {
        let _s = tracy_client::span!("upload_uniform_buffer");
        unsafe {
            let mut proj = glam::Mat4::perspective_rh(
                render_frame.camera.fov_y.to_radians(),
                scene_targets.extent.width as f32 / scene_targets.extent.height as f32,
                render_frame.camera.near,
                render_frame.camera.far,
            );
            proj.y_axis.y *= -1.0;

            let view = render_frame.camera.get_view_matrix();

            let ubo = GlobalUniformBufferObject {
                view,
                proj,
                cam_pos: render_frame.camera.position.extend(0.0),
            };
            let ubo_ptr = frame
                .global_uniform_buffer
                .allocation
                .mapped_ptr()
                .unwrap()
                .as_ptr();
            std::ptr::copy_nonoverlapping(&ubo, ubo_ptr.cast(), 1);

            let toon_ubo_ptr = frame
                .toon_params_uniform_buffer
                .allocation
                .mapped_ptr()
                .unwrap()
                .as_ptr();
            std::ptr::copy_nonoverlapping(&render_frame.toon_ubo, toon_ubo_ptr.cast(), 1);

            let (dir_direction, dir_color_intensity) = match &render_frame.dir_light {
                Some(d) => (d.direction, d.color_intensity),
                None => (glam::Vec4::ZERO, glam::Vec4::ZERO),
            };
            let lighting_ubo = LightingParamsUniformBufferObject {
                view,
                inv_proj: proj.inverse(),
                screen_size: glam::Vec2::new(
                    scene_targets.extent.width as f32,
                    scene_targets.extent.height as f32,
                ),
                near: render_frame.camera.near,
                far: render_frame.camera.far,
                grid: CLUSTER_GRID.extend(0),
                dir_direction,
                dir_color_intensity,
                light_count: render_frame.lights.len() as u32,
                _pad: [0; 3],
            };
            let lighting_ubo_ptr = frame
                .lighting_params_uniform_buffer
                .allocation
                .mapped_ptr()
                .unwrap()
                .as_ptr();
            std::ptr::copy_nonoverlapping(&lighting_ubo, lighting_ubo_ptr.cast(), 1);
            let post_process_ubo_ptr = frame
                .post_process_uniform_buffer
                .allocation
                .mapped_ptr()
                .unwrap()
                .as_ptr();

            std::ptr::copy_nonoverlapping(
                &render_frame.post_process_ubo,
                post_process_ubo_ptr.cast(),
                1,
            );
        }
    }

    fn upload_joints(frame: &Frame, render_frame: &RenderFrame) {
        unsafe {
            let _s = tracy_client::span!("upload joint buffer");
            let joints: &mut [Mat4] = {
                let ptr = frame.joint_buffer.allocation.mapped_ptr().unwrap().as_ptr() as *mut Mat4;
                std::slice::from_raw_parts_mut(ptr, MAX_JOINTS as usize)
            };
            let n = render_frame.joint_matrices.len().min(joints.len());
            joints[..n].copy_from_slice(&render_frame.joint_matrices[..n]);
        }
    }

    fn upload_lights(frame: &Frame, render_frame: &RenderFrame) {
        let _s = tracy_client::span!("upload lights");
        unsafe {
            let lights = {
                let ptr = frame
                    .lights_buffer
                    .allocation
                    .mapped_ptr()
                    .unwrap()
                    .as_ptr() as *mut GpuLight;
                std::slice::from_raw_parts_mut(ptr, MAX_LIGHTS)
            };
            let n = render_frame.lights.len().min(lights.len());
            lights[..n].copy_from_slice(&render_frame.lights[..n]);
        }
    }

    fn upload_shadow_views(frame: &Frame, render_frame: &RenderFrame) {
        let _s = tracy_client::span!("upload shadow views");
        unsafe {
            let dst = {
                let ptr = frame
                    .shadow_view_buffer
                    .allocation
                    .mapped_ptr()
                    .unwrap()
                    .as_ptr() as *mut GpuShadowView;
                std::slice::from_raw_parts_mut(ptr, MAX_SHADOW_VIEWS)
            };

            for (i, v) in render_frame.cascades.iter().take(CASCADE_COUNT).enumerate() {
                dst[i] = GpuShadowView {
                    view_proj: v.view_proj,
                    params: v.params,
                };
            }
            for v in render_frame.spot_shadows.iter().take(MAX_SPOT_SHADOWS) {
                dst[CASCADE_COUNT + v.layer as usize] = GpuShadowView {
                    view_proj: v.view_proj,
                    params: v.params,
                };
            }
        }
    }

    pub fn render(
        &mut self,
        render_frame: &RenderFrame,
        exts: &mut [&mut dyn RenderExtension],
    ) -> Result<()> {
        unsafe {
            let frame_index = self.frame_number % FRAME_OVERLAP;
            let frame = &self.frames[frame_index];

            {
                let _s = tracy_client::span!("wait_for_fences");
                // Wait until gpu finished rendering last frame
                self.context
                    .device
                    .wait_for_fences(&[frame.in_flight_fence], true, u64::MAX)?;
            }
            {
                let _s = tracy_client::span!("bindless collect");
                let mut res = self.resources.lock();
                res.bindless
                    .collect(self.frame_number as u64, FRAME_OVERLAP as u64);
            }

            Self::upload_joints(frame, render_frame);
            Self::upload_lights(frame, render_frame);
            Self::upload_shadow_views(frame, render_frame);

            self.gpu_profiler
                .collect(&self.context.device, frame_index)?;
            self.gpu_profiler.sync();

            if self.swapchain.check_extent().is_err() {
                return Ok(());
            }

            if self.swapchain.is_dirty {
                self.swapchain.resize()?;
                self.swapchain.is_dirty = false;
                return Ok(());
            }

            if self.targets.extent != self.requested_extent
                && self.requested_extent.width > 0
                && self.requested_extent.height > 0
            {
                self.targets
                    .resize(self.context.clone(), self.requested_extent)?;
                self.post_process.resize(&self.targets);
            }

            let Some(image_index) = self
                .swapchain
                .acquire_next_image(frame.image_available_semaphore)?
            else {
                return Ok(());
            };

            self.context.device.reset_fences(&[frame.in_flight_fence])?;

            self.context
                .device
                .reset_command_buffer(frame.command_buffer, vk::CommandBufferResetFlags::empty())?;

            self.context.device.begin_command_buffer(
                frame.command_buffer,
                &vk::CommandBufferBeginInfo::default()
                    .flags(CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;

            self.gpu_profiler
                .begin_frame(&self.context.device, frame.command_buffer, frame_index);

            Self::upload_uniform_buffers(&render_frame, &self.targets, frame);

            let mut graph = RenderGraph::new();
            let dir_shadow_map = graph.import_image(
                self.shadow_renderer.dir_shadow_map.image,
                self.shadow_renderer.dir_shadow_map.image_view,
                self.shadow_renderer.dir_shadow_map.extent,
                vk::ImageAspectFlags::DEPTH,
                ImportState::previous_frame(),
            );
            let spot_shadow_map = graph.import_image(
                self.shadow_renderer.spot_shadow_map.image,
                self.shadow_renderer.spot_shadow_map.image_view,
                self.shadow_renderer.spot_shadow_map.extent,
                vk::ImageAspectFlags::DEPTH,
                ImportState::previous_frame(),
            );
            let msaa_color = graph.import_image(
                self.targets.msaa_color.image,
                self.targets.msaa_color.image_view,
                self.targets.msaa_color.extent,
                vk::ImageAspectFlags::COLOR,
                ImportState::previous_frame(),
            );
            let depth = graph.import_image(
                self.targets.depth.image,
                self.targets.depth.image_view,
                self.targets.depth.extent,
                vk::ImageAspectFlags::DEPTH,
                ImportState::previous_frame(),
            );
            let resolve = graph.import_image(
                self.targets.resolve.image,
                self.targets.resolve.image_view,
                self.targets.resolve.extent,
                vk::ImageAspectFlags::COLOR,
                ImportState::previous_frame(),
            );
            let wait_stage = vk::PipelineStageFlags2::TRANSFER;
            let backbuffer = graph.import_image(
                self.swapchain.images[image_index as usize],
                self.swapchain.image_views[image_index as usize],
                vk::Extent3D {
                    width: self.swapchain.extent.width,
                    height: self.swapchain.extent.height,
                    depth: 1,
                },
                vk::ImageAspectFlags::COLOR,
                ImportState::acquired(wait_stage),
            );

            let Renderer {
                shadow_renderer,
                cluster_culler,
                character_renderer,
                post_process,
                ..
            } = self;

            add_pass!(
                graph,
                "shadows",
                |b| {
                    b.use_image(dir_shadow_map, ImageAccess::DepthAttachmentWrite);
                    b.use_image(spot_shadow_map, ImageAccess::DepthAttachmentWrite);
                },
                |ctx| {
                    shadow_renderer.record_commands(frame, render_frame);
                }
            );

            add_pass!(
                graph,
                "cluster_cull",
                |_| {}, // buffers: add BufferAccess uses once you have buffer support
                |ctx| {
                    cluster_culler.record_commands(frame);
                }
            );

            add_pass!(
                graph,
                "characters",
                |b| {
                    b.use_image(dir_shadow_map, ImageAccess::FragmentSampled);
                    b.use_image(spot_shadow_map, ImageAccess::FragmentSampled);
                    b.use_image(msaa_color, ImageAccess::ColorAttachmentWrite);
                    b.use_image(depth, ImageAccess::DepthAttachmentWrite);
                },
                |ctx| {
                    character_renderer.record_commands(
                        frame,
                        ctx.images[2],
                        ctx.images[3],
                        self.targets.extent,
                        self.texture_descriptors,
                        render_frame,
                    );
                }
            );

            add_pass!(
                graph,
                "post_process",
                |b| {
                    b.use_image(msaa_color, ImageAccess::ComputeSampled);
                    b.use_image(resolve, ImageAccess::ComputeStorageWrite);
                },
                |ctx| {
                    post_process.record_commands(frame, self.targets.extent);
                }
            );

            let res = GraphResources {
                scene_color: resolve,
                scene_color_view: self.targets.resolve.image_view,
                depth: depth,
                backbuffer: backbuffer,
                scene_extent: self.targets.extent,
                swapchain_extent: self.swapchain.extent,
                frame_index,
                scene_generation: self.targets.generation,
            };

            for e in exts.iter_mut() {
                e.build_passes(&mut graph, &res);
            }

            if !graph.is_written(res.backbuffer) {
                add_pass!(
                    graph,
                    "blit_to_swapchain",
                    |b| {
                        b.use_image(resolve, ImageAccess::TransferSrc);
                        b.use_image(backbuffer, ImageAccess::TransferDst);
                    },
                    |ctx| {
                        self.context.copy_image_to_image(
                            frame.command_buffer,
                            ctx.images[0].image,
                            ctx.images[1].image,
                            self.targets.extent,
                            self.swapchain.extent,
                        );
                    }
                );
            }

            add_pass!(
                graph,
                "present_transition",
                |b| b.use_image(backbuffer, ImageAccess::Present),
                |_| {}
            );

            graph.execute(
                &self.context.device,
                frame.command_buffer,
                frame.command_pool,
                &mut self.gpu_profiler,
                frame_index,
            );

            self.context
                .device
                .end_command_buffer(frame.command_buffer)?;

            let render_finished_semaphore = self.render_finished_semaphores[image_index as usize];

            {
                let _s = tracy_client::span!("queue_submit");
                self.context.device.queue_submit2(
                    self.context.queues[self.context.queue_families.graphics as usize],
                    &[vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&[vk::SemaphoreSubmitInfo::default()
                            .semaphore(frame.image_available_semaphore)
                            .stage_mask(vk::PipelineStageFlags2::TRANSFER)])
                        .signal_semaphore_infos(&[vk::SemaphoreSubmitInfo::default()
                            .semaphore(render_finished_semaphore)
                            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)])
                        .command_buffer_infos(&[vk::CommandBufferSubmitInfo::default()
                            .command_buffer(frame.command_buffer)])],
                    frame.in_flight_fence,
                )?;
            }
            {
                let _s = tracy_client::span!("present");
                self.swapchain
                    .present(image_index, render_finished_semaphore)?;
            }

            self.frame_number += 1;
            tracy_client::frame_mark();

            Ok(())
        }
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            self.context.device.device_wait_idle().unwrap();

            self.targets.destroy(self.context.clone());

            self.render_finished_semaphores
                .drain(..)
                .for_each(|semaphore| {
                    self.context.device.destroy_semaphore(semaphore, None);
                });
            let allocator = &self.context.allocator;

            self.frames.drain(..).for_each(|mut frame| {
                self.context
                    .device
                    .destroy_semaphore(frame.image_available_semaphore, None);
                self.context
                    .device
                    .destroy_fence(frame.in_flight_fence, None);
                self.context
                    .device
                    .free_command_buffers(frame.command_pool, &[frame.command_buffer]);
                self.context
                    .device
                    .destroy_command_pool(frame.command_pool, None);
                self.context
                    .destroy_buffer(&mut allocator.lock(), &mut frame.joint_buffer);
                self.context
                    .destroy_buffer(&mut allocator.lock(), &mut frame.toon_params_uniform_buffer);
                self.context
                    .destroy_buffer(&mut allocator.lock(), &mut frame.global_uniform_buffer);
                self.context
                    .destroy_buffer(&mut allocator.lock(), &mut frame.shadow_view_buffer);
                self.context
                    .destroy_buffer(&mut allocator.lock(), &mut frame.lights_buffer);
                self.context
                    .destroy_buffer(&mut allocator.lock(), &mut frame.cluster_aabbs_buffer);
                self.context
                    .destroy_buffer(&mut allocator.lock(), &mut frame.cluster_counts_buffer);
                self.context.destroy_buffer(
                    &mut allocator.lock(),
                    &mut frame.post_process_uniform_buffer,
                );
                self.context
                    .destroy_buffer(&mut allocator.lock(), &mut frame.cluster_indices_buffer);
                self.context.destroy_buffer(
                    &mut allocator.lock(),
                    &mut frame.lighting_params_uniform_buffer,
                );
            });
            self.context
                .device
                .destroy_sampler(self.shadow_sampler, None);
            self.context
                .device
                .destroy_descriptor_set_layout(self.frame_set_layout, None);
            self.context
                .device
                .destroy_descriptor_set_layout(self.lighting_set_layout, None);

            self.gpu_profiler.destroy(&self.context.device);

            self.global_descriptor_allocator
                .destroy(&self.context.device);
        }
    }
}
