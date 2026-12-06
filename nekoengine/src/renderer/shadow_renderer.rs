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

use anyhow::Result;
use ash::vk;
use bevy_ecs::{component::Component, resource::Resource};
use glam::{Mat4, Vec3, Vec4};
use gpu_allocator::vulkan::Allocator;
use parking_lot::Mutex;
use std::{mem::ManuallyDrop, sync::Arc};

use crate::{
    gpu::context::{AllocatedImage, RenderingContext},
    renderer::{Frame, RenderFrame},
    resources::{self, Resources, data::ModelVertex, geometry_pool::GeometryPool},
};

pub const CASCADE_COUNT: usize = 4;
pub const MAX_SPOT_SHADOWS: usize = 8;
pub const MAX_SHADOW_VIEWS: usize = CASCADE_COUNT + MAX_SPOT_SHADOWS;
pub const CASCADE_RES: u32 = 2048;
pub const SPOT_RES: u32 = 1024;

#[derive(Component)]
pub struct Shadow;

#[derive(Resource)]
pub struct ShadowSettings {
    pub shadow_far: f32,
    pub caster_range: f32,
    pub cascade_normal_bias: f32,
    pub cascade_depth_bias: f32,
    pub spot_normal_bias: f32,
    pub spot_depth_bias: f32,
}

pub struct ShadowView {
    pub view_proj: glam::Mat4,
    pub layer: u32,
    pub params: glam::Vec4, // x: depth bias, y: normal bias, z: split far (cascades), w: world texel size
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuShadowView {
    pub view_proj: glam::Mat4,
    pub params: glam::Vec4, // x: depth bias, y: normal bias, z: split far (cascades), w: world texel size
}

struct DrawItem {
    index_page: u32,
    vertex_page: u32,
    skin_page: u32,
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
    mesh_transform: glam::Mat4,
    skin_delta: i32,
    joint_offset: u32,
}

#[repr(C)]
struct ShadowPushConstants {
    model: glam::Mat4,
    skin_page: u32,
    skin_delta: i32,
    joint_offset: u32,
    view_index: u32,
}

pub struct ShadowRenderer {
    skin_set: vk::DescriptorSet,
    skin_set_layout: vk::DescriptorSetLayout,
    shadow_pipeline: vk::Pipeline,
    shadow_pipeline_layout: vk::PipelineLayout,
    spot_shadow_map_views: Vec<vk::ImageView>,
    pub spot_shadow_map: AllocatedImage,
    dir_shadow_map_views: Vec<vk::ImageView>,
    pub dir_shadow_map: AllocatedImage,
    resources: Arc<Mutex<Resources>>,
    context: Arc<RenderingContext>,
}

impl ShadowRenderer {
    pub fn new<'a>(
        context: Arc<RenderingContext>,
        resources: Arc<Mutex<Resources>>,
        frame_set_layout: vk::DescriptorSetLayout,
        skin_set_layout: vk::DescriptorSetLayout,
        skin_set: vk::DescriptorSet,
    ) -> Result<Self> {
        let allocator = &context.allocator;
        let dir_shadow_map = context.create_image(
            &mut allocator.lock(),
            vk::Extent3D {
                width: CASCADE_RES,
                height: CASCADE_RES,
                depth: 1,
            },
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::DEPTH,
            vk::SampleCountFlags::TYPE_1,
            CASCADE_COUNT as u32,
        )?;
        let mut dir_shadow_map_views = Vec::with_capacity(CASCADE_COUNT);
        for layer in 0..CASCADE_COUNT {
            dir_shadow_map_views.push(context.create_image_view(
                dir_shadow_map.image,
                vk::ImageViewType::TYPE_2D,
                dir_shadow_map.image_format,
                vk::ImageAspectFlags::DEPTH,
                layer as u32,
                1,
            )?);
        }
        let spot_shadow_map = context.create_image(
            &mut allocator.lock(),
            vk::Extent3D {
                width: SPOT_RES,
                height: SPOT_RES,
                depth: 1,
            },
            vk::Format::D32_SFLOAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::DEPTH,
            vk::SampleCountFlags::TYPE_1,
            MAX_SPOT_SHADOWS as u32,
        )?;
        let mut spot_shadow_map_views = Vec::with_capacity(MAX_SPOT_SHADOWS);
        for layer in 0..MAX_SPOT_SHADOWS {
            spot_shadow_map_views.push(context.create_image_view(
                spot_shadow_map.image,
                vk::ImageViewType::TYPE_2D,
                spot_shadow_map.image_format,
                vk::ImageAspectFlags::DEPTH,
                layer as u32,
                1,
            )?);
        }

        let push_constant_range = vk::PushConstantRange::default()
            .offset(0)
            .size(std::mem::size_of::<ShadowPushConstants>() as u32)
            .stage_flags(vk::ShaderStageFlags::VERTEX);

        let mut shadow_set_layouts = Vec::new();
        shadow_set_layouts.push(frame_set_layout);
        shadow_set_layouts.push(skin_set_layout);
        let shadow_pipeline_layout = unsafe {
            context.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&shadow_set_layouts)
                    .push_constant_ranges(&[push_constant_range]),
                None,
            )?
        };

        let vertex_shader = resources::load_shader_module(
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/res/compiled_shaders/shadow_map.vert.spv"
            )),
            &context.device,
        )?;

        let fragment_shader = resources::load_shader_module(
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/res/compiled_shaders/shadow_map.frag.spv"
            )),
            &context.device,
        )?;

        let binding_descriptions = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<ModelVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];

        let attribute_descriptions = [vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(std::mem::offset_of!(ModelVertex, position) as u32)];

        let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding_descriptions)
            .vertex_attribute_descriptions(&attribute_descriptions);

        let extent = vk::Extent2D {
            width: CASCADE_RES,
            height: CASCADE_RES,
        };

        let shadow_pipeline = context.create_graphics_pipeline(
            extent,
            None,
            Some(dir_shadow_map.image_format),
            vertex_shader,
            fragment_shader,
            shadow_pipeline_layout,
            Default::default(),
            vertex_input_state,
            vk::SampleCountFlags::TYPE_1,
            vk::CullModeFlags::NONE,
            true,
        )?;

        unsafe {
            context.device.destroy_shader_module(vertex_shader, None);
            context.device.destroy_shader_module(fragment_shader, None);
        }

        Ok(Self {
            skin_set,
            skin_set_layout,
            shadow_pipeline,
            shadow_pipeline_layout,
            spot_shadow_map_views,
            spot_shadow_map,
            dir_shadow_map_views,
            dir_shadow_map,
            resources,
            context,
        })
    }

    pub fn record_commands(&self, frame: &Frame, render_frame: &RenderFrame) {
        let _main = tracy_client::span!("shadow renderer record commands");

        let mut items = Vec::new();
        let res = self.resources.lock();
        let geo = res.geometry();
        {
            {
                let _s = tracy_client::span!("build draw items");
                for inst in render_frame.instances.iter() {
                    let Some(model) = res.models.get(inst.model) else {
                        continue;
                    };

                    for &mh in &model.meshes {
                        let Some(mesh) = res.meshes.get(mh) else {
                            continue;
                        };
                        let Some(mat) = res.material(mesh.material) else {
                            continue;
                        };

                        //if mat.alpha_mode == AlphaMode::Blend { continue; }

                        let Some(tex) = res.texture(mat.base_color) else {
                            continue;
                        };

                        let (model_matrix, joint_offset, skin_delta) = match &mesh.skin_alloc {
                            Some((alloc, skin_idx)) => (
                                inst.transform,
                                inst.skin_offsets[*skin_idx],
                                alloc.offset_units() as i32
                                    - mesh.vertex_alloc.offset_units() as i32,
                            ),
                            None => (inst.transform * mesh.transform, u32::MAX, 0),
                        };

                        items.push(DrawItem {
                            index_page: mesh.index_alloc.page,
                            vertex_page: mesh.vertex_alloc.page,
                            skin_page: mesh.skin_alloc.as_ref().map(|(a, _)| a.page).unwrap_or(0),
                            first_index: mesh.index_alloc.offset_units(),
                            index_count: mesh.index_alloc.units,
                            vertex_offset: mesh.vertex_alloc.offset_units() as i32,
                            mesh_transform: model_matrix,
                            skin_delta,
                            joint_offset,
                        });
                    }
                }
            }

            {
                let _s = tracy_client::span!("sort");
                items.sort_unstable_by_key(|i| (i.index_page, i.vertex_page));
            }

            let extent_cascades = vk::Extent2D {
                width: CASCADE_RES,
                height: CASCADE_RES,
            };
            for shadow_view in &render_frame.cascades {
                let _s = tracy_client::span!("record draws cascades");
                self.draw_geometry(
                    frame,
                    extent_cascades,
                    &items,
                    geo,
                    shadow_view.layer,
                    self.dir_shadow_map_views[shadow_view.layer as usize],
                );
            }
            let extent_spot = vk::Extent2D {
                width: SPOT_RES,
                height: SPOT_RES,
            };
            for shadow_view in &render_frame.spot_shadows {
                let _s = tracy_client::span!("record draws spot");
                self.draw_geometry(
                    frame,
                    extent_spot,
                    &items,
                    geo,
                    CASCADE_COUNT as u32 + shadow_view.layer,
                    self.spot_shadow_map_views[shadow_view.layer as usize],
                );
            }
        }
    }

    fn draw_geometry(
        &self,
        frame: &Frame,
        extent: vk::Extent2D,
        items: &Vec<DrawItem>,
        geo: &GeometryPool,
        view_index: u32,
        image_view: vk::ImageView,
    ) {
        self.context.begin_rendering(
            frame.command_buffer,
            None,
            Some(image_view),
            vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
            vk::Rect2D::default().extent(extent),
            None,
            vk::AttachmentLoadOp::CLEAR,
        );
        unsafe {
            self.context.device.cmd_set_viewport(
                frame.command_buffer,
                0,
                &[vk::Viewport::default()
                    .width(extent.width as f32)
                    .height(extent.height as f32)
                    .min_depth(0.0)
                    .max_depth(1.0)],
            );

            self.context.device.cmd_set_scissor(
                frame.command_buffer,
                0,
                &[vk::Rect2D::default().extent(extent)],
            );

            self.context.device.cmd_bind_pipeline(
                frame.command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline,
            );

            self.context
                .device
                .cmd_set_depth_bias(frame.command_buffer, 1.25, 0.0, 1.75);

            self.context.device.cmd_bind_descriptor_sets(
                frame.command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                0,
                &[frame.frame_set],
                &[],
            );

            self.context.device.cmd_bind_descriptor_sets(
                frame.command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.shadow_pipeline_layout,
                1,
                &[self.skin_set],
                &[],
            );
        }
        let mut bound_index_page = u32::MAX;
        let mut bound_vertex_page = u32::MAX;
        unsafe {
            for item in items {
                if item.index_page != bound_index_page {
                    let page = geo.indices.get_page(item.index_page as usize);
                    self.context.device.cmd_bind_index_buffer(
                        frame.command_buffer,
                        page.vk_buffer(),
                        0,
                        vk::IndexType::UINT32,
                    );
                    bound_index_page = item.index_page;
                }
                let page = geo.vertices.get_page(item.vertex_page as usize);

                let push_constants = ShadowPushConstants {
                    model: item.mesh_transform,
                    skin_page: item.skin_page,
                    skin_delta: item.skin_delta,
                    joint_offset: item.joint_offset,
                    view_index,
                };

                self.context.device.cmd_push_constants(
                    frame.command_buffer,
                    self.shadow_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    std::slice::from_raw_parts(
                        &push_constants as *const _ as *const u8,
                        std::mem::size_of::<ShadowPushConstants>(),
                    ),
                );

                if bound_vertex_page != item.vertex_page {
                    self.context.device.cmd_bind_vertex_buffers(
                        frame.command_buffer,
                        0,
                        &[page.vk_buffer()],
                        &[0],
                    );
                    bound_vertex_page = item.vertex_page;
                }

                self.context.device.cmd_draw_indexed(
                    frame.command_buffer,
                    item.index_count,
                    1,
                    item.first_index,
                    item.vertex_offset,
                    0,
                );
            }

            self.context.device.cmd_end_rendering(frame.command_buffer);
        }
    }
}

impl Drop for ShadowRenderer {
    fn drop(&mut self) {
        unsafe {
            self.dir_shadow_map_views.drain(..).for_each(|image_view| {
                self.context.device.destroy_image_view(image_view, None);
            });
            self.spot_shadow_map_views.drain(..).for_each(|image_view| {
                self.context.device.destroy_image_view(image_view, None);
            });
            self.context
                .device
                .destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            self.context
                .device
                .destroy_pipeline(self.shadow_pipeline, None);

            let allocator = &self.context.allocator;
            self.context
                .destroy_image(&mut allocator.lock(), &mut self.dir_shadow_map);
            self.context
                .destroy_image(&mut allocator.lock(), &mut self.spot_shadow_map);
        }
    }
}

pub struct CascadeResult {
    pub view_proj: Mat4,
    pub radius: f32,
    pub depth_range: f32,
}

pub fn spot_fov(outer_angle: f32) -> f32 {
    (outer_angle * 2.0 + 0.05).min(170f32.to_radians())
}

const SPOT_NEAR: f32 = 0.5;

pub fn spot_view_proj(pos: Vec3, dir: Vec3, outer_angle: f32, range: f32) -> Mat4 {
    let up = if dir.y.abs() > 0.99 { Vec3::X } else { Vec3::Y };
    let view = Mat4::look_at_rh(pos, pos + dir, up);
    // outer_angle is a half-angle, so fov = 2x it, plus slack for PCF taps
    let fov = spot_fov(outer_angle);
    let mut proj = Mat4::perspective_rh(fov, 1.0, SPOT_NEAR, range);
    proj.y_axis.y *= -1.0;
    proj * view
}

pub fn dir_cascade(
    cam_view: Mat4,
    fov_y: f32,
    aspect: f32,
    slice_near: f32,
    slice_far: f32,
    light_dir: Vec3, /* direction light travels */
    res: u32,
    caster_range: f32,
) -> CascadeResult {
    // 1. frustum slice corners in world space (Vulkan depth 0..1)
    let inv = (Mat4::perspective_rh(fov_y, aspect, slice_near, slice_far) * cam_view).inverse();
    let mut corners = [Vec3::ZERO; 8];
    let mut i = 0;
    for z in [0.0, 1.0] {
        for y in [-1.0, 1.0] {
            for x in [-1.0, 1.0] {
                let p = inv * Vec4::new(x, y, z, 1.0);
                corners[i] = p.truncate() / p.w;
                i += 1;
            }
        }
    }
    let center = corners.iter().copied().sum::<Vec3>() / 8.0;
    let mut radius = corners
        .iter()
        .map(|c| c.distance(center))
        .fold(0.0, f32::max);
    radius = (radius * 16.0).ceil() / 16.0; // stable size

    // 2. light view, pulled back so off-screen casters still land in the map
    let up = if light_dir.y.abs() > 0.99 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let eye = center - light_dir * (radius + caster_range);
    let view = Mat4::look_at_rh(eye, center, up);
    let mut proj = Mat4::orthographic_rh(
        -radius,
        radius,
        -radius,
        radius,
        0.0,
        2.0 * radius + caster_range,
    );
    proj.y_axis.y *= -1.0;

    // 3. texel snapping: shift the projection so the world origin lands on a texel center
    let origin = (proj * view) * Vec4::new(0.0, 0.0, 0.0, 1.0);
    let half = res as f32 * 0.5;
    let sx = origin.x * half;
    let sy = origin.y * half;
    proj.w_axis.x += (sx.round() - sx) / half;
    proj.w_axis.y += (sy.round() - sy) / half;

    CascadeResult {
        view_proj: proj * view,
        radius,
        depth_range: 2.0 * radius + caster_range,
    }
}

pub fn cascade_splits(near: f32, far: f32, lambda: f32) -> [f32; CASCADE_COUNT] {
    let mut s = [0.0; CASCADE_COUNT];
    for i in 0..CASCADE_COUNT {
        let p = (i + 1) as f32 / CASCADE_COUNT as f32;
        let log = near * (far / near).powf(p);
        let uni = near + (far - near) * p;
        s[i] = lambda * log + (1.0 - lambda) * uni; // lambda ~0.75
    }
    s
}
