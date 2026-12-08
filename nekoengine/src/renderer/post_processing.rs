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

use anyhow::Result;
use ash::vk;

use crate::{
    gpu::{
        context::RenderingContext,
        descriptor::{
            DescriptorAllocator, DescriptorLayoutBuilder, DescriptorWriter, PoolSizeRatio,
        },
    },
    renderer::{Frame, SceneTargets},
    resources,
};

pub struct PostProcessing {
    descriptor_allocator: DescriptorAllocator,
    post_process_set: vk::DescriptorSet,
    post_process_push_descriptor_set_layout: vk::DescriptorSetLayout,
    post_process_set_layout: vk::DescriptorSetLayout,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    context: Arc<RenderingContext>,
}

#[repr(C)]
struct ShaderConstants {
    samples: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PostProcessParams {
    pub exposure: f32,
    pub agx_power: f32,
    pub agx_sat: f32,
    pub mode: u32, // 0 = Khronos Neutral, 1 = AgX
    pub float_precision_error_n: f32,
    pub mod_depth: f32,
    pub mix_mod: f32,
}

impl Default for PostProcessParams {
    fn default() -> Self {
        Self {
            exposure: 1.0,
            agx_power: 1.35,
            agx_sat: 1.4,
            mode: 1,
            float_precision_error_n: 1.78e9,
            mod_depth: 1.0,
            mix_mod: 1.0,
        }
    }
}

impl PostProcessing {
    pub fn new(context: Arc<RenderingContext>, targets: &SceneTargets) -> Result<Self> {
        let ratios = Vec::from([
            PoolSizeRatio {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                per_set: 1.0,
            },
            PoolSizeRatio {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                per_set: 1.0,
            },
        ]);
        let mut descriptor_allocator =
            DescriptorAllocator::new(ratios, 1, vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
        let post_process_layout_builder = DescriptorLayoutBuilder::new()
            .binding(
                0,
                vk::DescriptorType::SAMPLED_IMAGE,
                1,
                vk::ShaderStageFlags::COMPUTE,
                vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            )
            .binding(
                1,
                vk::DescriptorType::STORAGE_IMAGE,
                1,
                vk::ShaderStageFlags::COMPUTE,
                vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            );

        let post_process_push_descriptor_layout_builder = DescriptorLayoutBuilder::new().binding(
            0,
            vk::DescriptorType::UNIFORM_BUFFER,
            1,
            vk::ShaderStageFlags::COMPUTE,
            vk::DescriptorBindingFlags::empty(),
        );
        let post_process_set_layout = post_process_layout_builder.build(&context.device, false)?;
        let post_process_push_descriptor_set_layout =
            post_process_push_descriptor_layout_builder.build(&context.device, true)?;
        let post_process_set =
            descriptor_allocator.allocate(&context.device, post_process_set_layout, None)?;

        DescriptorWriter::new()
            .image(
                0,
                0,
                vk::DescriptorType::SAMPLED_IMAGE,
                targets.msaa_color.image_view,
                vk::Sampler::null(),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .image(
                1,
                0,
                vk::DescriptorType::STORAGE_IMAGE,
                targets.resolve.image_view,
                vk::Sampler::null(),
                vk::ImageLayout::GENERAL,
            )
            .update(&context.device, post_process_set);

        let post_process_shader = resources::load_shader_module(
            include_bytes!(concat!(
                env!("OUT_DIR"),
                "/res/compiled_shaders/post_process.comp.spv"
            )),
            &context.device,
        )?;

        let mut descriptors = Vec::new();
        descriptors.push(post_process_set_layout);
        descriptors.push(post_process_push_descriptor_set_layout);
        let layout = unsafe {
            context.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&descriptors)
                    .push_constant_ranges(&[]),
                None,
            )?
        };
        let spec_data = ShaderConstants {
            samples: context.msaa_samples.1,
        };
        let map_entries = [vk::SpecializationMapEntry::default()
            .constant_id(0)
            .offset(std::mem::offset_of!(ShaderConstants, samples) as u32)
            .size(size_of::<u32>())];
        let data_bytes = unsafe {
            std::slice::from_raw_parts(
                (&spec_data as *const ShaderConstants) as *const u8,
                size_of::<ShaderConstants>(),
            )
        };
        let pipelines = unsafe {
            context
                .device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .layout(layout)
                        .stage(
                            vk::PipelineShaderStageCreateInfo::default()
                                .specialization_info(
                                    &vk::SpecializationInfo::default()
                                        .map_entries(&map_entries)
                                        .data(data_bytes),
                                )
                                .module(post_process_shader)
                                .stage(vk::ShaderStageFlags::COMPUTE)
                                .name(c"main"),
                        )],
                    None,
                )
                .map_err(|(_, e)| e)?
        };
        unsafe {
            context
                .device
                .destroy_shader_module(post_process_shader, None);
        }
        Ok(Self {
            descriptor_allocator,
            post_process_set,
            post_process_push_descriptor_set_layout,
            post_process_set_layout,
            pipeline: pipelines[0],
            layout,
            context,
        })
    }

    pub fn resize(&self, targets: &SceneTargets) {
        DescriptorWriter::new()
            .image(
                0,
                0,
                vk::DescriptorType::SAMPLED_IMAGE,
                targets.msaa_color.image_view,
                vk::Sampler::null(),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .image(
                1,
                0,
                vk::DescriptorType::STORAGE_IMAGE,
                targets.resolve.image_view,
                vk::Sampler::null(),
                vk::ImageLayout::GENERAL,
            )
            .update(&self.context.device, self.post_process_set);
    }

    pub fn record_commands(&self, frame: &Frame, extent: vk::Extent2D) {
        let _main = tracy_client::span!("post processing record commands");
        let device = &self.context.device;
        let cb = frame.command_buffer;
        unsafe {
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.post_process_set],
                &[],
            );

            let mut writer = DescriptorWriter::new();
            let writes = writer
                .buffer(
                    0,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    frame.post_process_uniform_buffer.buffer,
                    0,
                    std::mem::size_of::<PostProcessParams>() as u64,
                )
                .get_writes(vk::DescriptorSet::null());
            self.context.push_descriptor_loader.cmd_push_descriptor_set(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                1,
                &writes,
            );

            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_dispatch(cb, extent.width.div_ceil(8), extent.height.div_ceil(8), 1);
        }
    }
}

impl Drop for PostProcessing {
    fn drop(&mut self) {
        unsafe {
            self.descriptor_allocator.destroy(&self.context.device);
            self.context
                .device
                .destroy_descriptor_set_layout(self.post_process_push_descriptor_set_layout, None);
            self.context
                .device
                .destroy_descriptor_set_layout(self.post_process_set_layout, None);
            self.context
                .device
                .destroy_pipeline_layout(self.layout, None);
            self.context.device.destroy_pipeline(self.pipeline, None);
        }
    }
}
