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

use std::{collections::HashSet, sync::Arc};

use anyhow::Result;
use ash::vk;
use egui::{ClippedPrimitive, Context, TextureId, Ui, ViewportId};
use egui_ash_renderer::{DynamicRendering, Options, RenderMode, Renderer as EGUIRenderer, allocator::GpuAllocator};
use egui_winit::State;
use parking_lot::Mutex;
use winit::{event::WindowEvent, window::Window};

use nekoengine::{
    gpu::{context::RenderingContext, sync::FRAME_OVERLAP}, renderer::Renderer, resources::Resources,
};

pub struct EguiRenderer {
    pending: Option<Vec<ClippedPrimitive>>,
    pixels_per_point: f32,
    upload_pool: vk::CommandPool,
    queue: vk::Queue,
    textures_to_free: HashSet<TextureId>,
    pub egui_ctx: Context,
    pub egui_winit: State,
    pub renderer: EGUIRenderer<GpuAllocator>,
    pub window: Arc<Window>,
    pub context: Arc<RenderingContext>,
}

impl EguiRenderer {
    pub fn new(
        window: Arc<Window>,
        context: Arc<RenderingContext>,
        resources: Arc<Mutex<Resources>>,
        format: vk::Format,
    ) -> Result<Self> {
        let egui_ctx = Context::default();
        let egui_winit = State::new(
            egui_ctx.clone(),
            ViewportId::ROOT,
            window.as_ref(),
            None,
            None,
            None,
        );

        let renderer = {
            let allocator = gpu_allocator::vulkan::Allocator::new(
                &gpu_allocator::vulkan::AllocatorCreateDesc {
                    instance: context.instance.clone(),
                    device: context.device.clone(),
                    physical_device: context.physical_device.handle,
                    debug_settings: Default::default(),
                    buffer_device_address: false,
                    allocation_sizes: Default::default(),
                },
            )?;

            let render_mode = RenderMode::DynamicRendering(DynamicRendering {
                color_attachment_format: format,
                depth_attachment_format: None,
                stencil_attachment_format: None,
            });
            EGUIRenderer::with_allocator(
                GpuAllocator::new(std::sync::Arc::new(std::sync::Mutex::new(allocator))),
                context.device.clone(),
                render_mode,
                Options {
                    in_flight_frames: FRAME_OVERLAP,
                    srgb_framebuffer: true,
                    ..Default::default()
                },
            )?
        };

        let upload_pool;
        {
            let res = resources.lock();
            upload_pool = res.uploader.command_pool;
        }

        Ok(Self {
            upload_pool,
            queue: context.queues[context.queue_families.graphics as usize],
            pending: None,
            pixels_per_point: 0.0,
            textures_to_free: HashSet::new(),
            egui_ctx,
            egui_winit,
            renderer,
            window,
            context,
        })
    }

    pub fn run(&mut self, f: impl FnMut(&mut Ui)) {
        let raw = self.egui_winit.take_egui_input(&self.window);
        let egui::FullOutput {
            platform_output,
            mut textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = self.egui_ctx.run_ui(raw, f);
        self.egui_winit
            .handle_platform_output(&self.window, platform_output);

        for id in self.textures_to_free.drain() {
            let _ = self.renderer.free_texture(id);
        }

        for (id, deltas) in textures_delta.set.drain() {
            for d in deltas {
                self.renderer
                    .set_texture(self.queue, self.upload_pool, id, &d)
                    .unwrap();
            }
        }

        for id in textures_delta.free.drain() {
            self.textures_to_free.insert(id);
        }

        self.pixels_per_point = pixels_per_point;
        self.pending = Some(self.egui_ctx.tessellate(shapes, pixels_per_point));
    }

    pub fn draw(&mut self, cmd: vk::CommandBuffer, extent: vk::Extent2D) -> Result<()> {
        if let Some(prims) = self.pending.take() {
            self.renderer
                .cmd_draw(cmd, extent, self.pixels_per_point, &prims)?;
        }
        Ok(())
    }

    pub fn on_window_event(&mut self, event: &WindowEvent) -> bool {
        let response = self.egui_winit.on_window_event(&self.window, event);
        if response.repaint {
            self.window.request_redraw();
        }
        response.consumed
    }

    pub fn wants_keyboard(&self) -> bool {
        self.egui_ctx.egui_wants_keyboard_input()
    }

    pub fn wants_pointer(&self) -> bool {
        self.egui_ctx.egui_wants_pointer_input()
    }
}
