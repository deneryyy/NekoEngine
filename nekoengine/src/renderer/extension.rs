use std::sync::Arc;

use anyhow::Result;
use ash::vk;
use bevy_ecs::world::World;
use parking_lot::Mutex;
use winit::{event::{DeviceEvent, WindowEvent}, window::Window};

use crate::{gpu::context::RenderingContext, renderer::{Renderer, render_graph::{GraphResources, RenderGraph}}, resources::Resources};

pub struct RenderInit<'a> {
    pub context: &'a Arc<RenderingContext>,
    pub window: &'a Arc<Window>,
    pub resources: &'a Arc<Mutex<Resources>>,
    pub swapchain_format: vk::Format,
    pub resolve_format: vk::Format,
}

pub trait RenderExtension: 'static {
    fn prepare(&mut self, _world: &mut World, _renderer: &mut Renderer) {}

    fn build_passes<'a>(&'a mut self, graph: &mut RenderGraph<'a>, res: &'a GraphResources);

    fn on_window_event(&mut self, _window: &Window, _ev: &WindowEvent) -> bool { false }

    fn on_device_event(&mut self, _window: &Window, _ev: &DeviceEvent) -> bool { false }
}

pub type ExtensionFactory =
    Box<dyn FnOnce(&RenderInit) -> Result<Box<dyn RenderExtension>>>;