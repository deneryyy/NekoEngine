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

use std::{sync::Arc, time::Instant};

use anyhow::{Ok, Result};
use bevy_ecs::{
    resource::Resource,
    schedule::{IntoScheduleConfigs, Schedule, SystemSet},
    system::ScheduleSystem,
    world::World,
};
use parking_lot::Mutex;
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{DeviceEvent, DeviceId, ElementState, KeyEvent, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use crate::{
    gpu::context::RenderingContext,
    input::InputManager,
    renderer::{
        ExtractedFrame, RenderFrame, Renderer,
        camera::RenderCamera,
        extension::{ExtensionFactory, RenderExtension, RenderInit},
        shadow_renderer::ShadowSettings,
    },
    resources::Resources,
};

pub mod gpu;
pub mod input;
pub mod renderer;
pub mod resources;

pub struct App {
    pub(crate) world: World,
    startup: Schedule,
    update: Schedule,
    pub(crate) ext_factories: Vec<ExtensionFactory>,
    pub(crate) extensions: Vec<Box<dyn RenderExtension>>,
}

impl App {
    pub fn new() -> Self {
        Self {
            world: World::new(),
            startup: Schedule::default(),
            update: Schedule::default(),
            ext_factories: Vec::new(),
            extensions: Vec::new(),
        }
    }

    pub fn add_startup<M>(&mut self, s: impl IntoScheduleConfigs<ScheduleSystem, M>) -> &mut Self {
        self.startup.add_systems(s);
        self
    }

    pub fn add_systems<M>(&mut self, s: impl IntoScheduleConfigs<ScheduleSystem, M>) -> &mut Self {
        self.update.add_systems(s);
        self
    }

    pub fn add_render_extension<E, F>(&mut self, f: F) -> &mut Self
    where
        E: RenderExtension,
        F: FnOnce(&RenderInit) -> Result<E> + 'static,
    {
        self.ext_factories.push(Box::new(move |i| {
            Ok(Box::new(f(i)?) as Box<dyn RenderExtension>)
        }));
        self
    }

    pub fn insert_resource<R: Resource>(&mut self, r: R) -> &mut Self {
        self.world.insert_resource(r);
        self
    }

    pub(crate) fn run_startup(&mut self) {
        self.startup.run(&mut self.world);
    }

    pub(crate) fn tick(&mut self) {
        self.update.run(&mut self.world);
    }
}
pub trait Plugin {
    fn build(&self, engine: &mut App);
}

pub struct EngineBuilder {
    window_config: WindowConfig,
    plugins: Vec<Box<dyn Plugin>>,
}

impl EngineBuilder {
    pub fn new() -> Self {
        Self {
            window_config: WindowConfig {
                title: "Nekoengine Game".to_string(),
                size: (1920, 1080),
                grab_cursor: false,
            },
            plugins: Vec::new(),
        }
    }
    pub fn window(mut self, cfg: WindowConfig) -> Self {
        self.window_config = cfg;
        self
    }

    pub fn add_plugin(mut self, p: impl Plugin + 'static) -> Self {
        self.plugins.push(Box::new(p));
        self
    }

    pub fn run(self) -> anyhow::Result<()> {
        let event_loop = EventLoop::new()?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let mut runner = Runner {
            builder: Some(self),
            engine: None,
            error: None,
        };
        event_loop.run_app(&mut runner)?;
        runner.error.map_or(Ok(()), Err)
    }

    pub fn run_event_loop(self, event_loop: EventLoop<()>) -> anyhow::Result<()> {
        event_loop.set_control_flow(ControlFlow::Poll);
        let mut runner = Runner {
            builder: Some(self),
            engine: None,
            error: None,
        };
        event_loop.run_app(&mut runner)?;
        runner.error.map_or(Ok(()), Err)
    }
}

pub struct WindowConfig {
    pub title: String,
    pub size: (u32, u32),
    pub grab_cursor: bool,
}

struct Runner {
    builder: Option<EngineBuilder>,
    engine: Option<Engine>,
    error: Option<anyhow::Error>,
}

impl ApplicationHandler for Runner {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        let Some(b) = self.builder.take() else { return };
        match Engine::new(el, &b.window_config, &b.plugins) {
            std::result::Result::Ok(e) => {
                self.engine = Some(e);
            }
            Err(err) => {
                self.error = Some(err);
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, ev: WindowEvent) {
        if let Some(e) = &mut self.engine {
            if let Err(err) = e.window_event(el, id, ev) {
                self.error = Some(err);
                el.exit();
            }
        }
    }

    fn device_event(&mut self, el: &ActiveEventLoop, id: DeviceId, ev: DeviceEvent) {
        if let Some(e) = &mut self.engine {
            if let Err(err) = e.device_event(el, id, ev) {
                self.error = Some(err);
                el.exit();
            }
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(e) = &self.engine {
            e.request_redraw();
        }
    }
}

#[derive(SystemSet, Hash, Eq, PartialEq, Clone, Debug)]
pub enum EngineSet {
    Game,
    Animate,
    Extract,
}

pub struct Engine {
    hide_cursor: bool,
    last_frame: Instant,
    input_manager: Arc<InputManager>,
    renderer: Arc<Mutex<Renderer>>,
    resources: Arc<Mutex<Resources>>,
    window: Arc<Window>,
    context: Arc<RenderingContext>,
    tracy_client: tracy_client::Client,
    app: App,
}

impl Engine {
    pub fn builder() -> EngineBuilder {
        EngineBuilder::new()
    }

    pub fn new(
        event_loop: &ActiveEventLoop,
        window_config: &WindowConfig,
        plugins: &[Box<dyn Plugin>],
    ) -> Result<Self> {
        let input_manager = Arc::new(InputManager::new());
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title(window_config.title.clone())
                    .with_inner_size(LogicalSize::new(window_config.size.0, window_config.size.1)),
            )?,
        );
        #[cfg(not(target_os = "android"))]
        {
            if window_config.grab_cursor {
                window.set_cursor_visible(false);
                if let Err(e) = window.set_cursor_grab(winit::window::CursorGrabMode::Locked) {
                    tracing::warn!("Locked cursor grab failed: {e}, trying Confined");
                    window.set_cursor_grab(winit::window::CursorGrabMode::Confined)?;
                }
            }
        }
        let context = Arc::new(RenderingContext::new(window.clone())?);
        let resources = Arc::new(Mutex::new(Resources::new(context.clone())?));
        {
            let mut res = resources.lock();
            res.upload_defaults()?;
        }

        let mut app = App::new();

        let mut render_frame = RenderFrame::default();
        render_frame.camera = RenderCamera::new(
            glam::Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            glam::Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            0.0,
            0.0,
            0.0,
            window_config.size.0 as f32 / window_config.size.1 as f32,
        );
        app.insert_resource(Time { dt: 0.0 })
            .insert_resource(Assets {
                assets: resources.clone(),
            })
            .insert_resource(Input {
                input: input_manager.clone(),
            })
            .insert_resource(WindowSize {
                width: window_config.size.0,
                height: window_config.size.1,
            })
            .insert_resource(ShadowSettings {
                shadow_far: 200.0,
                caster_range: 60.0,
                cascade_depth_bias: 1.5,
                cascade_normal_bias: 1.0,
                spot_depth_bias: 3.0,
                spot_normal_bias: 5.0,
            })
            .insert_resource(ExtractedFrame(render_frame));
        app.update
            .configure_sets((EngineSet::Game, EngineSet::Animate, EngineSet::Extract).chain());
        app.update
            .add_systems(Renderer::advance_animators.in_set(EngineSet::Animate));
        app.update.add_systems(
            (
                Renderer::extract_camera,
                Renderer::extract_lights,
                Renderer::extract_dir_shadows,
                Renderer::extract_instances,
            )
                .in_set(EngineSet::Extract),
        );
        for p in plugins {
            p.build(&mut app);
        }

        app.run_startup();
        resources.lock().flush()?;

        let renderer = Arc::new(Mutex::new(Renderer::new(
            context.clone(),
            window.clone(),
            resources.clone(),
        )?));
        app.insert_resource(RendererState {
            renderer: renderer.clone(),
        });
        let init = {
            let r_ = &renderer.lock();
            RenderInit {
                context: &context,
                window: &window,
                resources: &resources,
                swapchain_format: r_.swapchain.format,
                resolve_format: r_.targets.resolve.image_format,
            }
        };
        for f in std::mem::take(&mut app.ext_factories) {
            app.extensions.push(f(&init)?);
        }

        let tracy_client = tracy_client::Client::start();

        Ok(Self {
            hide_cursor: true,
            last_frame: Instant::now(),
            input_manager,
            renderer,
            resources,
            window,
            context,
            tracy_client,
            app,
        })
    }

    pub fn device_event(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        device_id: winit::event::DeviceId,
        event: winit::event::DeviceEvent,
    ) -> Result<()> {
        let consumed = self
            .app
            .extensions
            .iter_mut()
            .fold(false, |c, e| e.on_device_event(&self.window, &event) | c);
        if consumed {
            return Ok(());
        }
        match event {
            DeviceEvent::MouseMotion { delta } => {
                let mut look = self.input_manager.mouse_look_delta.write();
                look.0 += delta.0 as f32;
                look.1 += delta.1 as f32;
            }
            _ => {}
        }
        Ok(())
    }

    pub fn window_event(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        window_id: winit::window::WindowId,
        event: winit::event::WindowEvent,
    ) -> Result<()> {
        let consumed = self
            .app
            .extensions
            .iter_mut()
            .fold(false, |c, e| e.on_window_event(&self.window, &event) | c);
        if consumed {
            return Ok(());
        }
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                let mut res = self.app.world.resource_mut::<WindowSize>();
                res.width = size.width;
                res.height = size.height;

                let renderer = &mut self.renderer.lock();
                renderer.resize().unwrap();
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                let renderer = &mut self.renderer.lock();
                renderer.resize().unwrap();
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let delta_time = now.duration_since(self.last_frame).as_secs_f32();
                self.last_frame = now;
                self.app.world.resource_mut::<Time>().dt = delta_time;
                {
                    let _s = tracy_client::span!("App tick");
                    self.app.tick();
                }
                let _s = tracy_client::span!("Render");
                let renderer = &mut *self.renderer.lock();

                let App {
                    world, extensions, ..
                } = &mut self.app;

                for e in extensions.iter_mut() {
                    e.prepare(world, renderer);
                }

                let mut exts: Vec<&mut dyn RenderExtension> =
                    extensions.iter_mut().map(|e| &mut **e).collect();
                renderer
                    .render(&world.resource::<ExtractedFrame>().0, &mut exts)
                    .unwrap();
            }
            WindowEvent::KeyboardInput {
                device_id,
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: key_state,
                        ..
                    },
                is_synthetic,
            } => match key_state {
                ElementState::Pressed => {
                    self.input_manager.pressed_keys.write().insert(code);
                }
                ElementState::Released => {
                    self.input_manager.pressed_keys.write().remove(&code);
                }
            },
            WindowEvent::Touch(touch) => {
                let width = self.window.inner_size().width as f64;
                self.input_manager
                    .touch_controls
                    .write()
                    .handle(&touch, width);
            }
            _ => {}
        }
        Ok(())
    }

    pub fn request_redraw(&self) {
        self.window.request_redraw();
    }
}

#[derive(Resource)]
pub struct Input {
    pub input: Arc<InputManager>,
}

#[derive(Resource)]
pub struct Assets {
    pub assets: Arc<Mutex<Resources>>,
}

#[derive(Resource)]
pub struct RendererState {
    pub renderer: Arc<Mutex<Renderer>>,
}

#[derive(Resource)]
pub struct Time {
    pub dt: f32,
}

#[derive(Resource)]
pub struct WindowSize {
    pub width: u32,
    pub height: u32,
}
