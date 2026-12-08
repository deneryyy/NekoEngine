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
use bevy_ecs::{
    error::Result as ECSResult,
    system::{Commands, Res},
    world::World,
};
use egui::{Color32, Ui, load::SizedTexture};
use egui_ash_renderer::{
    allocator::GpuAllocator,
    vulkan::{create_vulkan_descriptor_set, create_vulkan_descriptor_set_layout},
};
use egui_tiles::{Tiles, Tree};
use nekoengine::{
    App, Assets, Plugin, add_pass,
    gpu::{
        context::RenderingContext,
        descriptor::{
            DescriptorAllocator, DescriptorLayoutBuilder, DescriptorWriter, PoolSizeRatio,
        },
    },
    renderer::{
        ExtractedFrame, GlobalTransform, ModelInstance, Renderer, ToonParams, Transform,
        Visibility,
        camera::{Camera, CameraController},
        extension::{RenderExtension, RenderInit},
        lighting::{DirectionalLight, SpotLight},
        post_processing::PostProcessParams,
        render_graph::{GraphResources, ImageAccess, RenderGraph},
        shadow_renderer::Shadow,
    },
    resources::{
        animation::Animator,
        data::{AlphaMode, MaterialData, TextureData},
        gltf,
    },
};
use winit::{
    event::{DeviceEvent, WindowEvent},
    window::Window,
};

use crate::editor::egui_renderer::EguiRenderer;

mod egui_renderer;

pub struct EditorPlugin;

impl Plugin for EditorPlugin {
    fn build(&self, app: &mut App) {
        app.add_render_extension(|init| EditorUI::new(init));
        app.add_startup(spawn_world);
    }
}

pub fn spawn_world(mut commands: Commands, assets: Res<Assets>) -> ECSResult<()> {
    let resources = assets.assets.clone();
    let annie_data = gltf::load_model_glb(
        "annie",
        include_bytes!(concat!(env!("OUT_DIR"), "/res/models/annie.glb")),
    )?;
    let chito_data = gltf::load_model_glb(
        "chito",
        include_bytes!(concat!(env!("OUT_DIR"), "/res/models/chito.glb")),
    )?;
    let plane_data = gltf::load_model_glb(
        "plane",
        include_bytes!(concat!(env!("OUT_DIR"), "/res/models/plane.glb")),
    )?;
    let subway_data = gltf::load_model_glb(
        "subway",
        include_bytes!(concat!(env!("OUT_DIR"), "/res/models/subway.glb")),
    )?;
    let annie_model_handle;
    let chito_model_handle;
    let plane_model_handle;
    let subway_model_handle;
    {
        let mut res = resources.lock();
        let missing_texture = res.upload_texture(TextureData::decode(
            include_bytes!(concat!(env!("OUT_DIR"), "/res/textures/missing.png")),
            true,
        )?)?;
        let missing_material = res.upload_material(
            MaterialData {
                name: "missing".to_string(),
                base_color_image: Some(0),
                base_color_factor: [1.0; 4],
                alpha_mode: AlphaMode::Opaque,
            },
            &[missing_texture],
            missing_texture,
        )?;
        annie_model_handle = res.upload_model(annie_data, missing_texture, missing_material)?;
        chito_model_handle = res.upload_model(chito_data, missing_texture, missing_material)?;
        plane_model_handle = res.upload_model(plane_data, missing_texture, missing_material)?;
        subway_model_handle = res.upload_model(subway_data, missing_texture, missing_material)?;

        let annie_model = res.models.get(annie_model_handle).unwrap();
        let mut e_annie = commands.spawn((
            Visibility(true),
            ModelInstance(annie_model_handle),
            GlobalTransform(glam::Mat4::from_scale(glam::Vec3::new(5.0, 5.0, 5.0))),
        ));
        if !annie_model.clips.is_empty() {
            e_annie.insert(Animator::new(&annie_model.skeleton));
        }
        let chito_model = res.models.get(chito_model_handle).unwrap();
        let mut e_chito = commands.spawn((
            Visibility(true),
            ModelInstance(chito_model_handle),
            GlobalTransform(
                glam::Mat4::from_translation(glam::Vec3::new(15.0, 0.0, 0.0))
                    * glam::Mat4::from_scale(glam::Vec3::new(5.0, 5.0, 5.0)),
            ),
        ));
        if !chito_model.clips.is_empty() {
            e_chito.insert(Animator::new(&chito_model.skeleton));
        }
        commands.spawn((
            Visibility(true),
            ModelInstance(plane_model_handle),
            GlobalTransform(glam::Mat4::IDENTITY),
        ));
        commands.spawn((
            Visibility(true),
            ModelInstance(subway_model_handle),
            GlobalTransform(glam::Mat4::from_translation(glam::Vec3::new(
                60.0, 0.0, 60.0,
            ))),
        ));
    }

    /*
    for x in -10..10 {
        for z in -10..10 {
            commands.spawn((
                PointLight {
                    color: Vec3::new(1.0, 1.0, 1.0),
                    intensity: 1.0,
                    range: 3.0,
                },
                GlobalTransform(glam::Mat4::from_translation(glam::Vec3::new(
                    (x * 5) as f32,
                    1.0,
                    (z * 5) as f32,
                ))),
            ));
        }
    }
    */

    commands.spawn((
        DirectionalLight {
            color: glam::Vec3::new(1.0, 1.0, 1.0),
            intensity: 0.4,
        },
        GlobalTransform(glam::Mat4::from_euler(
            glam::EulerRot::YXZ,
            30_f32.to_radians(),
            -50_f32.to_radians(),
            0.0,
        )),
    ));

    commands.spawn((
        Camera {
            fov_y: 45.0,
            near: 0.1,
            far: 1000.0,
        },
        CameraController {
            yaw: 225.0,
            pitch: -37.0,
            roll: 0.0,
        },
        Transform {
            translation: glam::Vec3::new(2.0, 2.0, 2.0),
            rotation: glam::Quat::IDENTITY,
            scale: glam::Vec3::new(1.0, 1.0, 1.0),
        },
        SpotLight {
            color: glam::Vec3::new(1.0, 1.0, 1.0),
            intensity: 0.8,
            inner_angle: 5.0_f32.to_radians(),
            outer_angle: 20.0_f32.to_radians(),
            range: 50.0,
        },
        Shadow,
        GlobalTransform(glam::Mat4::IDENTITY),
    ));
    Ok(())
}

enum Pane {
    Settings,
    Viewport,
}

fn tree_ui<'a>(
    ui: &mut egui::Ui,
    tree: &mut egui_tiles::Tree<Pane>,
    settings: &mut Settings,
    viewport: &mut Viewport,
    renderer: &mut Renderer,
) {
    let mut behavior = EditorBehavior {
        renderer,
        settings,
        viewport,
        tab_color: Color32::from_rgb(30, 30, 30),
    };
    tree.ui(&mut behavior, ui);
}

struct Settings {
    post_process_params: PostProcessParams,
    toon_params: ToonParams,
}

impl Settings {
    fn section(ui: &mut egui::Ui, title: &str, body: impl FnOnce(&mut egui::Ui)) {
        egui::CollapsingHeader::new(egui::RichText::new(title).strong())
            .default_open(true)
            .show(ui, |ui| {
                egui::Grid::new(title) // unique id per section
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .striped(true)
                    .show(ui, body);
            });
        ui.add_space(4.0);
    }

    fn drag(
        ui: &mut egui::Ui,
        label: &str,
        v: &mut f32,
        range: std::ops::RangeInclusive<f32>,
        speed: f32,
    ) {
        ui.label(label);
        ui.add(egui::DragValue::new(v).range(range).speed(speed));
        ui.end_row();
    }

    fn slider(ui: &mut egui::Ui, label: &str, v: &mut f32, range: std::ops::RangeInclusive<f32>) {
        ui.label(label);
        ui.add(egui::Slider::new(v, range));
        ui.end_row();
    }

    fn color3(ui: &mut egui::Ui, label: &str, v: &mut glam::Vec4) {
        ui.label(label);
        let mut rgb = [v.x, v.y, v.z];
        if ui.color_edit_button_rgb(&mut rgb).changed() {
            v.x = rgb[0];
            v.y = rgb[1];
            v.z = rgb[2];
        }
        ui.end_row();
    }

    fn ui(&mut self, ui: &mut egui::Ui) {
        let p = &mut self.post_process_params;
        Self::section(ui, "Tonemapping", |ui| {
            ui.label("Mode");
            egui::ComboBox::from_id_salt("tonemap_mode")
                .selected_text(match p.mode {
                    0 => "PBR Neutral",
                    1 => "AgX",
                    _ => "Other",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut p.mode, 0, "PBR Neutral");
                    ui.selectable_value(&mut p.mode, 1, "AgX");
                });
            ui.end_row();
            Self::drag(ui, "Exposure", &mut p.exposure, 0.0..=10.0, 0.01);
            Self::drag(ui, "AgX power", &mut p.agx_power, 0.1..=3.0, 0.01);
            Self::drag(ui, "AgX saturation", &mut p.agx_sat, 0.0..=3.0, 0.01);
        });

        Self::section(ui, "Modulation", |ui| {
            Self::drag(ui, "Depth", &mut p.mod_depth, 0.0..=10.0, 0.01);
            Self::slider(ui, "Mix", &mut p.mix_mod, 0.0..=1.0);
        });

        let t = &mut self.toon_params;
        Self::section(ui, "Toon shading", |ui| {
            Self::color3(ui, "Shadow tint", &mut t.shadow_tint);
            Self::slider(ui, "Light intensity", &mut t.shadow_tint.w, 0.0..=1.0);
            Self::slider(ui, "Step threshold", &mut t.step_threshold, 0.0..=1.0);
            Self::slider(ui, "Step softness", &mut t.step_softness, 0.0..=0.5);
        });

        Self::section(ui, "Rim light", |ui| {
            Self::slider(ui, "Power", &mut t.rim_power, 0.1..=10.0);
            Self::slider(ui, "Strength", &mut t.rim_strength, 0.0..=2.0);
            Self::slider(ui, "Edge min", &mut t.rim_edge_0, 0.0..=1.0);
            Self::slider(ui, "Edge max", &mut t.rim_edge_1, 0.0..=1.0);
        });

        Self::section(ui, "Specular", |ui| {
            Self::slider(ui, "Threshold", &mut t.spec_threshold, 0.0..=1.0);
            Self::drag(ui, "Shininess", &mut t.shininess, 1.0..=256.0, 0.5);
            Self::slider(ui, "Strength", &mut t.spec_strength, 0.0..=2.0);
        });

        ui.separator();
        if ui.button("Reset to defaults").clicked() {
            *t = ToonParams::default();
            *p = PostProcessParams::default();
        }
    }
}

struct Viewport {
    texture: ViewportTexture,
}

struct EditorBehavior<'a> {
    renderer: &'a mut Renderer,
    settings: &'a mut Settings,
    viewport: &'a mut Viewport,
    tab_color: Color32,
}

impl<'a> egui_tiles::Behavior<Pane> for EditorBehavior<'a> {
    fn tab_title_for_pane(&mut self, pane: &Pane) -> egui::WidgetText {
        match pane {
            Pane::Settings => "Settings".into(),
            Pane::Viewport => "Viewport".into(),
        }
    }

    fn pane_ui(
        &mut self,
        ui: &mut Ui,
        _tile_id: egui_tiles::TileId,
        pane: &mut Pane,
    ) -> egui_tiles::UiResponse {
        match pane {
            Pane::Settings => {
                egui::Frame::new().inner_margin(8.0).show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false; 2])
                        .show(ui, |ui| {
                            self.settings.ui(ui);
                        });
                });
            }
            Pane::Viewport => {
                let ctx = ui.ctx();
                let ppp = ctx.pixels_per_point();
                let avail = ui.available_size();
                let px = vk::Extent2D {
                    width: (avail.x * ppp).max(1.0) as u32,
                    height: (avail.y * ppp).max(1.0) as u32,
                };
                self.renderer.set_scene_extent(px);
                let resp = ui.add(
                    egui::Image::new(SizedTexture::new(self.viewport.texture.id, avail))
                        .sense(egui::Sense::click_and_drag()),
                );
            }
        }

        Default::default()
    }

    fn simplification_options(&self) -> egui_tiles::SimplificationOptions {
        egui_tiles::SimplificationOptions {
            all_panes_must_have_tabs: true,
            ..Default::default()
        }
    }

    fn tab_bg_color(
        &self,
        visuals: &egui::Visuals,
        _tiles: &Tiles<Pane>,
        _tile_id: egui_tiles::TileId,
        state: &egui_tiles::TabState,
    ) -> Color32 {
        self.tab_color
    }

    fn tab_bar_color(&self, visuals: &egui::Visuals) -> egui::Color32 {
        self.tab_color
    }
}

struct ViewportTexture {
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    set: vk::DescriptorSet,
    pub id: egui::TextureId,
    generation: u32,
}

impl ViewportTexture {
    fn new(
        device: &ash::Device,
        egui: &mut egui_ash_renderer::Renderer<GpuAllocator>,
    ) -> Result<Self> {
        unsafe {
            let layout = DescriptorLayoutBuilder::new()
                .binding(
                    0,
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    1,
                    vk::ShaderStageFlags::FRAGMENT,
                    vk::DescriptorBindingFlags::empty(),
                )
                .build(device, false)?;

            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(4)];
            let pool = device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(4)
                    .pool_sizes(&sizes),
                None,
            )?;

            let set = device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[layout]),
            )?[0];

            let sampler = device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )?;

            let id = egui.add_user_texture(set);
            Ok(Self {
                layout,
                pool,
                sampler,
                set,
                id,
                generation: u32::MAX,
            })
        }
    }

    fn sync(&mut self, device: &ash::Device, view: vk::ImageView, generation: u32) {
        if self.generation == generation {
            return;
        }
        DescriptorWriter::new()
            .image(
                0,
                0,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                view,
                self.sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
            .update(device, self.set);
        self.generation = generation;
    }

    fn destroy(
        &mut self,
        device: &ash::Device,
        egui: &mut egui_ash_renderer::Renderer<GpuAllocator>,
    ) {
        egui.remove_user_texture(self.id);
        unsafe {
            device.destroy_sampler(self.sampler, None);
            device.destroy_descriptor_pool(self.pool, None); // frees the set
            device.destroy_descriptor_set_layout(self.layout, None);
        }
    }
}

pub struct EditorUI {
    context: Arc<RenderingContext>,
    renderer: EguiRenderer,
    tree: Tree<Pane>,
    settings: Settings,
    viewport: Viewport,
}

impl EditorUI {
    pub fn new(init: &RenderInit) -> Result<Self> {
        let mut tiles = Tiles::default();
        let settings_id = tiles.insert_pane(Pane::Settings);
        let tab1_id = tiles.insert_pane(Pane::Viewport);
        let tabs_id = tiles.insert_tab_tile(vec![tab1_id]);

        let root_id = tiles.insert_horizontal_tile(vec![settings_id, tabs_id]);

        let tree = Tree::new("my_tile_tree", root_id, tiles);
        let mut renderer = EguiRenderer::new(
            init.window.clone(),
            init.context.clone(),
            init.resources.clone(),
            init.swapchain_format,
        )?;
        let texture = ViewportTexture::new(&init.context.device, &mut renderer.renderer)?;
        let viewport = Viewport { texture };

        Ok(Self {
            context: init.context.clone(),
            renderer,
            tree,
            settings: Settings {
                post_process_params: PostProcessParams::default(),
                toon_params: ToonParams::default(),
            },
            viewport,
        })
    }
}

impl RenderExtension for EditorUI {
    fn prepare(&mut self, world: &mut World, renderer: &mut Renderer) {
        let render_frame = &mut world.resource_mut::<ExtractedFrame>().0;
        self.renderer.run(|ui| {
            tree_ui(
                ui,
                &mut self.tree,
                &mut self.settings,
                &mut self.viewport,
                renderer,
            );
            /*
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Quit").clicked() {
                        ui.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });
            });
            */
        });
        render_frame.toon_ubo = self.settings.toon_params;
        render_frame.post_process_ubo = self.settings.post_process_params;
    }

    fn build_passes<'a>(&'a mut self, graph: &mut RenderGraph<'a>, res: &'a GraphResources) {
        self.viewport.texture.sync(
            &self.context.device,
            res.scene_color_view,
            res.scene_generation,
        );

        add_pass!(
            graph,
            "egui",
            |b| {
                b.use_image(res.scene_color, ImageAccess::FragmentSampled);
                b.color_attachment(
                    res.backbuffer,
                    vk::AttachmentLoadOp::CLEAR,
                    [0.0, 0.0, 0.0, 1.0],
                );
            },
            |ctx| {
                self.renderer
                    .draw(ctx.cmd, res.swapchain_extent)
                    .expect("Couldn't draw egui!");
            }
        );
    }

    fn on_window_event(&mut self, w: &Window, ev: &WindowEvent) -> bool {
        self.renderer.on_window_event(ev)
    }

    fn on_device_event(&mut self, _window: &Window, _ev: &DeviceEvent) -> bool {
        false
    }
}

impl Drop for EditorUI {
    fn drop(&mut self) {
        self.viewport
            .texture
            .destroy(&self.context.device, &mut self.renderer.renderer);
    }
}
