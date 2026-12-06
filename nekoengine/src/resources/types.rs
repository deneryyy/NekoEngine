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

use crate::{gpu::context::AllocatedImage, resources::{data::{AlphaMode, Clip, Skeleton, SkinData}, geometry_pool::PoolAlloc, pool::Handle}};

pub struct Texture {
    pub image: AllocatedImage,
    pub bindless_index: u32,
}

pub struct Material {
    pub name: String,
    pub base_color: Handle<Texture>,
    pub base_color_factor: [f32; 4],
    pub alpha_mode: AlphaMode,
}

pub struct Mesh {
    pub vertex_alloc: PoolAlloc,
    pub index_alloc: PoolAlloc,
    pub skin_alloc: Option<(PoolAlloc, usize)>,
    pub material: Handle<Material>,
    pub transform: glam::Mat4,
    pub node: usize,
}

/// A model owns everything it created, so unload_model needs no bookkeeping elsewhere.
pub struct Model {
    pub name: String,
    pub meshes: Vec<Handle<Mesh>>,
    pub materials: Vec<Handle<Material>>,
    pub textures: Vec<Handle<Texture>>, // only textures created for this model, not defaults
    pub skeleton: Skeleton,
    pub skins: Vec<SkinData>,
    pub clips: Vec<Clip>,
}
