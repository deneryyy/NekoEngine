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
use std::sync::Arc;
use tracing::info;

use crate::{
    gpu::context::{AllocatedBuffer, RenderingContext},
    resources::data::{ModelVertex, SkinVertex},
};
use offset_allocator::Allocator as OffsetAllocator;

pub const VERTEX_SIZE: u64 = std::mem::size_of::<ModelVertex>() as u64;
pub const INDEX_SIZE: u64 = std::mem::size_of::<u32>() as u64;
pub const SKIN_SIZE: u64 = std::mem::size_of::<SkinVertex>() as u64;
pub const VERTEX_PAGE_UNITS: u32 = 8 * 1024 * 1024;
pub const INDEX_PAGE_UNITS: u32 = 32 * 1024 * 1024;
pub const SKIN_PAGE_UNITS: u32 = 8 * 1024 * 1024;

pub struct BufferPage {
    unit_size: u64,
    address: Option<vk::DeviceAddress>,
    allocator: offset_allocator::Allocator,
    buffer: AllocatedBuffer,
    context: Arc<RenderingContext>,
}

impl BufferPage {
    pub fn vertex(context: Arc<RenderingContext>, unit_size: u64, capacity: u32) -> Result<Self> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::VERTEX_BUFFER;

        Self::new(context, "Vertex page", unit_size, capacity, usage, true)
    }

    pub fn index(context: Arc<RenderingContext>, unit_size: u64, capacity: u32) -> Result<Self> {
        let usage = vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        Self::new(context, "Index page", unit_size, capacity, usage, false)
    }

    pub fn skin(context: Arc<RenderingContext>, unit_size: u64, capacity: u32) -> Result<Self> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;

        Self::new(context, "Skin page", unit_size, capacity, usage, true)
    }

    fn new(
        context: Arc<RenderingContext>,
        name: &str,
        unit_size: u64,
        capacity: u32,
        usage: vk::BufferUsageFlags,
        enable_address: bool,
    ) -> Result<Self> {
        info!(
            "Allocating new geometry page {} with size {}",
            name,
            unit_size * capacity as u64
        );

        let allocator = &context.allocator;
        let buffer = context.create_buffer(
            name,
            &mut allocator.lock(),
            capacity as u64 * unit_size,
            usage,
            gpu_allocator::MemoryLocation::GpuOnly,
        )?;
        let address = unsafe {
            if enable_address {
                Some(context.device.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(buffer.buffer),
                ))
            } else {
                None
            }
        };
        Ok(Self {
            address,
            unit_size,
            allocator: OffsetAllocator::new(capacity),
            buffer,
            context,
        })
    }

    pub fn vk_buffer(&self) -> vk::Buffer {
        self.buffer.buffer
    }

    pub fn address(&self) -> Option<vk::DeviceAddress> {
        self.address
    }

    pub fn alloc_size(&self) -> u64 {
        self.buffer.allocation.size()
    }
}

impl Drop for BufferPage {
    fn drop(&mut self) {
        let allocator = &self.context.allocator;
        self.context
            .destroy_buffer(&mut allocator.lock(), &mut self.buffer);
    }
}

pub enum PoolKind {
    VERTEX,
    INDEX,
    SKIN,
}

#[derive(Clone, Copy)]
pub struct PoolAlloc {
    pub page: u32,
    pub alloc: offset_allocator::Allocation,
    pub units: u32,
}

impl PoolAlloc {
    pub fn offset_units(&self) -> u32 {
        self.alloc.offset
    }
}

pub struct TypedPool {
    unit_size: u64,
    page_units: u32,
    pages: Vec<BufferPage>,
    context: Arc<RenderingContext>,
}

impl TypedPool {
    fn new(context: Arc<RenderingContext>, unit_size: u64, page_units: u32) -> Self {
        Self {
            unit_size,
            page_units,
            pages: Vec::new(),
            context,
        }
    }

    pub fn alloc(&mut self, units: u32, kind: PoolKind) -> Result<PoolAlloc> {
        for (i, page) in self.pages.iter_mut().enumerate() {
            if let Some(a) = page.allocator.allocate(units) {
                return Ok(PoolAlloc {
                    page: i as u32,
                    alloc: a,
                    units,
                });
            }
        }
        // No room: add a page (oversized meshes get a dedicated page of exactly their size)
        let cap = units.max(self.page_units);
        let page = match kind {
            PoolKind::VERTEX => BufferPage::vertex(self.context.clone(), VERTEX_SIZE, cap)?,
            PoolKind::INDEX => BufferPage::index(self.context.clone(), INDEX_SIZE, cap)?,
            PoolKind::SKIN => BufferPage::skin(self.context.clone(), SKIN_SIZE, cap)?,
        };
        self.pages.push(page);
        let i = self.pages.len() - 1;
        let a = self.pages[i]
            .allocator
            .allocate(units)
            .expect("fresh page must fit");
        Ok(PoolAlloc {
            page: i as u32,
            alloc: a,
            units,
        })
    }

    pub fn free(&mut self, a: PoolAlloc) {
        self.pages[a.page as usize].allocator.free(a.alloc);
    }

    pub fn byte_offset(&self, a: &PoolAlloc) -> u64 {
        a.alloc.offset as u64 * self.unit_size
    }

    pub fn get_page(&self, index: usize) -> &BufferPage {
        &self.pages[index]
    }

    pub fn get_page_count(&self) -> usize {
        self.pages.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &BufferPage> {
        self.pages.iter()
    }
}

pub struct GeometryPool {
    pub vertices: TypedPool,
    pub indices: TypedPool,
    pub skins: TypedPool,
}

impl GeometryPool {
    pub fn new(context: Arc<RenderingContext>) -> Result<Self> {
        Ok(Self {
            vertices: TypedPool::new(context.clone(), VERTEX_SIZE, VERTEX_PAGE_UNITS),
            indices: TypedPool::new(context.clone(), INDEX_SIZE, INDEX_PAGE_UNITS),
            skins: TypedPool::new(context, SKIN_SIZE, SKIN_PAGE_UNITS),
        })
    }
}
