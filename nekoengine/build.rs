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

use anyhow::*;
use fs_extra::copy_items;
use fs_extra::dir::CopyOptions;
use shaderc::ShaderKind;
use std::{env, fs};

fn main() -> Result<()> {
    // This tells Cargo to rerun this script if something in /res/ changes.
    println!("cargo:rerun-if-changed=../res/*");

    compile_and_output_shader(
        "../res/shaders/character.frag",
        "character.frag",
        "../res/compiled_shaders/character.frag.spv",
        ShaderKind::Fragment,
    )?;
    compile_and_output_shader(
        "../res/shaders/character.vert",
        "character.vert",
        "../res/compiled_shaders/character.vert.spv",
        ShaderKind::Vertex,
    )?;
    compile_and_output_shader(
        "../res/shaders/cluster_build.comp",
        "cluster_build.comp",
        "../res/compiled_shaders/cluster_build.comp.spv",
        ShaderKind::Compute,
    )?;
    compile_and_output_shader(
        "../res/shaders/light_cull.comp",
        "light_cull.comp",
        "../res/compiled_shaders/light_cull.comp.spv",
        ShaderKind::Compute,
    )?;
    compile_and_output_shader(
        "../res/shaders/post_process.comp",
        "post_process.comp",
        "../res/compiled_shaders/post_process.comp.spv",
        ShaderKind::Compute,
    )?;
    compile_and_output_shader(
        "../res/shaders/shadow_map.frag",
        "shadow_map.frag",
        "../res/compiled_shaders/shadow_map.frag.spv",
        ShaderKind::Fragment,
    )?;
    compile_and_output_shader(
        "../res/shaders/shadow_map.vert",
        "shadow_map.vert",
        "../res/compiled_shaders/shadow_map.vert.spv",
        ShaderKind::Vertex,
    )?;

    let out_dir = env::var("OUT_DIR")?;
    let mut copy_options = CopyOptions::new();
    copy_options.overwrite = true;
    let mut paths_to_copy = Vec::new();
    paths_to_copy.push("../res/");
    copy_items(&paths_to_copy, out_dir, &copy_options)?;

    Ok(())
}

fn compile_and_output_shader(
    src_path: &str,
    input_file_name: &str,
    output_path: &str,
    shader_kind: ShaderKind,
) -> Result<()> {
    let compute_shader_src = fs::read_to_string(src_path)?;
    let source = &compute_shader_src.as_str();
    let compiler = shaderc::Compiler::new().unwrap();
    let options = shaderc::CompileOptions::new().unwrap();
    let binary_result = compiler
        .compile_into_spirv(
            source,
            shader_kind,
            &input_file_name,
            "main",
            Some(&options),
        )
        .unwrap();
    fs::write(output_path, binary_result.as_binary_u8())?;

    Ok(())
}
