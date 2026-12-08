# NekoEngine
A minimalistic game engine built in rust for stylized rendering with Vulkan backend.

![nekoengine](./github/nekoengine.gif)

## Graphics Features
- [x] GLTF loading
- [x] Skeletal animations
- [x] Clustered Forward+
- [x] Cascaded shadow maps for directional light, and shadow mapping for spot lights.
- [x] MSAA support
- [x] PBR neutral/AgX tone mapping
- [x] Toon shading with Blinn-Phong
- [ ] Transparency
- [ ] Simplified PBR
- [ ] Froxel based volumetric fog
- [ ] Ray traced shadows
- [ ] Light maps
- [ ] Light probes/per room ambient
- [ ] SSAO
- [ ] Reflection probes
- [ ] SSR
- [ ] Bloom
- [ ] Color grading
- [ ] Particles
- [ ] Decals
- [ ] Morph targets

## Engine features
- [x] Flexible resource system with uber buffers
- [x] Render Graph
- [x] ECS with bevy ECS
- [x] Tracy profiler integration
- [ ] GPU driven rendering and culling techniques in compute shaders
- [ ] Physics integration
- [ ] Audio integration
- [ ] UI framework
- [ ] Save system
- [ ] Editor

## Building
To build the engine and run the editor:
```
cargo run
```
To run the playable demo scene:
```
cargo run --package nekoengine-demo-desktop
```

## License
This project is licensed under the Apache License, Version 2.0. See the [LICENSE](LICENSE) file for the full license text.





