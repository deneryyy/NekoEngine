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

#version 450

#extension GL_EXT_nonuniform_qualifier : require

layout (location = 0) in vec3 inPos;

layout( push_constant ) uniform constants
{	
    mat4 model;
    uint skinPage;
	int skinDelta;
	uint jointOffset;
    uint viewIndex;
} pc;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
	vec4 cameraPos;
} ubo;

layout(std430, set = 0, binding = 2) readonly buffer Joints { mat4 joints[]; };

struct ShadowView {
    mat4 viewProj;
    vec4 params;
};

layout(std430, set = 0, binding = 3) readonly buffer ShadowViews { ShadowView shadowViews[]; };

struct SkinVertex {
	uvec4 joints;
	vec4 weights;
};

layout(std430, set = 1, binding = 0) readonly buffer Skin { SkinVertex v[]; } skinPages[];

void main() {
    vec4 pos = vec4(inPos, 1.0);
	if (pc.jointOffset != 0xFFFFFFFFu) {
        SkinVertex sv = skinPages[nonuniformEXT(pc.skinPage)].v[gl_VertexIndex + pc.skinDelta];
        mat4 m = joints[pc.jointOffset + sv.joints.x] * sv.weights.x
               + joints[pc.jointOffset + sv.joints.y] * sv.weights.y
               + joints[pc.jointOffset + sv.joints.z] * sv.weights.z
               + joints[pc.jointOffset + sv.joints.w] * sv.weights.w;
        pos = m * pos;
    }

    gl_Position = shadowViews[pc.viewIndex].viewProj * pc.model * pos;
}