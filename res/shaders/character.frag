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

#define MAX_PER_CLUSTER 64
#define CASCADE_COUNT 4
#define SPOT_NEAR 0.5

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 view;
    mat4 proj;
    vec4 camPos;
} ubo;

layout(set = 0, binding = 1) uniform ToonParams {
    vec4  shadowTint;      // rgb = shadow color multiplier, a unused
    vec4  lightColor;      // rgb = light color, a = ambient strength
    float stepThreshold;   // where light turns to shadow (0..1)
    float stepSoftness;    // width of the transition band
    float rimPower;        // rim falloff sharpness
    float rimStrength;     // rim brightness
    float rimEdge0;
    float rimEdge1;
    float specThreshold;   // specular cutoff (0..1)
    float shininess;       // specular tightness
    float specStrength;    // specular brightness
    float _pad;
} toon;

layout(set = 1, binding = 0) uniform sampler uSampler;
layout(set = 1, binding = 1) uniform texture2D uTextures[];

struct Light {
    vec4 positionRange;
    vec4 colorIntensity;
    vec4 directionType;
    vec4 spotParams;
};
layout(std430, set = 3, binding = 0) readonly buffer Lights { Light lights[]; };
layout(set = 3, binding = 1) uniform LightingParams {
    mat4 view;
    mat4 invProj;
    vec2 screenSize;
    float near;
    float far;
    uvec4 grid;
    vec4 dirDirection;
    vec4 dirColorIntensity;
    uint lightCount;
} lighting;

layout(std430, set = 3, binding = 3) readonly buffer Counts  { uint counts[]; };
layout(std430, set = 3, binding = 4) readonly buffer Indices { uint indices[]; };

struct ShadowView {
    mat4 viewProj;
    vec4 params; // x: depth bias (texels), y: normal bias (texels), z: cascade split far / spot range, w: texel size
};
layout(std430, set = 0, binding = 3) readonly buffer ShadowViews { ShadowView shadowViews[]; };

layout(set = 3, binding = 5) uniform sampler2DArrayShadow dirShadowMap;
layout(set = 3, binding = 6) uniform sampler2DArrayShadow spotShadowMap;

layout(location = 0) in vec2 fragTexCoord;
layout(location = 1) flat in uint materialId;
layout(location = 2) in vec3 normal;
layout(location = 3) in vec3 fragPos;
layout(location = 4) in vec4 baseColorFactor;

layout(location = 0) out vec4 outColor;

uint clusterIndex() {
    float depth = 1.0 / gl_FragCoord.w;   
    float slice = log(max(depth / lighting.near, 1.0))
                * float(lighting.grid.z) / log(lighting.far / lighting.near);
    uint z = min(uint(slice), lighting.grid.z - 1u);
    uvec2 xy = min(uvec2(gl_FragCoord.xy / lighting.screenSize * vec2(lighting.grid.xy)),
                   lighting.grid.xy - 1u);
    return xy.x + xy.y * lighting.grid.x + z * lighting.grid.x * lighting.grid.y;
}

float attenuation(float dist, float range) {
    float x = clamp(1.0 - pow(dist / range, 4.0), 0.0, 1.0);
    return x * x;
}

float spotFactor(Light l, vec3 L) {          
    float cd = dot(-L, l.directionType.xyz);
    return smoothstep(l.spotParams.y, l.spotParams.x, cd);
}

float toonRamp(vec3 N, vec3 L) {
    float ndl = dot(N, L) * 0.5 + 0.5;
    return smoothstep(toon.stepThreshold - toon.stepSoftness,
                      toon.stepThreshold + toon.stepSoftness, ndl);
}

float toonSpec(vec3 N, vec3 V, vec3 L, float lit) {
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), toon.shininess);
    return step(toon.specThreshold, spec) * lit;
}

vec3 shadeLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo) {
    float lit = toonRamp(N, L);

    // No shadow tint here: with many lights it would stack up.
    // The ambient term provides the shadow floor instead.
    vec3 diffuse = albedo * lit * radiance;

    float spec = toonSpec(N, V, L, lit);
    return diffuse + spec * toon.specStrength * radiance;
}

float pcf3x3(sampler2DArrayShadow map, vec2 uv, float layer, float refDepth) {
    vec2 texel = 1.0 / vec2(textureSize(map, 0).xy);
    float sum = 0.0;
    for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
            sum += texture(map, vec4(uv + vec2(x, y) * texel, layer, refDepth));
    return sum * (1.0 / 9.0);
}

float dirShadow(vec3 N, vec3 L) {
    float viewDepth = -(lighting.view * vec4(fragPos, 1.0)).z;
    if (viewDepth >= shadowViews[CASCADE_COUNT - 1].params.z) return 1.0; // beyond shadow range

    int c = 0;
    while (c < CASCADE_COUNT - 1 && viewDepth >= shadowViews[c].params.z) c++;

    ShadowView sv = shadowViews[c];
    float ndl = clamp(dot(N, L), 0.0, 1.0);
    vec3 p = fragPos + N * (sv.params.w * sv.params.y * (1.0 - ndl)); // normal offset

    vec4 clip = sv.viewProj * vec4(p, 1.0);
    vec3 ndc = clip.xyz / clip.w;
    if (ndc.z < 0.0 || ndc.z > 1.0) return 1.0;

    vec2 uv = ndc.xy * 0.5 + 0.5;
    return pcf3x3(dirShadowMap, uv, float(c), ndc.z - sv.params.x);
}

float spotShadow(Light l, vec3 N, vec3 L) {
    if (l.spotParams.z < 0.0) return 1.0;
    int layer = int(l.spotParams.z + 0.5);

    ShadowView sv = shadowViews[CASCADE_COUNT + layer];
    float dist = distance(fragPos, l.positionRange.xyz);
    float texelWorld = sv.params.w * dist;

    float ndl = clamp(dot(N, L), 0.0, 1.0);
    vec3 p = fragPos + N * (texelWorld * sv.params.y * (1.0 - ndl));

    vec4 clip = sv.viewProj * vec4(p, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 ndc = clip.xyz / clip.w;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z < 0.0 || ndc.z > 1.0) return 1.0;

    // world-space bias -> NDC depth bias for a perspective projection
    float d = clip.w;
    float far = sv.params.z;
    float biasNdc = texelWorld * sv.params.x * far * SPOT_NEAR
                  / ((far - SPOT_NEAR) * d * d);

    vec2 uv = ndc.xy * 0.5 + 0.5;
    return pcf3x3(spotShadowMap, uv, float(layer), ndc.z - biasNdc);
}

void main() {
    vec4 tex = texture(sampler2D(uTextures[nonuniformEXT(materialId)], uSampler), fragTexCoord) * baseColorFactor;
    if (tex.a < 0.5) discard;
    vec3 albedo = tex.rgb;

    vec3 N = normalize(normal);
    vec3 V = normalize(ubo.camPos.xyz - fragPos);

    // Ambient with tinted shadow color, once
    vec3 color = albedo * toon.shadowTint.rgb * toon.lightColor.a;

    if (lighting.dirDirection.w > 0.5) {
        vec3 L = normalize(lighting.dirDirection.xyz);
        vec3 radiance = lighting.dirColorIntensity.rgb * lighting.dirColorIntensity.w;

        float shadow = dirShadow(N, L);
        float lit = toonRamp(N, L) * shadow;

        // The one light that uses tinted shadow instead of plain darkening
        color += mix(albedo * toon.shadowTint.rgb, albedo, lit) * radiance;
        color += toonSpec(N, V, L, lit) * toon.specStrength * radiance;
    }

    uint c = clusterIndex();
    uint n = counts[c];
    for (uint k = 0u; k < n; k++) {
        Light l = lights[indices[c * MAX_PER_CLUSTER + k]];
        vec3 toL = l.positionRange.xyz - fragPos;
        float dist = length(toL);
        float range = l.positionRange.w;
        if (dist >= range) continue;

        vec3 L = toL / dist;
        float att = attenuation(dist, range);
        if (l.directionType.w > 0.5) att *= spotFactor(l, L);

        vec3 radiance = l.colorIntensity.rgb * l.colorIntensity.w * att;
        if (l.directionType.w > 0.5) radiance *= spotShadow(l, N, L);
        color += shadeLight(N, V, L, radiance, albedo);
    }

    // Rim, once
    float fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), toon.rimPower);
    float ramp = smoothstep(toon.rimEdge0, toon.rimEdge1, fres);
    color += fres * ramp * albedo * toon.rimStrength;

    outColor = vec4(color, 1.0);
}