#include "fractal.h"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

// Order matters: cuda_gl_interop.h needs the types from gl.h.
#include <GL/gl.h>

#include <cuda_gl_interop.h>
#include <cmath>
#include <cstdio>
#include <cstddef>

namespace {

cudaGraphicsResource* g_cudaPbo = nullptr;
float4* g_hdrPixels = nullptr;
char g_deviceName[256] = "CUDA GPU";

constexpr float PI = 3.14159265358979323846f;

// ------------------------------------------------------------
// Vector mathematics
// ------------------------------------------------------------

__device__ __forceinline__ float3 add3(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 sub3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 mul3(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float length3(float3 a) {
    return sqrtf(dot3(a, a));
}

__device__ __forceinline__ float3 normalize3(float3 a) {
    return mul3(a, rsqrtf(fmaxf(dot3(a, a), 1.0e-16f)));
}

__device__ __forceinline__ float clamp01(float x) {
    return fminf(1.0f, fmaxf(0.0f, x));
}

__device__ __forceinline__ float3 mix3(float3 a, float3 b, float t) {
    return add3(mul3(a, 1.0f - t), mul3(b, t));
}

__device__ __forceinline__ float3 reflect3(float3 i, float3 n) {
    return sub3(i, mul3(n, 2.0f * dot3(i, n)));
}

__device__ __forceinline__ float luminance(float3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

// ------------------------------------------------------------
// Mandelbulb distance estimator
// ------------------------------------------------------------

__device__ float mandelbulbDE(
    float3 point,
    float power,
    int iterations,
    float* trap = nullptr
) {
    float3 z = point;
    float derivative = 1.0f;
    float radius = 0.0f;

    for (int i = 0; i < iterations; ++i) {
        radius = length3(z);

        if (radius > 4.0f)
            break;

        const float safeRadius = fmaxf(radius, 1.0e-7f);

        const float theta = acosf(
            fminf(1.0f, fmaxf(-1.0f, z.z / safeRadius))
        );

        const float phi = atan2f(z.y, z.x);

        const float poweredRadius = powf(safeRadius, power);

        derivative =
            powf(safeRadius, power - 1.0f)
            * power
            * derivative
            + 1.0f;

        const float sinTheta = sinf(theta * power);

        const float3 transformed = make_float3(
            sinTheta * cosf(phi * power),
            sinTheta * sinf(phi * power),
            cosf(theta * power)
        );

        z = add3(
            mul3(transformed, poweredRadius),
            point
        );

        // Orbit trap: drives the surface colour
        if (trap) {
            trap[0] = fminf(trap[0], length3(z));
            trap[1] = fminf(trap[1], fabsf(z.y));
        }
    }

    radius = fmaxf(length3(z), 1.0e-7f);

    return 0.5f * logf(radius) * radius
        / fmaxf(derivative, 1.0e-7f);
}

__device__ float mandelboxDE(float3 p, int iterations, float* trap = nullptr) {
    const float scale = -1.8f;
    float3 z = p;
    float dr = 1.0f;

    for (int i = 0; i < iterations; ++i) {
        // Box fold
        z.x = fminf(1.0f, fmaxf(-1.0f, z.x)) * 2.0f - z.x;
        z.y = fminf(1.0f, fmaxf(-1.0f, z.y)) * 2.0f - z.y;
        z.z = fminf(1.0f, fmaxf(-1.0f, z.z)) * 2.0f - z.z;

        // Sphere fold
        const float r2 = dot3(z, z);
        const float k = r2 < 0.25f ? 4.0f : (r2 < 1.0f ? 1.0f / r2 : 1.0f);

        if (trap && i < 5) {
            trap[0] = fminf(trap[0], sqrtf(r2));
            trap[1] = fminf(trap[1], fabsf(z.y));
        }

        z = add3(mul3(z, k * scale), p);
        dr = dr * k * fabsf(scale) + 1.0f;

        if (dot3(z, z) > 100.0f)
            break;
    }

    return length3(z) / dr - 0.001f;
}

// Rotation about the (1,1,1) axis: the camera flies along it.
__device__ float3 spin(float3 p, float a) {
    const float c = cosf(a), s = sinf(a) * 0.57735f;
    const float d = (p.x + p.y + p.z) * (1.0f - c) / 3.0f;
    return make_float3(
        p.x * c + s * (p.z - p.y) + d,
        p.y * c + s * (p.x - p.z) + d,
        p.z * c + s * (p.y - p.x) + d);
}

// A ribbed, collared pipe bent into a unit ring
__device__ float pipe(float a, float b, float h) {
    const float ang = atan2f(b, a);
    const float ring = sqrtf(a * a + b * b) - 1.0f;
    const float rib = 0.012f * sinf(48.0f * ang);
    const float collar = 0.05f * clamp01((cosf(8.0f * ang) - 0.76f) * 9.0f);
    return sqrtf(ring * ring + h * h) - 0.14f - rib - collar;
}

// One shell of the machine. info: material coordinate
__device__ float shellDE(float3 q, float* info) {
    float d = fminf(pipe(q.x, q.y, q.z),
              fminf(pipe(q.y, q.z, q.x), pipe(q.z, q.x, q.y)));

    // Studded joints where the rings cross
    const float3 a = make_float3(fabsf(q.x), fabsf(q.y), fabsf(q.z));
    const float hi = fmaxf(a.x, fmaxf(a.y, a.z));
    // Exactly one axis is the joint's axis, even when components tie
    float3 j = a;
    if (a.x >= hi) j.x -= 1.0f;
    else if (a.y >= hi) j.y -= 1.0f;
    else j.z -= 1.0f;
    const float joint = length3(j) - 0.25f
        - 0.025f * sinf(40.0f * j.x) * sinf(40.0f * j.y) * sinf(40.0f * j.z);
    d = fminf(d, joint);

    // Thin gear ring around the flight path
    const float axial = (q.x + q.y + q.z) * 0.57735f;
    const float radial = sqrtf(fmaxf(dot3(q, q) - axial * axial, 0.0f));
    const float gr = radial - 0.72f;
    const float gear = sqrtf(gr * gr + axial * axial) - 0.04f
        - 0.025f * clamp01(3.0f * sinf(30.0f * atan2f(q.x - q.y, (q.x + q.y - 2.0f * q.z) * 0.57735f)));

    if (info) {
        info[0] = length3(q) * 3.0f + q.x * q.y + q.z;
        info[1] = joint < d + 0.001f ? 1.0f : 0.0f;
    }
    return fminf(d, gear);
}

// The same shell at every scale, each one twisted a little more
__device__ float machineDE(float3 p, float phase, float* info = nullptr) {
    const float ratio = 0.42f, twist = 1.1f;
    const float zoom = powf(ratio, phase);
    const float3 x = mul3(spin(p, twist * phase), zoom);

    const float n0 = floorf(logf(fmaxf(length3(x), 1.0e-6f)) / logf(ratio) + 0.5f);
    float best = 1.0e9f;

    for (int i = -1; i <= 1; ++i) {
        const float n = n0 + i;
        const float s = powf(ratio, n);
        float local[2];
        const float d = shellDE(mul3(spin(x, -twist * n), 1.0f / s), local) * s;
        if (d < best) {
            best = d;
            if (info) { info[0] = local[0]; info[1] = local[1]; }
        }
    }
    return best * 0.55f / zoom; // ribs make the estimate inexact
}

__device__ float sceneDE(
    float3 p,
    const FractalParams& params
) {
    if (params.fractalType == 2)
        return machineDE(p, params.zoomPhase);

    if (params.fractalType == 1)
        return mandelboxDE(p, params.maxFractalIterations);

    return mandelbulbDE(
        p,
        params.power,
        params.maxFractalIterations
    );
}

// ------------------------------------------------------------
// Color palettes
// ------------------------------------------------------------

__device__ float3 rainbow(float t, int mode) {
    const float tau = 6.28318530718f;

    t -= floorf(t);

    if (mode == 1) {
        // Ember
        return make_float3(
            clamp01(2.8f * t),
            clamp01(2.8f * t - 0.8f),
            clamp01(2.8f * t - 1.65f)
        );
    }

    if (mode == 2) {
        // Arctic
        return make_float3(
            0.10f + 0.20f * t,
            0.28f + 0.65f * t,
            0.65f + 0.35f * (1.0f - t)
        );
    }

    if (mode == 3) {
        // Electric neon
        return make_float3(
            0.5f + 0.5f * cosf(tau * t),
            0.5f + 0.5f * cosf(tau * (t + 0.3333f)),
            0.5f + 0.5f * cosf(tau * (t + 0.6667f))
        );
    }

    if (mode == 4) {
        // Grayscale
        return make_float3(t, t, t);
    }

    // Cosmic
    return make_float3(
        0.52f + 0.38f * cosf(tau * (t + 0.02f))
            + 0.10f * cosf(tau * (2.0f * t + 0.1f)),

        0.50f + 0.38f * cosf(tau * (t + 0.34f))
            + 0.10f * cosf(tau * (2.0f * t + 0.4f)),

        0.52f + 0.38f * cosf(tau * (t + 0.67f))
            + 0.10f * cosf(tau * (2.0f * t + 0.7f))
    );
}

// ------------------------------------------------------------
// Surface normals
// ------------------------------------------------------------

__device__ float3 estimateNormal(
    float3 p,
    const FractalParams& params,
    float e
) {

    const float dx =
        sceneDE(add3(p, make_float3(e, 0, 0)), params)
        - sceneDE(sub3(p, make_float3(e, 0, 0)), params);

    const float dy =
        sceneDE(add3(p, make_float3(0, e, 0)), params)
        - sceneDE(sub3(p, make_float3(0, e, 0)), params);

    const float dz =
        sceneDE(add3(p, make_float3(0, 0, e)), params)
        - sceneDE(sub3(p, make_float3(0, 0, e)), params);

    return normalize3(make_float3(dx, dy, dz));
}

// ------------------------------------------------------------
// Soft shadows
// ------------------------------------------------------------

__device__ float softShadow(
    float3 p,
    float3 lightDir,
    const FractalParams& params
) {
    float result = 1.0f;
    float t = 0.012f;

    for (int i = 0; i < 28; ++i) {
        const float h = sceneDE(
            add3(p, mul3(lightDir, t)),
            params
        );

        if (h < 0.0008f)
            return 0.10f;

        result = fminf(result, 9.0f * h / t);

        t += fmaxf(h, 0.012f);

        if (t > 5.5f)
            break;
    }

    return clamp01(result);
}

// ------------------------------------------------------------
// Ambient occlusion
// ------------------------------------------------------------

__device__ float ambientOcclusion(
    float3 p,
    float3 normal,
    const FractalParams& params
) {
    float occlusion = 0.0f;
    float weight = 1.0f;

    for (int i = 1; i <= 5; ++i) {
        const float distance = 0.022f * i;

        const float h = sceneDE(
            add3(p, mul3(normal, distance)),
            params
        );

        occlusion += fmaxf(0.0f, distance - h) * weight;
        weight *= 0.62f;
    }

    return clamp01(1.0f - 2.0f * occlusion);
}

// ------------------------------------------------------------
// Background
// ------------------------------------------------------------

__device__ float3 sky(float3 ray, float time) {
    const float horizon = clamp01(ray.y * 0.5f + 0.5f);

    float3 color = mix3(
        make_float3(0.004f, 0.006f, 0.018f),
        make_float3(0.025f, 0.045f, 0.11f),
        horizon
    );

    const float band = powf(
        clamp01(1.0f - fabsf(ray.y + 0.10f)),
        9.0f
    );

    color = add3(
        color,
        mul3(make_float3(0.035f, 0.018f, 0.075f), band)
    );

    const float nebula = 0.5f + 0.5f * sinf(
        5.0f * ray.x + 3.0f * ray.z + time * 0.08f
    );

    color = add3(
        color,
        mul3(make_float3(0.018f, 0.012f, 0.045f),
             nebula * horizon)
    );

    // Soft nebula clouds
    const float cloud = sinf(3.1f * ray.x + 1.7f * sinf(4.0f * ray.y))
                      * sinf(2.7f * ray.z + 1.3f * sinf(5.0f * ray.x));
    color = add3(color, mul3(make_float3(0.09f, 0.02f, 0.12f),
                             powf(clamp01(cloud), 2.0f)));

    // Stars: at most one per cell of the view direction
    const float3 g = mul3(ray, 160.0f);
    const float3 cell = make_float3(floorf(g.x), floorf(g.y), floorf(g.z));
    float h = sinf(cell.x * 12.9898f + cell.y * 78.233f + cell.z * 37.719f) * 43758.5453f;
    h -= floorf(h);

    if (h > 0.985f) {
        const float3 d = sub3(g, add3(cell, make_float3(0.5f, 0.5f, 0.5f)));
        const float star = clamp01(1.0f - 2.2f * length3(d));
        const float twinkle = 0.7f + 0.3f * sinf(time * 2.0f + h * 900.0f);
        color = add3(color, mul3(make_float3(0.8f, 0.9f, 1.0f),
                                 star * twinkle * 2.0f));
    }

    return color;
}

// ------------------------------------------------------------
// Primary CUDA ray-marching pass
// ------------------------------------------------------------

__global__ void traceKernel(
    FractalParams params,
    float4* hdr
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= params.width || y >= params.height)
        return;

    // Sub-pixel jitter (zero for the first sample)
    const int n = params.sampleIndex;
    float jx = n * 0.7548777f + 0.5f;
    float jy = n * 0.5698403f + 0.5f;
    jx -= floorf(jx);
    jy -= floorf(jy);

    const float aspect =
        static_cast<float>(params.width) / params.height;

    const float fov = tanf(
        params.verticalFovDegrees * (PI / 360.0f)
    );

    const float sx =
        (2.0f * (x + jx) / params.width - 1.0f)
        * aspect * fov;

    const float sy =
        (1.0f - 2.0f * (y + jy) / params.height)
        * fov;

    // Camera orientation
    const float cy = cosf(params.yaw);
    const float yawSin = sinf(params.yaw);

    const float cp = cosf(params.pitch);
    const float pitchSin = sinf(params.pitch);

    const float3 forward = normalize3(
        make_float3(yawSin * cp, pitchSin, cy * cp)
    );

    const float3 right = normalize3(
        make_float3(cy, 0.0f, -yawSin)
    );

    const float3 up = normalize3(
        make_float3(
            -yawSin * pitchSin,
            cp,
            -cy * pitchSin
        )
    );

    const float3 origin = make_float3(
        params.cameraX,
        params.cameraY,
        params.cameraZ
    );

    const float3 ray = normalize3(
        add3(
            forward,
            add3(
                mul3(right, sx),
                mul3(up, sy)
            )
        )
    );

    const float time = params.time;

    // Moving light source
    const float3 lightPosition = make_float3(
        2.8f * cosf(time * 0.43f),
        2.0f + 0.65f * sinf(time * 0.71f),
        -1.2f + 2.8f * sinf(time * 0.43f)
    );

    const float3 lightColor = make_float3(
        1.0f,
        0.48f + 0.25f * (0.5f + 0.5f * sinf(time * 0.31f)),
        0.82f
    );

    float travel = 0.0f;

    float3 volumetric = make_float3(0, 0, 0);
    float transmittance = 1.0f;

    bool hit = false;
    float closest = 1.0e9f;
    float surfaceEps = 0.001f;
    const float pixelAngle = 2.0f * fov / params.height;
    float hitDistance = 0.0f;

    // Ray marching
    for (int step = 0; step < params.maxMarchSteps; ++step) {
        const float3 p = add3(origin, mul3(ray, travel));

        const float de = sceneDE(p, params);

        surfaceEps = fmaxf(0.00012f, travel * pixelAngle
            * (params.fractalType == 2 ? 1.0f : 0.6f));

        closest = fminf(closest, de);

        if (de < surfaceEps) {
            hit = true;
            hitDistance = travel;
            break;
        }

        const float stepLength = fminf(
            fmaxf(de * 0.78f, surfaceEps * 0.5f),
            0.22f
        );

        // Volumetric light scattering
        const float density = expf(-fmaxf(de, 0.0f) * 4.2f);

        const float3 toLight = sub3(lightPosition, p);

        const float lightDistance = fmaxf(length3(toLight), 0.1f);

        const float3 lightDir = mul3(
            toLight,
            1.0f / lightDistance
        );

        const float phase = 0.18f + 0.82f * powf(
            clamp01(dot3(mul3(ray, -1.0f), lightDir)),
            10.0f
        );

        const float attenuation =
            1.0f / (1.0f + 0.10f * lightDistance * lightDistance);

        const float sampleAmount =
            density * stepLength * phase * attenuation;

        volumetric = add3(
            volumetric,
            mul3(
                lightColor,
                sampleAmount * 0.34f
                    * params.volumetricStrength
                    * transmittance
            )
        );

        transmittance *= expf(
            -density * stepLength
            * 0.045f * params.volumetricStrength
        );

        travel += stepLength;

        if (travel > 18.0f)
            break;
    }

    if (!hit && params.fractalType == 2 && travel <= 18.0f
        && sceneDE(add3(origin, mul3(ray, travel)), params) < surfaceEps * 6.0f) {
        hit = true;
        hitDistance = travel;
    }

    float3 color;

    const bool endless = params.fractalType == 2;
    const bool machine = params.fractalType != 0; // no sky, fog or haze

    if (endless) {
        // Neon-lit chrome and copper
        color = make_float3(0.006f, 0.003f, 0.014f);

        if (hit) {
            const float3 point = add3(origin, mul3(ray, hitDistance));
            const float3 normal = estimateNormal(point, params, surfaceEps);
            float info[2];
            machineDE(point, params.zoomPhase, info);

            const float t = info[0] + params.colorShift + time * 0.12f;
            const float3 neon = rainbow(t * 0.5f, params.palette);
            const float seam = powf(0.5f + 0.5f * sinf(14.0f * t), 14.0f);
            const float3 metal = info[1] > 0.5f
                ? make_float3(0.85f, 0.70f, 0.48f)
                : mix3(make_float3(0.55f, 0.20f, 0.05f), neon,
                       0.5f + 0.5f * sinf(3.0f * t));

            float ao = 1.0f;
            const float reach = 0.05f * fmaxf(length3(point), 0.05f);
            for (int i = 1; i <= 4; ++i) {
                const float dist = reach * i;
                const float d = sceneDE(add3(point, mul3(normal, dist)), params);
                ao -= 0.22f * clamp01((dist - d) / dist);
            }
            ao = clamp01(ao);

            const float3 r = reflect3(ray, normal);
            const float diffuse = fmaxf(0.0f, dot3(normal,
                normalize3(make_float3(0.2f, 0.9f, -0.4f))));
            const float gloss = powf(clamp01(0.5f + 0.5f * sinf(5.0f * r.x + 3.0f * r.y + time)), 8.0f);
            const float rim = powf(1.0f - clamp01(-dot3(normal, ray)), 3.0f);

            color = mul3(metal, (0.2f + 1.0f * diffuse) * ao);
            color = add3(color, mul3(neon, (rim * 1.6f + gloss * 0.8f) * ao));
            color = add3(color, mul3(rainbow(t * 0.5f + 0.5f, params.palette), seam * 2.2f));

            // Fade the far depths into darkness
            color = mul3(color, expf(-0.06f * hitDistance * hitDistance));

            const float core = clamp01((length3(point) - 0.02f) / 0.12f);
            color = mix3(mul3(rainbow(time * 0.1f, params.palette), 0.35f),
                         color, core);
        }

        // Halo around edges
        const float halo = expf(-fmaxf(closest, 0.0f) * 45.0f) * (hit ? 0.0f : 0.8f);
        color = add3(color, mul3(rainbow(time * 0.1f, params.palette), halo));
    } else if (!hit && machine) {
        color = make_float3(0.012f, 0.007f, 0.005f);
    } else if (hit && machine) {
        // Ivory shells with ribbed copper bands, studio lit
        const float3 point = add3(origin, mul3(ray, hitDistance));
        const float3 normal = estimateNormal(point, params, surfaceEps);
        const float3 lightDir = normalize3(add3(
            mul3(ray, -0.8f), make_float3(-0.5f, 0.7f, 0.0f)));

        float trap[2] = {1.0e9f, 1.0e9f};
        mandelboxDE(point, params.maxFractalIterations, trap);

        const float t = trap[0] + 0.5f * trap[1] + params.colorShift;
        const float band = clamp01(0.5f + 2.5f * sinf(9.0f * t));
        const float rib = 0.75f + 0.25f * sinf(70.0f * trap[1]);

        const float3 base = mix3(
            make_float3(0.80f, 0.62f, 0.40f),
            mul3(make_float3(0.50f, 0.15f, 0.025f), rib),
            band);

        const float diffuse = fmaxf(0.0f, dot3(normal, lightDir));
        const float shadow = softShadow(
            add3(point, mul3(normal, surfaceEps * 3.0f)), lightDir, params);
        float ao = ambientOcclusion(point, normal, params);
        ao *= ao;

        const float spec = powf(fmaxf(0.0f, dot3(normal,
            normalize3(sub3(lightDir, ray)))), 40.0f);

        color = mul3(base, (0.22f + 1.1f * diffuse * shadow) * ao);
        color = add3(color, mul3(make_float3(1.0f, 0.9f, 0.75f),
                                 spec * shadow * 0.5f));

        const float rim = powf(1.0f - clamp01(-dot3(normal, ray)), 3.0f);
        color = add3(color, mul3(make_float3(0.10f, 0.16f, 0.25f), rim * ao));
    } else if (!hit) {
        color = sky(ray, time);

        // Glowing aura around the silhouette
        const float aura = expf(-fmaxf(closest, 0.0f) * 22.0f);
        color = add3(color, mul3(
            rainbow(params.colorShift + time * 0.018f + 0.55f, params.palette),
            aura * 0.55f));
    } else {
        const float3 point = add3(
            origin,
            mul3(ray, hitDistance)
        );

        const float3 normal = estimateNormal(point, params, surfaceEps);

        const float3 viewDir = mul3(ray, -1.0f);

        const float3 toLight = sub3(lightPosition, point);
        const float3 lightDir = normalize3(toLight);

        const float diffuse = fmaxf(
            0.0f,
            dot3(normal, lightDir)
        );

        const float shadow = softShadow(
            add3(point, mul3(normal, surfaceEps * 3.0f)),
            lightDir,
            params
        );

        const float ao = ambientOcclusion(
            point,
            normal,
            params
        );

        const float3 halfVector = normalize3(
            add3(lightDir, viewDir)
        );

        const float specular = powf(
            fmaxf(0.0f, dot3(normal, halfVector)),
            64.0f
        );

        const float fresnel = powf(
            1.0f - clamp01(dot3(normal, viewDir)),
            5.0f
        );

        // Colour from the fractal's own structure
        float trap[2] = {1.0e9f, 1.0e9f};
        mandelbulbDE(point, params.power, params.maxFractalIterations, trap);

        const float materialT =
            0.85f * trap[0]
            + 0.60f * trap[1]
            + params.colorShift
            + time * 0.018f;

        const float3 base = mul3(rainbow(materialT, params.palette), 0.85f);

        const float keyLight = params.lightIntensity
            * (0.12f + 1.15f * diffuse * shadow);

        const float rim = 0.22f + 0.85f * fresnel;

        const float3 reflected = sky(
            reflect3(ray, normal),
            time
        );

        const float3 warmSpec = mul3(
            make_float3(1.0f, 0.82f, 0.66f),
            specular * shadow * 1.25f
        );

        const float3 coolRim = mul3(
            make_float3(0.24f, 0.62f, 1.0f),
            rim * 0.30f
        );

        color = mul3(base, keyLight * ao);

        color = add3(
            color,
            mul3(reflected, 0.22f + 0.42f * fresnel)
        );

        const float3 fillDir = normalize3(make_float3(-0.7f, -0.25f, -0.4f));
        const float fill = fmaxf(0.0f, dot3(normal, fillDir));
        color = add3(color, mul3(make_float3(0.05f, 0.35f, 0.55f), fill * ao));

        color = add3(color, warmSpec);
        color = add3(color, coolRim);

        // Glow in the deep orbit-trap crevices
        const float crevice = powf(clamp01(1.0f - 4.0f * trap[1]), 6.0f);

        color = add3(
            color,
            mul3(rainbow(materialT + 0.35f, params.palette), crevice * 0.9f)
        );
    }

    if (hit && !machine) {
        const float fog = 1.0f - expf(-0.012f * hitDistance * hitDistance);
        color = mix3(color, sky(ray, time), clamp01(fog * 0.5f));
    }

    if (!machine)
        color = add3(color, volumetric);

    // Keep HDR values; average samples while the view is still.
    float4& out = hdr[y * params.width + x];
    const float w = 1.0f / (n + 1);
    const float4 old = n > 0 ? out : make_float4(0, 0, 0, 0);

    out = make_float4(
        old.x + (fmaxf(color.x, 0.0f) - old.x) * w,
        old.y + (fmaxf(color.y, 0.0f) - old.y) * w,
        old.z + (fmaxf(color.z, 0.0f) - old.z) * w,
        1.0f
    );
}

// ------------------------------------------------------------
// Bloom and tone-mapping pass
// ------------------------------------------------------------

__global__ void bloomToneMapKernel(
    const float4* hdr,
    uchar4* output,
    int width,
    int height,
    float bloomStrength,
    float exposure
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    const int index = y * width + x;

    const float3 center = make_float3(
        hdr[index].x,
        hdr[index].y,
        hdr[index].z
    );

    float3 bloom = make_float3(0, 0, 0);
    float total = 0.0f;
    const float unit = height / 720.0f;

    for (int ring = 0; ring < 3; ++ring) {
        const float radius = (3 << ring) * unit;
        const float weight = 1.0f / (ring + 1);

        for (int i = 0; i < 8; ++i) {
            const float a = i * (PI / 4.0f) + ring * 0.4f;
            const int sx = max(0, min(width - 1, x + (int)lrintf(radius * cosf(a))));
            const int sy = max(0, min(height - 1, y + (int)lrintf(radius * sinf(a))));

            const float4 s = hdr[sy * width + sx];
            const float3 sc = make_float3(s.x, s.y, s.z);
            const float bright = fmaxf(0.0f, luminance(sc) - 0.72f);

            bloom = add3(bloom, mul3(sc, fminf(bright, 2.0f) * weight));
            total += weight;
        }
    }

    bloom = mul3(bloom, 1.0f / total);

    float3 color = add3(
        center,
        mul3(bloom, bloomStrength * 1.35f)
    );

    // Subtle lens fringing towards the edges
    const int shift = (int)lrintf((x - width * 0.5f) * 0.0025f);
    color.x += hdr[y * width + max(0, min(width - 1, x + shift))].x - center.x;
    color.z += hdr[y * width + max(0, min(width - 1, x - shift))].z - center.z;
    color.x = fmaxf(color.x, 0.0f);
    color.z = fmaxf(color.z, 0.0f);

    // Vignette, then filmic (ACES) tone mapping
    const float vx = (x + 0.5f) / width - 0.5f;
    const float vy = (y + 0.5f) / height - 0.5f;
    color = mul3(color, exposure * (1.0f - 0.55f * (vx * vx + vy * vy)));

    auto aces = [](float v) {
        return clamp01((v * (2.51f * v + 0.03f))
                       / (v * (2.43f * v + 0.59f) + 0.14f));
    };

    color = make_float3(aces(color.x), aces(color.y), aces(color.z));

    // Gamma correction
    color.x = powf(clamp01(color.x), 1.0f / 2.2f);
    color.y = powf(clamp01(color.y), 1.0f / 2.2f);
    color.z = powf(clamp01(color.z), 1.0f / 2.2f);

    output[index] = make_uchar4(
        static_cast<unsigned char>(color.x * 255.0f),
        static_cast<unsigned char>(color.y * 255.0f),
        static_cast<unsigned char>(color.z * 255.0f),
        255
    );
}

// ------------------------------------------------------------
// CUDA/OpenGL buffer management
// ------------------------------------------------------------

bool allocateHdr(int width, int height) {
    if (g_hdrPixels) {
        cudaFree(g_hdrPixels);
        g_hdrPixels = nullptr;
    }

    const std::size_t pixelCount =
        static_cast<std::size_t>(width)
        * static_cast<std::size_t>(height);

    const cudaError_t result = cudaMalloc(
        reinterpret_cast<void**>(&g_hdrPixels),
        pixelCount * sizeof(float4)
    );

    if (result != cudaSuccess) {
        std::fprintf(
            stderr,
            "CUDA HDR buffer allocation failed: %s\n",
            cudaGetErrorString(result)
        );

        return false;
    }

    return true;
}

bool registerPbo(unsigned int pbo) {
    if (g_cudaPbo) {
        cudaGraphicsUnregisterResource(g_cudaPbo);
        g_cudaPbo = nullptr;
    }

    const cudaError_t result = cudaGraphicsGLRegisterBuffer(
        &g_cudaPbo,
        pbo,
        cudaGraphicsRegisterFlagsWriteDiscard
    );

    if (result != cudaSuccess) {
        std::fprintf(
            stderr,
            "CUDA/OpenGL buffer registration failed: %s\n",
            cudaGetErrorString(result)
        );

        return false;
    }

    return true;
}

} // namespace

// ------------------------------------------------------------
// Public renderer functions
// ------------------------------------------------------------

bool cudaRendererInitialize(
    int width,
    int height,
    unsigned int openGlPixelBuffer
) {
    unsigned int count = 0;
    int devices[8] = {};

    cudaError_t result = cudaGLGetDevices(
        &count,
        devices,
        8,
        cudaGLDeviceListAll
    );

    if (result != cudaSuccess || count == 0) {
        std::fprintf(
            stderr,
            "No CUDA device associated with OpenGL context: %s\n",
            cudaGetErrorString(result)
        );

        return false;
    }

    result = cudaSetDevice(devices[0]);

    if (result != cudaSuccess) {
        std::fprintf(
            stderr,
            "cudaSetDevice failed: %s\n",
            cudaGetErrorString(result)
        );

        return false;
    }

    cudaDeviceProp properties{};

    result = cudaGetDeviceProperties(
        &properties,
        devices[0]
    );

    if (result != cudaSuccess)
        return false;

    std::snprintf(g_deviceName, sizeof(g_deviceName), "%s", properties.name);

    if (!allocateHdr(width, height))
        return false;

    if (!registerPbo(openGlPixelBuffer)) {
        cudaFree(g_hdrPixels);
        g_hdrPixels = nullptr;
        return false;
    }

    return true;
}

bool cudaRendererResize(
    int width,
    int height,
    unsigned int openGlPixelBuffer
) {
    if (!allocateHdr(width, height))
        return false;

    return registerPbo(openGlPixelBuffer);
}

bool cudaRendererRender(const FractalParams& params) {
    if (!g_cudaPbo || !g_hdrPixels)
        return false;

    cudaError_t result = cudaGraphicsMapResources(
        1,
        &g_cudaPbo,
        0
    );

    if (result != cudaSuccess) {
        std::fprintf(
            stderr,
            "CUDA PBO map failed: %s\n",
            cudaGetErrorString(result)
        );

        return false;
    }

    uchar4* output = nullptr;
    std::size_t bytes = 0;

    result = cudaGraphicsResourceGetMappedPointer(
        reinterpret_cast<void**>(&output),
        &bytes,
        g_cudaPbo
    );

    const std::size_t required =
        static_cast<std::size_t>(params.width)
        * params.height
        * sizeof(uchar4);

    if (result != cudaSuccess || bytes < required) {
        std::fprintf(
            stderr,
            "Invalid mapped PBO: %s\n",
            result == cudaSuccess
                ? "buffer too small"
                : cudaGetErrorString(result)
        );

        cudaGraphicsUnmapResources(1, &g_cudaPbo, 0);
        return false;
    }

    const dim3 block(16, 16);

    const dim3 grid(
        (params.width + 15) / 16,
        (params.height + 15) / 16
    );

    traceKernel<<<grid, block>>>(
        params,
        g_hdrPixels
    );

    result = cudaGetLastError();

    if (result == cudaSuccess) {
        bloomToneMapKernel<<<grid, block>>>(
            g_hdrPixels,
            output,
            params.width,
            params.height,
            params.bloomStrength,
            params.exposure
        );

        result = cudaGetLastError();
    }

    const cudaError_t unmapResult =
        cudaGraphicsUnmapResources(1, &g_cudaPbo, 0);

    if (result == cudaSuccess)
        result = unmapResult;

    if (result != cudaSuccess) {
        std::fprintf(
            stderr,
            "CUDA render failed: %s\n",
            cudaGetErrorString(result)
        );

        return false;
    }

    return true;
}

void cudaRendererShutdown() {
    if (g_cudaPbo) {
        cudaGraphicsUnregisterResource(g_cudaPbo);
        g_cudaPbo = nullptr;
    }

    if (g_hdrPixels) {
        cudaFree(g_hdrPixels);
        g_hdrPixels = nullptr;
    }
}

const char* cudaRendererDeviceName() {
    return g_deviceName;
}