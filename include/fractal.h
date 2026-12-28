#pragma once

#include <cstdint>

// All fields are plain data so the structure can be copied to CUDA kernels.
struct FractalParams {
    int width = 1280;
    int height = 720;

    // Camera
    float cameraX = 0.0f;
    float cameraY = 0.0f;
    float cameraZ = -4.0f;
    float yaw = 0.0f;
    float pitch = 0.0f;
    float verticalFovDegrees = 50.0f;

    // Mandelbulb
    float power = 8.0f;
    int maxMarchSteps = 120;
    int maxFractalIterations = 12;

    // Image controls
    int palette = 0;
    float colorShift = 0.0f;
    float exposure = 1.15f;
    float renderScale = 1.0f;
    int fractalType = 2; // 0 = Mandelbulb, 1 = Mandelbox, 2 = infinite machine
    float zoomPhase = 0.0f; // 0..1, loops seamlessly
    int sampleIndex = 0; // >0 refines a still image

    // Visual effects
    float time = 0.0f;
    float bloomStrength = 0.85f;
    float volumetricStrength = 1.0f;
    float lightIntensity = 2.2f;
};

bool cudaRendererInitialize(int width, int height, unsigned int openGlPixelBuffer);
bool cudaRendererResize(int width, int height, unsigned int openGlPixelBuffer);
bool cudaRendererRender(const FractalParams& params);
void cudaRendererShutdown();
const char* cudaRendererDeviceName();