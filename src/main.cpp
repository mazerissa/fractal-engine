#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <Windows.h>
#include <GL/gl.h>

#ifndef GLFW_INCLUDE_NONE
#define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>

typedef std::ptrdiff_t GLsizeiptr;

#include "fractal.h"

using GLGenBuffersProc = void (APIENTRY*)(GLsizei, GLuint*);
using GLBindBufferProc = void (APIENTRY*)(GLenum, GLuint);
using GLBufferDataProc = void (APIENTRY*)(GLenum, GLsizeiptr, const void*, GLenum);
using GLDeleteBuffersProc = void (APIENTRY*)(GLsizei, const GLuint*);

namespace {

constexpr int INITIAL_WIDTH = 1280;
constexpr int INITIAL_HEIGHT = 720;

GLFWwindow* g_window = nullptr;
FractalParams g_params;

GLuint g_texture = 0;
GLuint g_pixelBuffer = 0;

GLGenBuffersProc g_glGenBuffers = nullptr;
GLBindBufferProc g_glBindBuffer = nullptr;
GLBufferDataProc g_glBufferData = nullptr;
GLDeleteBuffersProc g_glDeleteBuffers = nullptr;

constexpr GLenum GL_PIXEL_UNPACK_BUFFER_VALUE = 0x88EC;
constexpr GLenum GL_DYNAMIC_DRAW_VALUE = 0x88E8;

int g_width = INITIAL_WIDTH;
int g_height = INITIAL_HEIGHT;

bool g_lookMode = false;
bool g_firstMouse = true;
bool g_renderDirty = true;
bool g_animationEnabled = true;

// Resolution: scaled while moving, full while refining a still image.
float g_scale = 0.8f;
int g_drawWidth = INITIAL_WIDTH;
int g_drawHeight = INITIAL_HEIGHT;
int g_samples = 0;
constexpr int MAX_SAMPLES = 64;
float g_animTime = 0.0f;
bool g_orbit = false;
bool g_morph = false;
float g_zoomSpeed = 0.25f; // shells per second
bool g_zoomOn = true;

double g_lastMouseX = 0.0;
double g_lastMouseY = 0.0;

double g_fps = 0.0;
int g_frames = 0;
double g_fpsTimer = 0.0;

// ------------------------------------------------------------
// Window title
// ------------------------------------------------------------

void updateTitle() {
    char title[320];

    std::snprintf(
        title,
        sizeof(title),
        "Fractal Engine 3D | Mandelbulb %.2f | %.0f FPS | %dx%d | Animation %s",
        g_params.power,
        g_fps,
        g_drawWidth,
        g_drawHeight,
        g_animationEnabled ? "ON" : "OFF"
    );

    glfwSetWindowTitle(g_window, title);
}

// ------------------------------------------------------------
// Camera reset
// ------------------------------------------------------------

void resetCamera() {
    g_params.cameraX = 0.0f;
    g_params.cameraY = 0.0f;
    g_params.cameraZ = g_params.fractalType == 1 ? -5.5f : -4.0f;

    g_params.yaw = 0.0f;
    g_params.pitch = 0.0f;

    g_params.verticalFovDegrees = 50.0f;

    if (g_params.fractalType == 2) {
        // Look straight down the flight path
        g_params.cameraX = g_params.cameraY = g_params.cameraZ = -1.3f;
        g_params.yaw = 0.785398f;
        g_params.pitch = 0.615480f;
        g_params.verticalFovDegrees = 70.0f;
    }

    if (g_params.fractalType == 1) {
        // Start close up, at an angle
        g_params.cameraX = -1.88f;
        g_params.cameraY = 0.68f;
        g_params.cameraZ = -2.75f;
        g_params.yaw = 0.6f;
        g_params.pitch = -0.2f;
    }

    g_renderDirty = true;
}

void applyStyle() {
    const bool box = g_params.fractalType == 1;
    const bool endless = g_params.fractalType == 2;
    g_params.maxMarchSteps = box || endless ? 220 : 120;
    g_params.bloomStrength = endless ? 1.3f : (box ? 0.15f : 0.85f);
    g_params.exposure = box ? 0.95f : 1.15f;
}

// ------------------------------------------------------------
// Load OpenGL buffer functions
// ------------------------------------------------------------

bool loadBufferFunctions() {
    g_glGenBuffers =
        reinterpret_cast<GLGenBuffersProc>(
            glfwGetProcAddress("glGenBuffers")
        );

    g_glBindBuffer =
        reinterpret_cast<GLBindBufferProc>(
            glfwGetProcAddress("glBindBuffer")
        );

    g_glBufferData =
        reinterpret_cast<GLBufferDataProc>(
            glfwGetProcAddress("glBufferData")
        );

    g_glDeleteBuffers =
        reinterpret_cast<GLDeleteBuffersProc>(
            glfwGetProcAddress("glDeleteBuffers")
        );

    return g_glGenBuffers &&
           g_glBindBuffer &&
           g_glBufferData &&
           g_glDeleteBuffers;
}

// ------------------------------------------------------------
// Create texture and pixel buffer
// ------------------------------------------------------------

bool createGraphicsBuffers() {
    glGenTextures(1, &g_texture);

    glBindTexture(GL_TEXTURE_2D, g_texture);

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_LINEAR
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_LINEAR
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_S,
        GL_CLAMP
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_T,
        GL_CLAMP
    );

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA8,
        g_width,
        g_height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        nullptr
    );

    g_glGenBuffers(1, &g_pixelBuffer);

    g_glBindBuffer(
        GL_PIXEL_UNPACK_BUFFER_VALUE,
        g_pixelBuffer
    );

    g_glBufferData(
        GL_PIXEL_UNPACK_BUFFER_VALUE,
        static_cast<GLsizeiptr>(g_width) * g_height * 4,
        nullptr,
        GL_DYNAMIC_DRAW_VALUE
    );

    g_glBindBuffer(
        GL_PIXEL_UNPACK_BUFFER_VALUE,
        0
    );

    return glGetError() == GL_NO_ERROR;
}

// ------------------------------------------------------------
// Window resize
// ------------------------------------------------------------

void framebufferCallback(
    GLFWwindow*,
    int width,
    int height
) {
    if (width <= 0 || height <= 0)
        return;

    g_width = width;
    g_height = height;

    g_params.width = width;
    g_params.height = height;

    glViewport(0, 0, width, height);

    glBindTexture(GL_TEXTURE_2D, g_texture);

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA8,
        width,
        height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        nullptr
    );

    // Unregister CUDA before changing PBO storage.
    cudaRendererShutdown();

    g_glBindBuffer(
        GL_PIXEL_UNPACK_BUFFER_VALUE,
        g_pixelBuffer
    );

    g_glBufferData(
        GL_PIXEL_UNPACK_BUFFER_VALUE,
        static_cast<GLsizeiptr>(width) * height * 4,
        nullptr,
        GL_DYNAMIC_DRAW_VALUE
    );

    g_glBindBuffer(
        GL_PIXEL_UNPACK_BUFFER_VALUE,
        0
    );

    if (!cudaRendererResize(width, height, g_pixelBuffer)) {
        std::cerr << "Could not resize CUDA/OpenGL render buffer.\n";

        glfwSetWindowShouldClose(
            g_window,
            GLFW_TRUE
        );
    }

    g_renderDirty = true;
}

// ------------------------------------------------------------
// Mouse wheel: field of view
// ------------------------------------------------------------

void scrollCallback(
    GLFWwindow*,
    double,
    double yOffset
) {
    g_params.verticalFovDegrees = std::clamp(
        g_params.verticalFovDegrees
            - static_cast<float>(yOffset) * 2.0f,
        20.0f,
        85.0f
    );

    g_renderDirty = true;
}

// ------------------------------------------------------------
// Right mouse button: camera look mode
// ------------------------------------------------------------

void mouseButtonCallback(
    GLFWwindow* window,
    int button,
    int action,
    int
) {
    if (button != GLFW_MOUSE_BUTTON_RIGHT)
        return;

    if (action == GLFW_PRESS) {
        g_lookMode = true;
        g_firstMouse = true;

        glfwSetInputMode(
            window,
            GLFW_CURSOR,
            GLFW_CURSOR_DISABLED
        );
    }
    else if (action == GLFW_RELEASE) {
        g_lookMode = false;

        glfwSetInputMode(
            window,
            GLFW_CURSOR,
            GLFW_CURSOR_NORMAL
        );
    }
}

// ------------------------------------------------------------
// Mouse movement
// ------------------------------------------------------------

void cursorCallback(
    GLFWwindow*,
    double x,
    double y
) {
    if (!g_lookMode)
        return;

    if (g_firstMouse) {
        g_lastMouseX = x;
        g_lastMouseY = y;
        g_firstMouse = false;
        return;
    }

    const float dx = static_cast<float>(
        x - g_lastMouseX
    );

    const float dy = static_cast<float>(
        y - g_lastMouseY
    );

    g_lastMouseX = x;
    g_lastMouseY = y;

    constexpr float sensitivity = 0.0025f;

    g_params.yaw += dx * sensitivity;

    g_params.pitch = std::clamp(
        g_params.pitch - dy * sensitivity,
        -1.50f,
        1.50f
    );

    g_renderDirty = true;
}

// ------------------------------------------------------------
// Keyboard controls
// ------------------------------------------------------------

void keyCallback(
    GLFWwindow* window,
    int key,
    int,
    int action,
    int
) {
    if (action != GLFW_PRESS &&
        action != GLFW_REPEAT)
        return;

    switch (key) {
        case GLFW_KEY_ESCAPE:
            glfwSetWindowShouldClose(
                window,
                GLFW_TRUE
            );
            break;

        case GLFW_KEY_R:
            resetCamera();
            break;

        case GLFW_KEY_T:
            if (action == GLFW_PRESS)
                g_animationEnabled = !g_animationEnabled;

            g_renderDirty = true;
            break;

        case GLFW_KEY_O:
            if (action == GLFW_PRESS)
                g_orbit = !g_orbit;
            g_renderDirty = true;
            break;

        case GLFW_KEY_M:
            if (action == GLFW_PRESS)
                g_morph = !g_morph;
            g_renderDirty = true;
            break;

        case GLFW_KEY_F:
            if (action == GLFW_PRESS) {
                g_params.fractalType = (g_params.fractalType + 1) % 3;
                applyStyle();
                resetCamera();
            }
            break;

        case GLFW_KEY_Z:
            if (action == GLFW_PRESS)
                g_zoomOn = !g_zoomOn;
            g_renderDirty = true;
            break;

        case GLFW_KEY_UP:
            g_zoomSpeed = std::min(1.5f, g_zoomSpeed + 0.05f);
            break;

        case GLFW_KEY_DOWN:
            g_zoomSpeed = std::max(-1.5f, g_zoomSpeed - 0.05f);
            break;

        // Color palettes
        case GLFW_KEY_1:
            g_params.palette = 0;
            g_renderDirty = true;
            break;

        case GLFW_KEY_2:
            g_params.palette = 1;
            g_renderDirty = true;
            break;

        case GLFW_KEY_3:
            g_params.palette = 2;
            g_renderDirty = true;
            break;

        case GLFW_KEY_4:
            g_params.palette = 3;
            g_renderDirty = true;
            break;

        case GLFW_KEY_5:
            g_params.palette = 4;
            g_renderDirty = true;
            break;

        // Mandelbulb power
        case GLFW_KEY_LEFT_BRACKET:
            g_params.power = std::max(
                2.0f,
                g_params.power - 0.25f
            );

            g_renderDirty = true;
            break;

        case GLFW_KEY_RIGHT_BRACKET:
            g_params.power = std::min(
                16.0f,
                g_params.power + 0.25f
            );

            g_renderDirty = true;
            break;

        // Color shift
        case GLFW_KEY_MINUS:
            g_params.colorShift -= 0.025f;
            g_renderDirty = true;
            break;

        case GLFW_KEY_EQUAL:
            g_params.colorShift += 0.025f;
            g_renderDirty = true;
            break;

        // Bloom
        case GLFW_KEY_COMMA:
            g_params.bloomStrength = std::max(
                0.0f,
                g_params.bloomStrength - 0.1f
            );

            g_renderDirty = true;
            break;

        case GLFW_KEY_PERIOD:
            g_params.bloomStrength = std::min(
                2.5f,
                g_params.bloomStrength + 0.1f
            );

            g_renderDirty = true;
            break;

        // Volumetric lighting
        case GLFW_KEY_SEMICOLON:
            g_params.volumetricStrength = std::max(
                0.0f,
                g_params.volumetricStrength - 0.1f
            );

            g_renderDirty = true;
            break;

        case GLFW_KEY_APOSTROPHE:
            g_params.volumetricStrength = std::min(
                3.0f,
                g_params.volumetricStrength + 0.1f
            );

            g_renderDirty = true;
            break;

        default:
            break;
    }
}

// ------------------------------------------------------------
// Camera movement
// ------------------------------------------------------------

void processMovement(float dt) {
    const float speed =
        glfwGetKey(g_window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS
        ? 3.5f
        : 1.4f;

    const float cy = std::cos(g_params.yaw);
    const float sy = std::sin(g_params.yaw);

    const float cp = std::cos(g_params.pitch);
    const float sp = std::sin(g_params.pitch);

    const float fx = sy * cp;
    const float fy = sp;
    const float fz = cy * cp;

    const float rx = cy;
    const float rz = -sy;

    bool moved = false;

    const float step = speed * std::min(dt, 0.05f);

    if (glfwGetKey(g_window, GLFW_KEY_W) == GLFW_PRESS) {
        g_params.cameraX += fx * step;
        g_params.cameraY += fy * step;
        g_params.cameraZ += fz * step;
        moved = true;
    }

    if (glfwGetKey(g_window, GLFW_KEY_S) == GLFW_PRESS) {
        g_params.cameraX -= fx * step;
        g_params.cameraY -= fy * step;
        g_params.cameraZ -= fz * step;
        moved = true;
    }

    if (glfwGetKey(g_window, GLFW_KEY_D) == GLFW_PRESS) {
        g_params.cameraX += rx * step;
        g_params.cameraZ += rz * step;
        moved = true;
    }

    if (glfwGetKey(g_window, GLFW_KEY_A) == GLFW_PRESS) {
        g_params.cameraX -= rx * step;
        g_params.cameraZ -= rz * step;
        moved = true;
    }

    if (glfwGetKey(g_window, GLFW_KEY_E) == GLFW_PRESS) {
        g_params.cameraY += step;
        moved = true;
    }

    if (glfwGetKey(g_window, GLFW_KEY_Q) == GLFW_PRESS) {
        g_params.cameraY -= step;
        moved = true;
    }

    if (moved)
        g_renderDirty = true;
}

// ------------------------------------------------------------
// Display the CUDA-rendered texture
// ------------------------------------------------------------

void drawTexture() {
    glClear(GL_COLOR_BUFFER_BIT);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    glOrtho(
        0.0,
        1.0,
        1.0,
        0.0,
        -1.0,
        1.0
    );

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glBindTexture(GL_TEXTURE_2D, g_texture);
    glEnable(GL_TEXTURE_2D);

    const float u = (g_drawWidth - 0.5f) / g_width;
    const float v = (g_drawHeight - 0.5f) / g_height;

    glBegin(GL_QUADS);

        glTexCoord2f(0.0f, v);
        glVertex2f(0.0f, 0.0f);

        glTexCoord2f(u, v);
        glVertex2f(1.0f, 0.0f);

        glTexCoord2f(u, 0.0f);
        glVertex2f(1.0f, 1.0f);

        glTexCoord2f(0.0f, 0.0f);
        glVertex2f(0.0f, 1.0f);

    glEnd();
}

} // namespace

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main() {
    applyStyle();
    resetCamera();
    if (!glfwInit()) {
        std::cerr << "GLFW initialization failed.\n";
        return EXIT_FAILURE;
    }

    glfwWindowHint(
        GLFW_CONTEXT_VERSION_MAJOR,
        2
    );

    glfwWindowHint(
        GLFW_CONTEXT_VERSION_MINOR,
        1
    );

    glfwWindowHint(
        GLFW_DOUBLEBUFFER,
        GLFW_TRUE
    );

    g_window = glfwCreateWindow(
        INITIAL_WIDTH,
        INITIAL_HEIGHT,
        "Fractal Engine 3D",
        nullptr,
        nullptr
    );

    if (!g_window) {
        std::cerr << "Could not create an OpenGL window.\n";

        glfwTerminate();
        return EXIT_FAILURE;
    }

    glfwMakeContextCurrent(g_window);
    glfwSwapInterval(0);

    glDisable(GL_DEPTH_TEST);

    glfwGetFramebufferSize(g_window, &g_width, &g_height);

    glViewport(
        0,
        0,
        g_width,
        g_height
    );

    if (!loadBufferFunctions() ||
        !createGraphicsBuffers()) {

        std::cerr << "OpenGL buffer/texture initialization failed.\n";

        glfwDestroyWindow(g_window);
        glfwTerminate();

        return EXIT_FAILURE;
    }

    g_params.width = g_width;
    g_params.height = g_height;

    if (!cudaRendererInitialize(
        g_width,
        g_height,
        g_pixelBuffer
    )) {
        std::cerr << "CUDA/OpenGL initialization failed. "
                     "Check that the NVIDIA driver, CUDA toolkit "
                     "and OpenGL context use the same NVIDIA GPU.\n";

        g_glDeleteBuffers(1, &g_pixelBuffer);
        glDeleteTextures(1, &g_texture);

        glfwDestroyWindow(g_window);
        glfwTerminate();

        return EXIT_FAILURE;
    }

    // Register callbacks
    glfwSetFramebufferSizeCallback(
        g_window,
        framebufferCallback
    );

    glfwSetScrollCallback(
        g_window,
        scrollCallback
    );

    glfwSetMouseButtonCallback(
        g_window,
        mouseButtonCallback
    );

    glfwSetCursorPosCallback(
        g_window,
        cursorCallback
    );

    glfwSetKeyCallback(
        g_window,
        keyCallback
    );

    std::cout
        << "CUDA device: " << cudaRendererDeviceName() << "\n"
        << "WASD move | Q/E down/up | Shift faster\n"
        << "Right mouse look | Wheel field of view\n"
        << "[ ] Mandelbulb power | 1-5 palettes\n"
        << "-/= color shift | ,/. bloom\n"
        << ";/\' volumetric lighting | T animation\n"
        << "Z zoom on/off | Up/Down zoom speed\n"
        << "F switch fractal | O auto-orbit | M morph\n"
        << "R reset camera | Escape quit\n";

    double previous = glfwGetTime();

    // --------------------------------------------------------
    // Main rendering loop
    // --------------------------------------------------------

    while (!glfwWindowShouldClose(g_window)) {
        const double now = glfwGetTime();

        const float dt = static_cast<float>(
            now - previous
        );

        previous = now;

        processMovement(dt);

        if (g_animationEnabled) {
            g_animTime += std::min(dt, 0.1f);
            g_params.time = g_animTime;
        }

        if (g_orbit) {
            // Circle the fractal, always facing its centre.
            const float dist = std::sqrt(
                g_params.cameraX * g_params.cameraX +
                g_params.cameraY * g_params.cameraY +
                g_params.cameraZ * g_params.cameraZ);
            g_params.yaw += std::min(dt, 0.05f) * 0.18f;
            const float cp = std::cos(g_params.pitch);
            g_params.cameraX = -dist * std::sin(g_params.yaw) * cp;
            g_params.cameraY = -dist * std::sin(g_params.pitch);
            g_params.cameraZ = -dist * std::cos(g_params.yaw) * cp;
            g_renderDirty = true;
        }

        if (g_morph) {
            g_params.power = 8.0f + 3.0f * std::sin(static_cast<float>(now) * 0.25f);
            g_renderDirty = true;
        }

        const bool zooming = g_zoomOn && g_params.fractalType == 2;
        if (zooming) {
            float phase = g_params.zoomPhase + std::min(dt, 0.05f) * g_zoomSpeed;
            g_params.zoomPhase = phase - std::floor(phase);
            g_renderDirty = true;
        }

        const bool interactive = g_animationEnabled || g_renderDirty;
        if (interactive)
            g_samples = 0;

        const bool render = interactive || g_samples < MAX_SAMPLES;

        if (render) {
            const float scale = interactive ? g_scale : 1.0f;
            g_params.width = std::max(1, static_cast<int>(g_width * scale));
            g_params.height = std::max(1, static_cast<int>(g_height * scale));
            g_params.sampleIndex = g_samples;

            if (cudaRendererRender(g_params)) {
                g_drawWidth = g_params.width;
                g_drawHeight = g_params.height;
                if (!interactive)
                    ++g_samples;

                glBindTexture(
                    GL_TEXTURE_2D,
                    g_texture
                );

                g_glBindBuffer(
                    GL_PIXEL_UNPACK_BUFFER_VALUE,
                    g_pixelBuffer
                );

                glPixelStorei(
                    GL_UNPACK_ALIGNMENT,
                    4
                );

                glTexSubImage2D(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    g_drawWidth,
                    g_drawHeight,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    nullptr
                );

                g_glBindBuffer(
                    GL_PIXEL_UNPACK_BUFFER_VALUE,
                    0
                );
            }

            g_renderDirty = false;
        }

        drawTexture();

        glfwSwapBuffers(g_window);
        // Sleep once a still image has fully converged.
        if (!g_animationEnabled && !g_orbit && !g_morph && !zooming && g_samples >= MAX_SAMPLES)
            glfwWaitEventsTimeout(0.02);
        else
            glfwPollEvents();

        // FPS counter
        ++g_frames;
        g_fpsTimer += dt;

        if (g_fpsTimer >= 0.5) {
            g_fps = static_cast<double>(g_frames) / g_fpsTimer;

            g_frames = 0;
            g_fpsTimer = 0.0;

            // Keep animation smooth by adjusting resolution.
            if (g_animationEnabled || g_orbit || g_morph || zooming) {
                if (g_fps < 45.0)
                    g_scale = std::max(0.4f, g_scale - 0.1f);
                else if (g_fps > 70.0)
                    g_scale = std::min(1.0f, g_scale + 0.1f);
            }

            updateTitle();
        }
    }

    // --------------------------------------------------------
    // Cleanup
    // --------------------------------------------------------

    cudaRendererShutdown();

    g_glBindBuffer(
        GL_PIXEL_UNPACK_BUFFER_VALUE,
        0
    );

    g_glDeleteBuffers(
        1,
        &g_pixelBuffer
    );

    glDeleteTextures(
        1,
        &g_texture
    );

    glfwDestroyWindow(g_window);
    glfwTerminate();

    return EXIT_SUCCESS;
}