// Dear ImGui: standalone example application for GLFW + OpenGL 3, using programmable pipeline
// (GLFW is a cross-platform general purpose library for handling windows, inputs, OpenGL/Vulkan/Metal graphics context creation, etc.)

// Learn about Dear ImGui:
// - FAQ                  https://dearimgui.com/faq
// - Getting Started      https://dearimgui.com/getting-started
// - Documentation        https://dearimgui.com/docs (same as your local docs/ folder).
// - Introduction, links and more at the top of imgui.cpp

#define IMGUI_DEFINE_MATH_OPERATORS
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include "model.hpp"
#include "time.hpp"

#include <stdio.h>
#include <numeric>
#include <random>
#include <format>
#include <ranges>
#include <string>
#include <deque>
#include <cmath>

#include <GLFW/glfw3.h> // Will drag system OpenGL headers
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <dwmapi.h>

// #define STB_IMAGE_IMPLEMENTATION
// #include "imageHandler.hpp"
#include <format>
#include <iostream>

// GLuint LoadTextureFromFile(const char* filename){
//     int width, height, channels;
//     unsigned char* data = stbi_load(filename, &width, &height, &channels, 4);

//     if (!data) return 0;

//     GLuint textureID;
//     glGenTextures(1, &textureID);
//     glBindTexture(GL_TEXTURE_2D, textureID);
//     glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
//     glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
//     glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);

//     stbi_image_free(data);
//     return textureID;
// }

void darkenWindowTopbar(GLFWwindow* window){
    HWND hwnd = glfwGetWin32Window(window);
    BOOL useDarkMode = TRUE;
    DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &useDarkMode, sizeof(useDarkMode));
}

static void glfwErrorCallback(int error, const char* description){
    fprintf(stderr, "GLFW Error %d: %s\n", error, description);
}

// COMPILE TIME CONSTANTS
constexpr const char* WINDOW_TITLE = "very tuff deep learning model that identifies digits";
constexpr ImVec4      BG_COLOR = ImVec4(0.09f, 0.09f, 0.11f, 1.00f);
constexpr int         GRID_SIZE = 48;
constexpr float       CELL_SIZE = 12;

constexpr int EXP_BUFFER_SIZE = 16;
constexpr int TRAIN_EPOCH = 5;

using CanvasGrid = std::vector<std::vector<float>>;
using Experience = std::pair<std::vector<float>, int>; // inputs, goalLabel
using ExperienceBuffer = std::vector<std::deque<Experience>>;

size_t maxElementIndex(std::vector<float> elements){
    auto it = std::max_element(elements.begin(), elements.end());
    return std::distance(elements.begin(), it);
}

template <typename T>
inline std::vector<T> flatten2D(const std::vector<std::vector<T>>& grid){
    std::vector<T> result;
    for (auto row: grid){
        for (T col: row){
            result.push_back(col);
        }
    }
    return result;
}

template <typename Container>
Container shuffle(Container deck){
    static std::mt19937 rng(std::random_device{}());
    std::ranges::shuffle(deck, rng);
    return deck;
}

void Separator(float width, float extraPadding = 1.0f, float thickness = 1.0f) {
    ImVec2 pos = ImGui::GetCursorScreenPos();
    
    // Draw the horizontal line using the current style's separator color
    ImGui::GetWindowDrawList()->AddLine(
        pos + ImVec2(0, extraPadding),
        ImVec2(pos.x + width, pos.y),
        ImGui::GetColorU32(ImGuiCol_Separator),
        thickness
    );

    // Reserve space in the layout so the next widget doesn't overlap
    ImGui::Dummy(ImVec2(width + extraPadding, thickness));
}

void TrainDigit(int digit, Network& model, const std::vector<float>& inputs, ExperienceBuffer& trainingBuf){
    auto& buffer = trainingBuf[digit];
    if (buffer.size() >= EXP_BUFFER_SIZE) {
        buffer.pop_front();
    }
    buffer.emplace_back(inputs, digit);

    for (int i = 0; i < TRAIN_EPOCH; ++i){
        std::vector<Experience> newBuffer;
        newBuffer.reserve(EXP_BUFFER_SIZE * 10);

        for (std::deque<Experience> digitExp: trainingBuf){
            for (Experience exp: digitExp){
                newBuffer.push_back(exp);
            }
        }
        newBuffer = shuffle(newBuffer);

        for (auto& [expInputs, goal]: newBuffer){
            model.TrainModel(expInputs, goal);
        }
    }
}

// Main code
int main(int, char**){
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) return 1;

    const char* glsl_version = nullptr;
    
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

    // Valid on GLFW 3.3+ only
    float mainScale = ImGui_ImplGlfw_GetContentScaleForMonitor(glfwGetPrimaryMonitor()); 
    int width = 1280 * mainScale;
    int height = 800 * mainScale;

    GLFWwindow* window = glfwCreateWindow(width, height, WINDOW_TITLE, nullptr, nullptr);
    if (window == nullptr) return 1;
    glfwSetWindowSizeLimits(window, 1000, 600, GLFW_DONT_CARE, GLFW_DONT_CARE);

    darkenWindowTopbar(window);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1); // Enable vsync

    IMGUI_CHECKVERSION();

    ImGui::CreateContext(); // CONTEXT IS CREATED HERE
    ImGuiIO& io = ImGui::GetIO(); (void)io;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard; // Enable Keyboard Controls
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;  // Enable Gamepad Controls

    // Setup Dear ImGui style
    ImGuiStyle& style = ImGui::GetStyle();
    ImGui::StyleColorsDark();
    //ImGui::StyleColorsLight();
    //style.FontSizeBase = 16.0f;           // Default to 13.0f when unspecified, which allows crisp legacy font for non-4K screens.
    style.FrameRounding = 3.0f;
    style.GrabRounding = 3.0f;

    style.ScaleAllSizes(mainScale);        // Bake a fixed style scale. (until we have a solution for dynamic style scaling, changing this requires resetting Style + calling this again)
    style.FontScaleDpi = mainScale;        // Set initial font scale. (in docking branch: using io.ConfigDpiScaleFonts=true automatically overrides this for every window depending on the current monitor)

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init(glsl_version);

    ////////////////////////////////////// UI //////////////////////////////////////
    Network neuralNetwork(
        std::vector<int>{GRID_SIZE * GRID_SIZE, 128, 64, 10}, // 3 layers
        "src/data.bin"
    );
    ExperienceBuffer trainingBuffer(10);

    std::vector<float> bucketScores(10, 0.0f); // confidence score for each possibility
    std::vector<float> scoresTween(10, 0.0f); // just for tweening
    int guessedDigit = -1; // -1 before predicting for the first time

    CanvasGrid canvas(GRID_SIZE, std::vector<float>(GRID_SIZE, 0.0f));
    bool eraserMode = false;

    bool trainingMode = false;
    bool thisOneTrained = false;

    std::string resetConf = "Reset Network";
    std::string saveStatus = "";

    // a new file would return false while saveStatus becomes empty ""
    bool importFailure = !(neuralNetwork.ImportState(saveStatus) || saveStatus.empty());

    auto renderFrame = [&]() {
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        /*///////////// MAIN WINDOW /////////////*/ {
            auto DisplaySize = ImGui::GetIO().DisplaySize;
            ImGui::SetNextWindowPos(ImVec2(0, 0));
            ImGui::SetNextWindowSize(DisplaySize);

            ImGuiWindowFlags widgetFlags = ImGuiWindowFlags_NoDecoration;
            widgetFlags |= ImGuiWindowFlags_NoMove;
            widgetFlags |= ImGuiWindowFlags_NoBackground;

            ImGui::Begin("nobody sees this text", nullptr, widgetFlags);
            ImGui::BeginGroup(); // left side
            
            ImVec2 canvaSize(GRID_SIZE * CELL_SIZE, GRID_SIZE * CELL_SIZE);
            ImVec2 pointMin = ImGui::GetCursorScreenPos();
            ImVec2 pointMax = DisplaySize;

            ImGui::InvisibleButton("Canvas", canvaSize);
            if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left)){
                ImVec2 mousePos = ImGui::GetIO().MousePos;
                int cellX = static_cast<int>((mousePos.x - pointMin.x) / CELL_SIZE);
                int cellY = static_cast<int>((mousePos.y - pointMin.y) / CELL_SIZE);

                for (int dy = -1; dy <= 1; dy++){
                    for (int dx = -1; dx <= 1; dx++){
                        const int newX = cellX + dx;
                        const int newY = cellY + dy;
                        if (newX >= 0 && newX < GRID_SIZE && newY >= 0 && newY < GRID_SIZE){
                            canvas[newY][newX] = !eraserMode;
                        }
                    }
                }
            }

            ImDrawList* drawList = ImGui::GetWindowDrawList();
            for (int y = 0; y < GRID_SIZE; ++y){
                for (int x = 0; x < GRID_SIZE; ++x){
                    ImVec2 cellMin(pointMin.x + x * CELL_SIZE, pointMin.y + y * CELL_SIZE);
                    ImVec2 cellMax(cellMin.x + CELL_SIZE, cellMin.y + CELL_SIZE);

                    int shade = static_cast<int>(!canvas[y][x] * 255.0f);
                    drawList->AddRectFilled(cellMin, cellMax, IM_COL32(shade, shade, shade, 255));
                    drawList->AddRect(cellMin, cellMax, IM_COL32(225, 225, 225, 255)); // gray border
                }
            }
            
            // BUTTONS
            if (ImGui::Button(eraserMode ? "Eraser" : "Paint")) eraserMode = !eraserMode;
            ImGui::SameLine();
            if (ImGui::Button("Clear All")){
                for (auto& row : canvas) {
                    std::fill(row.begin(), row.end(), 0.0f);
                }
            };

            Separator(580.0f, 3.0f);

            if (ImGui::Button("Predict")){
                auto guess = neuralNetwork.Predict(flatten2D(canvas));
                guessedDigit = maxElementIndex(guess);
                thisOneTrained = false;
                bucketScores = guess;
            }
            ImGui::SameLine();
            if (ImGui::Button(trainingMode ? "Training On" : "Training Off")) {
                trainingMode = !trainingMode;
            }

            std::string btnLabel = std::format("{}Save Network", importFailure ? "[!] " : "");
            if (ImGui::Button(reinterpret_cast<const char*>(btnLabel.c_str()))){
                if (neuralNetwork.ExportState(saveStatus)){
                    saveStatus = "Network saved to src/data.bin.";
                } else {
                    saveStatus = "Save failed: " + saveStatus;
                }
            }
            ImGui::SameLine();

            if (Events::GetElapsedTime("ResetNetworkTimer") > 2.0f){
                resetConf = "Reset Network";
            }

            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.8f, 0.2f, 0.2f, 1.0f)); 
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.9f, 0.3f, 0.3f, 1.0f)); 
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.6f, 0.1f, 0.1f, 1.0f)); 
            if (ImGui::Button(resetConf.c_str())){
                if (resetConf == "Reset Network") 
                    resetConf = "Sure?";
                else if (resetConf == "Sure?")    
                    resetConf = "Really Sure?";
                else {
                    saveStatus = neuralNetwork.ResetState() 
                        ? "Network has been reset successfully." 
                        : "Failed to reset Network.";
                    resetConf = "Reset Network";
                }

                Events::Record("ResetNetworkTimer");
            }
            ImGui::PopStyleColor(3);

            if (!saveStatus.empty()){
                ImGui::TextWrapped("%s", saveStatus.c_str());
            }

            ImGui::EndGroup();
            ImGui::SameLine();
            ImGui::BeginGroup();

            ImGui::SetWindowFontScale(1.3);
            ImGui::Text(guessedDigit == -1 ? "Draw a digit I guess" : "I'm guessing you drew..");
            if (guessedDigit != -1) {
                ImGui::SameLine();
                ImGui::Text("%d", guessedDigit);
            };
            ImGui::SetWindowFontScale(1);

            // if a prediction has already been made this session
            if (guessedDigit != -1){
                auto rightpointMin = ImGui::GetItemRectMin();

                ImGui::Dummy(ImVec2(0.0f, 5.0f));

                for (int i = 0; i < 10; ++i){
                    ImGui::Text("%d", i);

                    ImGui::SameLine();
                    
                    // bar
                    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, IM_COL32(220, 220, 220, 255)); // Red fill
                    ImGui::PushStyleColor(ImGuiCol_FrameBg, IM_COL32(40, 40, 40, 255)); // Dark background
                    ImGui::ProgressBar(scoresTween[i], ImVec2(
                        (DisplaySize.x - rightpointMin.x) * 0.8, 15.0f
                    ), ""); 
                    ImGui::PopStyleColor(2);

                    ImGui::SameLine();
                    
                    ImGui::Text("%.1f%%", bucketScores[i] * 100);

                    if (trainingMode && !thisOneTrained){
                        ImGui::SameLine();
                        ImGui::PushID(i);
                        if (ImGui::Button("Mark Correct")){
                            auto inputs = flatten2D(canvas);

                            TrainDigit(i, neuralNetwork, inputs, trainingBuffer);
                            // auto& buffer = trainingBuffer[i];

                            // if (buffer.size() >= EXP_BUFFER_SIZE) {
                            //     buffer.pop_front();
                            // }
                            // buffer.emplace_back(inputs, i);

                            // // EXPERIENCE REPLAY
                            // for (int i = 0; i < TRAIN_EPOCH; ++i){
                            //     for (int id = 0; id < 10; ++id){
                            //         for (auto& [expInputs, goal]: shuffleDeque(trainingBuffer[id])){
                            //             neuralNetwork.TrainModel(expInputs, goal);
                            //         }
                            //     }
                            // }

                            thisOneTrained = true;
                        }
                        ImGui::PopID();
                    }
                }
            }
            ImGui::EndGroup();
            ImGui::End();

            for (size_t i = 0; i < bucketScores.size(); ++i){
                scoresTween[i] = std::lerp(scoresTween[i], bucketScores[i], 0.1f);
            }
        }

        ImGui::Render();

        int display_w, display_h;
        glfwGetFramebufferSize(window, &display_w, &display_h);

        glViewport(0, 0, display_w, display_h);
        glClearColor(BG_COLOR.x * BG_COLOR.w, BG_COLOR.y * BG_COLOR.w, BG_COLOR.z * BG_COLOR.w, BG_COLOR.w);
        glClear(GL_COLOR_BUFFER_BIT);

        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    };

    glfwSetWindowUserPointer(window, &renderFrame);
    glfwSetWindowRefreshCallback(window, [](GLFWwindow* win) {
        auto* fn = static_cast<decltype(renderFrame)*>(glfwGetWindowUserPointer(win));
        (*fn)();
    });

    // Main loop
    while (!glfwWindowShouldClose(window)) {
        // Poll and handle events (inputs, window resize, etc.)
        // You can read the io.WantCaptureMouse, io.WantCaptureKeyboard flags to tell if dear imgui wants to use your inputs.
        // - When io.WantCaptureMouse is true, do not dispatch mouse input data to your main application, or clear/overwrite your copy of the mouse data.
        // - When io.WantCaptureKeyboard is true, do not dispatch keyboard input data to your main application, or clear/overwrite your copy of the keyboard data.
        // Generally you may always pass all inputs to dear imgui, and hide them from your application based on those two flags.

        glfwPollEvents();
        if (glfwGetWindowAttrib(window, GLFW_ICONIFIED) != 0){
            ImGui_ImplGlfw_Sleep(10);
            continue;
        }
        renderFrame();
    }

    // Cleanup
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext(ImGui::GetCurrentContext());

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}
