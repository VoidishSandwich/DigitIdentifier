#pragma once

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include <unordered_map>
#include <string>

inline std::unordered_map<std::string, double> EventsRegister;

namespace Events {
    inline void Record(const std::string& eventName){
        EventsRegister[eventName] = ImGui::GetTime();
    }

    inline double GetElapsedTime(const std::string& eventName){
        auto it = EventsRegister.find(eventName);
        if (it != EventsRegister.end()){
            return ImGui::GetTime() - (it->second);
        } 
        return 0;
    }
}