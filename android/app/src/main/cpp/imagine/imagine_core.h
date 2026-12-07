// Small wrapper around stable-diffusion.cpp: load one model, make one picture at a time.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct ImFrame { int w = 0, h = 0; std::vector<uint8_t> rgb; };
// step counts from 1; preview is null when there is no preview for that step.
using ImStepFn = std::function<void(int step, int steps, const ImFrame* preview)>;

// taesd may be empty. taeFinal: use the tiny decoder for the finished picture too (much faster on a phone).
bool im_load(const std::string& model, const std::string& taesd, int threads, bool taeFinal, std::string& err);
void im_free();
bool im_generate(const std::string& prompt, const std::string& negative, int w, int h, int steps, float cfg,
                 int64_t seed, const ImStepFn& onStep, ImFrame& out, std::string& err);
void im_cancel();
