// SPDX-License-Identifier: GPL-3.0-only
// CPU-only check: shader discovery + first-run compile cache. No Vulkan device is touched.
#include "ShaderCache.hpp"

#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <cstdlib>
#else
#include <cstdlib>
#endif

namespace fs = std::filesystem;

static void setEnv(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

static int fail(const std::string& msg) {
    std::cerr << "shader_cache_test: FAIL " << msg << "\n";
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: shader_cache_test <prebuilt-spv-dir> <glsl-source-dir> "
                     "<glslc-path> [scratch-dir]\n";
        return 2;
    }
    std::string prebuilt = argv[1];
    std::string source = argv[2];
    std::string compiler = argv[3];
    std::string scratch = argc > 4 ? argv[4] : "shader_cache_test_scratch";

    const std::vector<std::string> required = {"gemm_nn", "copy_nd", "ew2"};

    std::string err;
    std::string found = ofc::gpu::shadercache::resolve(prebuilt, required, err);
    if (found.empty()) return fail("existing shader dir not accepted: " + err);
    std::cout << "existing dir: " << found << "\n";

    std::error_code ec;
    fs::create_directories(scratch, ec);
    std::string fresh = (fs::path(scratch) / "fresh-cache").string();
    if (!ofc::gpu::shadercache::compileInto(source, fresh, required, compiler, err))
        return fail("first-run compile failed: " + err);
    if (!ofc::gpu::shadercache::isComplete(fresh, required))
        return fail("cache incomplete after compile: " + fresh);
    std::cout << "compiled cache: " << fresh << "\n";

    found = ofc::gpu::shadercache::resolve(fresh, required, err);
    if (found.empty()) return fail("compiled cache not accepted: " + err);
    if (found != fs::path(fresh).lexically_normal().string())
        return fail("resolve picked a different dir: " + found);

    // Full first-run path: nothing complete on disk, only GLSL sources + a compiler.
    // Run this binary from an isolated directory so no build/shaders is a neighbour.
    std::string autoRoot = (fs::path(scratch) / "auto").string();
    std::string autoEmpty = (fs::path(autoRoot) / "empty-shaders").string();
    fs::create_directories(autoEmpty, ec);
    setEnv("INFERVK_SHADERS", autoEmpty);
    setEnv("INFERVK_CACHE", autoRoot);
    setEnv("INFERVK_SHADER_SRC", source);
    setEnv("INFERVK_GLSLC", compiler);
    found = ofc::gpu::shadercache::resolve("", required, err);
    if (found.empty()) return fail("auto-discovery failed: " + err);
    if (found.find(fs::path(autoRoot).string()) != 0)
        return fail("auto-discovery did not use the user cache: " + found);
    if (!ofc::gpu::shadercache::isComplete(found, required))
        return fail("auto-compiled cache incomplete: " + found);
    std::cout << "auto cache: " << found << "\n";

    std::cout << "shader_cache_test: PASS\n";
    return 0;
}
