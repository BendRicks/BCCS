// Prototype stub: shader dumps are off, paths are never used.
#pragma once
#include <filesystem>
namespace Common::FS {
enum class PathType { ShaderDir, UserDir };
inline std::filesystem::path GetUserPath(PathType) { return std::filesystem::temp_directory_path(); }
} // namespace Common::FS
