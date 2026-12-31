// Prototype stub: shader dumps are off, files are never written.
#pragma once
#include <cstddef>
#include <filesystem>
#include <span>
#include <string_view>
namespace Common::FS {
enum class FileAccessMode { Read, Write, Append, ReadWrite, ReadAppend, Create };
enum class FileType { BinaryFile, TextFile };
class IOFile {
public:
    IOFile(const std::filesystem::path&, FileAccessMode, FileType = FileType::BinaryFile) {}
    std::size_t WriteString(std::string_view) const { return 0; }
    template <typename T> std::size_t WriteRaw(const void*, std::size_t) const { return 0; }
    template <typename T> std::size_t WriteSpan(std::span<const T>) const { return 0; }
    bool IsOpen() const { return false; }
};
} // namespace Common::FS
