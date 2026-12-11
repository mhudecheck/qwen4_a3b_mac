#pragma once

#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>

namespace packer {

// Use the identity of the opened input, including when either path follows a link.
class Destination {
public:
    Destination(int input_fd, const std::filesystem::path& path) : path_(path) {
        if (::fstat(input_fd, &input_) < 0)
            throw std::system_error(errno, std::generic_category(), "fstat input");
        check_distinct();
    }

    const std::filesystem::path& path() const { return path_; }

    void publish(const std::filesystem::path& temporary) const {
        check_distinct();
        if (::rename(temporary.c_str(), path_.c_str()) < 0)
            throw std::filesystem::filesystem_error("rename", temporary, path_,
                                                   std::error_code(errno, std::generic_category()));
    }

private:
    void check_distinct() const {
        struct stat output{};
        if (::stat(path_.c_str(), &output) < 0) {
            const int error = errno;
            if (error == ENOENT) return;
            throw std::filesystem::filesystem_error("stat output", path_,
                                                   std::error_code(error, std::generic_category()));
        }
        if (input_.st_dev == output.st_dev && input_.st_ino == output.st_ino)
            throw std::runtime_error("input and output refer to the same file: " + path_.string());
    }

    std::filesystem::path path_;
    struct stat input_{};
};

} // namespace packer
