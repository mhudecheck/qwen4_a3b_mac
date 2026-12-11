#include "../tools/packer_destination.hpp"

#include <filesystem>
#include <fstream>
#include <string>

#include <fcntl.h>
#include <unistd.h>

// The test driver supplies an empty temporary directory.
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::filesystem::path root(argv[1]);
    const auto source = root / "source";
    const auto output = root / "output";
    const auto temporary = root / "pending";
    std::ofstream(source) << "input";
    std::ofstream(output) << "old";
    std::ofstream(temporary) << "new";
    const int fd = ::open(source.c_str(), O_RDONLY);
    if (fd < 0) return 1;
    const packer::Destination destination(fd, output);

    // The output became an input alias while conversion was in progress.
    std::filesystem::remove(output);
    std::filesystem::create_hard_link(source, output);
    try {
        destination.publish(temporary);
        return 1;
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("same file") == std::string::npos) return 1;
    }
    if (!std::filesystem::equivalent(source, output) || !std::filesystem::exists(temporary))
        return 1;

    std::filesystem::remove(output);
    std::ofstream(output) << "old";
    destination.publish(temporary);
    std::string result;
    std::ifstream(output) >> result;
    return (::close(fd) == 0 && result == "new" && !std::filesystem::exists(temporary)) ? 0 : 1;
}
