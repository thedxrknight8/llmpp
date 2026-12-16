#include "weight_loader.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>

Loader::Loader(const std::string& file_path) {
    int fd = open(file_path.c_str(), O_RDONLY);

    if(fd == -1) {
        throw std::runtime_error("[Loader] file does not exist at location: " + file_path);
    }

    struct stat file_metadata;
    if(fstat(fd, &file_metadata) == -1) {
        throw std::runtime_error("[Loader] file metadata does not exist");
    }

    this->safetensors_size = static_cast<size_t>(file_metadata.st_size);

    void* m = mmap(nullptr, this->safetensors_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if(m == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("[Loader] mmap failed");
    }

    this->base_addr = static_cast<uint8_t*>(m);
    close(fd);

    uint64_t header_len = 0;
    memcpy(&header_len, this->base_addr, 8);
    nlohmann::json h = nlohmann::json::parse(this->base_addr + 8, this->base_addr + 8 + header_len);

    for(auto& [key, entry]: h.items()) {
        if(key == "__metadata__") continue;

        tensor_info t;
        t.shape = entry["shape"].get<std::vector<size_t>>();
        size_t start_addr = entry["data_offsets"][0].get<size_t>();
        size_t end_addr = entry["data_offsets"][1].get<size_t>();

        t.start_mem_addr = this->base_addr + 8 + header_len + start_addr;
        t.nbytes = end_addr - start_addr;

        this->tensors.emplace(key, t);
    }

    printf("%zu", this->tensors.size());
}

Loader::~Loader() {
    if(this->base_addr) {
        munmap(this->base_addr, this->safetensors_size);
    }
}

tensor_info Loader::get(const std::string &layer_name) const {
    auto it = this->tensors.find(layer_name);
    if(it == this->tensors.end()) {
        throw std::runtime_error("[Loader.get] cannot find `layer_name` in json.");
    }

    return it->second;
}






// Loader::Loader(const std::string& file_path) {
//     // open the file using `open` with a READONLY flag
//     // then get the size of the file -> this is because you want to mmap the entire file
//     // contents into memory
//     // call this mmap function and store the starting byte address into some base address
//     // then, get the size of the header; you use the next 8 bytes for this (safetensors format)
//     // then starting from base + 8, use the next n bytes which you got for the header which is json
//     // using nlohmann for this
//     // then finally, for each key and entry (layer_name: shape, data_offsets), store as tensor_info object
//     // and then add to your map with key = layer_name and tensor_info object as the value
//     // this means that you can index your map for any particular weight object and store as a `matrix` time comes
//     // NOTE: you don't want to store __metadata__

//     int fd = open(file_path.c_str(), O_RDONLY);
//     if(fd == -1) {
//         throw std::runtime_error("[Loader] could not open file at location " + file_path);
//     }

//     struct stat file_stat;
//     if(fstat(fd, &file_stat) == -1) {
//         throw std::runtime_error("[Loader] could not access file size at location " + file_path);
//     }

//     this->file_size = static_cast<size_t>(file_stat.st_size);
//     void* m = mmap(nullptr, this->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
//     this->base = static_cast<uint8_t*>(m);
//     close(fd);

//     uint64_t header_len = 0;
//     memcpy(&header_len, base, 8);
//     const char *hdr = reinterpret_cast<const char *>(base + 8);
//     nlohmann::json h = nlohmann::json::parse(hdr, hdr + header_len);

//     const uint8_t* data = base + 8 + header_len;
//     for (auto& [name, entry]: h.items()) {
//         if(name == "__metadata__") continue;

//         tensor_info t;
//         t.shape = entry["shape"].get<std::vector<size_t>>();
//         size_t begin = entry["data_offsets"][0].get<size_t>();
//         size_t end = entry["data_offsets"][1].get<size_t>();

//         t.ptr = data + begin;
//         t.nbytes = end - begin;

//         this->tensors[name] = t;
//     }
//     printf("%zu", tensors.size());
// }

// Loader::~Loader() {
//     if(this->base) {
//         munmap(base, this->file_size);
//     }
// }

// const tensor_info& Loader::get(const std::string& name) const {
//     auto it = this->tensors.find(name);
//     if(it == this->tensors.end()) {
//         throw std::runtime_error("[Loader] tensor not found: " + name);
//     }

//     return it->second;
// }

